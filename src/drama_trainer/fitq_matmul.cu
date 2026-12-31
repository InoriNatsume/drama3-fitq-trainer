// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// FWHT adapted from Say-A (Copyright 2026 Say-A Contributors, native/NOTICE).
// Changes: training STE, fused gather/scatter and adjoints, tiled BF16 products.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cstdint>
#include <type_traits>

using BF = __nv_bfloat16;

#ifndef FITQ_TRANSFORMS_ONLY
#include "fitq2_decode.cuh"

struct Tile { int expert, first, count; };
static_assert(sizeof(Tile) == 3 * sizeof(int));

namespace {
namespace wm = nvcuda::wmma;

struct alignas(16) Vec { BF v[8]; };
static_assert(sizeof(Vec) == sizeof(uint4));

// Each warp fills the active descriptors of one expert at a time.
__global__ void make_tiles(const int* ends, const int* tile_ends, Tile* plan,
                           int experts, int rows) {
    if (!threadIdx.x && !blockIdx.x) plan[0] = {-1, 0, tile_ends[experts - 1]};
    const int e = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (e >= experts) return;
    const int begin = e ? ends[e - 1] : 0;
    const int base = e ? tile_ends[e - 1] : 0;
    for (int t = base + threadIdx.x % 32; t < tile_ends[e]; t += 32) {
        const int first = begin + (t - base) * rows;
        plan[1 + t] = {e, first, min(rows, ends[e] - first)};
    }
}

struct Product {
    const BF* x;
    const uint32_t* packed;
    const Tile* plan;
    BF* y;
    int pairs, experts, n, k, rows, transpose, blocks;
    float centre;
    cudaStream_t stream;
};

template<int BM>
struct alignas(32) Stage {
    BF a[BM][32];
    BF b[4][2][256];
};

template<int BM>
__device__ __forceinline__ void prefetch(Stage<BM>& s, const BF* x, Tile task,
                                         int inner, int j) {
    // One 16-byte segment per copy. Never form an out-of-bounds source pointer.
    #pragma unroll
    for (int i = threadIdx.x; i < BM * 4; i += 128) {
        const int r = i / 4, c = i % 4 * 8;
        auto dst = static_cast<unsigned>(__cvta_generic_to_shared(&s.a[r][c]));
        if (r < task.count && j + c < inner) {
            auto src = reinterpret_cast<const uint4*>(x + (task.first + r) * inner + j + c);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(dst), "l"(src) : "memory");
        } else {
            *reinterpret_cast<uint4*>(&s.a[r][c]) = make_uint4(0, 0, 0, 0);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int Code, bool Backward, int BM>
__device__ __forceinline__ void decode(Stage<BM>& s, const Product& p, int e,
                                      int col, int j) {
    // One warp per 16 output columns, one half warp per 16 of K.
    const int warp = threadIdx.x / 32, half_k = threadIdx.x / 16 % 2;
    const int r = threadIdx.x % 16;
    const int out = col + warp, in = j / 16 + half_k;
    const int nt = p.n / 16, kt = p.k / 16;
    BF* dst = &s.b[warp][half_k][r * 16];
    const int n = Backward ? in : out, k = Backward ? out : in;
    if (n >= nt || k >= kt) {
        reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
        return;
    }
    const int base = (e * kt + k) * nt + n;
    uint32_t v[4];
    fitq2::decode_tile_row<Code>(p.packed + base * fitq2::CodeTraits<Code>::W,
                                 r, v[0], v[1], v[2], v[3]);
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        Vec values;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int q = (v[part * 2 + t / 4] >> (8 * (t % 4))) & 255;
            values.v[t] = __float2bfloat16(float(q) - p.centre);
        }
        reinterpret_cast<uint4*>(dst)[part] = *reinterpret_cast<uint4*>(&values);
    }
}

template<int Code, bool Backward, int BM>
__global__ void multiply(Product p) {
    const int inner = Backward ? p.n : p.k, width = Backward ? p.k : p.n;
    const int columns = (width + 63) / 64;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    using Layout = std::conditional_t<Backward, wm::row_major, wm::col_major>;
    using Acc = wm::fragment<wm::accumulator, 16, 16, 16, float>;
    __shared__ Stage<BM> stages[2];
    __shared__ __align__(32) float out[4][256];

    // Grid size is bounded by a lower bound on work; no readback or empty CTAs.
    const int jobs = p.plan[0].count * columns;
    int buf = 0;
    for (int job = blockIdx.x; job < jobs; job += gridDim.x) {
        const Tile task = p.plan[1 + job / columns];
        if (task.expert < 0 || task.expert >= p.experts || task.first < 0 ||
            task.count <= 0 || task.count > BM || task.first > p.pairs - task.count) return;
        const int col = (job % columns) * 4;
        Acc acc[BM / 16];
        #pragma unroll
        for (int m = 0; m < BM / 16; ++m) wm::fill_fragment(acc[m], 0.f);

        prefetch(stages[buf], p.x, task, inner, 0);
        decode<Code, Backward>(stages[buf], p, task.expert, col, 0);
        for (int j = 0; j < inner; j += 32) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            Stage<BM>& cur = stages[buf];
            buf ^= 1;
            // Preload X and start the packed weight reads before consuming cur.
            // buf stays flipped across jobs, so the last stage is never clobbered.
            if (j + 32 < inner) {
                prefetch(stages[buf], p.x, task, inner, j + 32);
                decode<Code, Backward>(stages[buf], p, task.expert, col, j + 32);
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                wm::fragment<wm::matrix_b, 16, 16, 16, BF, Layout> b;
                wm::load_matrix_sync(b, cur.b[warp][h], 16);
                #pragma unroll
                for (int m = 0; m < BM / 16; ++m) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, BF, wm::row_major> a;
                    wm::load_matrix_sync(a, &cur.a[m * 16][h * 16], 32);
                    wm::mma_sync(acc[m], a, b, acc[m]);
                }
            }
        }
        // Reuse one warp-private 16x16 scratch tile for all row fragments.
        const int c = (col + warp) * 16;
        if (c < width) {
            #pragma unroll
            for (int m = 0; m < BM / 16; ++m) {
                wm::store_matrix_sync(out[warp], acc[m], 16, wm::mem_row_major);
                __syncwarp();
                const int r = m * 16 + lane / 2;
                if (r < task.count) {
                    Vec result;
                    #pragma unroll
                    for (int t = 0; t < 8; ++t)
                        result.v[t] = __float2bfloat16(out[warp][lane * 8 + t]);
                    BF* dst = p.y + (task.first + r) * width + c + (lane % 2) * 8;
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<uint4*>(&result);
                }
                __syncwarp();
            }
        }
    }
}

template<int Code, int BM>
void launch(Product p) {
    if (p.transpose)
        multiply<Code, true, BM><<<p.blocks, 128, 0, p.stream>>>(p);
    else
        multiply<Code, false, BM><<<p.blocks, 128, 0, p.stream>>>(p);
}

template<int Code>
void dispatch_product(Product p) {
    if (p.rows == 16) launch<Code, 16>(p);
    else if (p.rows == 32) launch<Code, 32>(p);
    else launch<Code, 64>(p);
}
}  // namespace

extern "C" int tile_bytes(int code) {
    return 4 * fitq2::code_words(code);
}

extern "C" int build_tiles(const int* ends, const int* tile_ends, Tile* plan,
                           int experts, int rows, cudaStream_t stream) {
    make_tiles<<<(experts + 7) / 8, 256, 0, stream>>>(ends, tile_ends, plan, experts, rows);
    return int(cudaGetLastError());
}

extern "C" int product(const BF* x, const uint32_t* packed, const Tile* plan, BF* y,
                       int pairs, int experts, int n, int k, int rows, int code,
                       int transpose, int max_blocks, cudaStream_t stream) {
    const int columns = ((transpose ? k : n) + 63) / 64;
    const int work = ((pairs + rows - 1) / rows) * columns;
    Product p{x, packed, plan, y, pairs, experts, n, k, rows, transpose,
              work < max_blocks ? work : max_blocks, fitq2::code_centre(code), stream};
    FITQ2_DISPATCH_CODE(code, dispatch_product, p)
    return int(cudaGetLastError());
}
#else
namespace {
// One warp per normalized 128-element Sylvester block, entirely in registers.
__device__ __forceinline__ void fwht(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1];
    const float c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float other = __shfl_xor_sync(0xffffffff, v[i], step);
            v[i] = lane & step ? other - v[i] : v[i] + other;
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}

enum Op { Rotate, Input, Output, SwiGLU, InputGrad, OutputGrad, SwiGLUGrad };

struct Transform {
    const void* x;
    const int8_t* signs;
    const float* scales;
    const int32_t* experts;  // sorted row -> expert
    const int32_t* order;    // sorted row -> original pair
    const void* gate_up;
    void* y;
    int rows, width, top_k, num_experts;
};

template<Op op, class In, class Out>
__global__ void transform_warp(Transform p) {
    const int block = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = block / (p.width / 128);
    if (row >= p.rows) return;
    const int col = block % (p.width / 128) * 128 + lane;
    const int e = p.experts ? p.experts[row] : 0;
    const int pair = p.order ? p.order[row] : row;
    if (unsigned(e) >= unsigned(p.num_experts) || unsigned(pair) >= unsigned(p.rows)) return;
    const int src = op == Input ? pair / p.top_k : op == OutputGrad ? pair : row;
    const int dst = op == Output || op == InputGrad ? pair : row;
    const int src_base = src * (op == SwiGLU ? 2 : 1) * p.width + col;
    const int dst_base = dst * (op == SwiGLUGrad ? 2 : 1) * p.width + col;
    const int param = e * p.width + col;
    const In* x = static_cast<const In*>(p.x);
    Out* y = static_cast<Out*>(p.y);
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = src_base + i * 32;
        float z = float(x[j]);
        if constexpr (op == SwiGLU)
            z = z / (1.f + expf(-z)) * float(x[j + p.width]);
        if constexpr (op == Input || op == SwiGLU || op == OutputGrad)
            z *= p.signs[param + i * 32];
        if constexpr (op == Output)
            if (p.scales) z *= p.scales[param + i * 32];
        v[i] = z;
    }
    fwht(v, lane);
    if constexpr (op == Input || op == SwiGLU) {
        float amp = 1e-8f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) amp = fmaxf(amp, fabsf(v[i]));
        #pragma unroll
        for (int step = 16; step; step >>= 1)
            amp = fmaxf(amp, __shfl_xor_sync(0xffffffff, amp, step));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float q = rintf(v[i] * (127.f / amp));
            // Comparisons preserve NaNs so non-finite training inputs stay visible.
            v[i] = (q > 127.f ? 127.f : q < -127.f ? -127.f : q) * (amp / 127.f);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = dst_base + i * 32;
        float z = v[i];
        if constexpr (op == InputGrad || op == SwiGLUGrad || op == Output)
            z *= p.signs[param + i * 32];
        if constexpr (op == OutputGrad)
            if (p.scales) z *= p.scales[param + i * 32];
        if constexpr (op == SwiGLUGrad) {
            const Out* saved = static_cast<const Out*>(p.gate_up);
            float g = float(saved[j]), up = float(saved[j + p.width]);
            float sig = 1.f / (1.f + expf(-g));
            y[j + p.width] = Out(z * g * sig);
            z *= up * sig * (1.f + g * (1.f - sig));
        }
        y[j] = Out(z);
    }
}
}  // namespace

extern "C" int transform(const void* x, const int8_t* signs, const float* scales,
                         const int32_t* experts, const int32_t* order, const void* saved,
                         void* y, int rows, int width, int top_k, int num_experts,
                         int op, int float_in, int float_out, cudaStream_t stream) {
    Transform p{x, signs, scales, experts, order, saved, y, rows, width, top_k, num_experts};
    const int grid = (rows * (width / 128) + 3) / 4;
    switch (op) {
        case Rotate:
            transform_warp<Rotate, float, float><<<grid, 128, 0, stream>>>(p);
            break;
        case Input:
            if (float_in) transform_warp<Input, float, BF><<<grid, 128, 0, stream>>>(p);
            else transform_warp<Input, BF, BF><<<grid, 128, 0, stream>>>(p);
            break;
        case InputGrad:
            if (float_out) transform_warp<InputGrad, BF, float><<<grid, 128, 0, stream>>>(p);
            else transform_warp<InputGrad, BF, BF><<<grid, 128, 0, stream>>>(p);
            break;
        case Output: transform_warp<Output, BF, BF><<<grid, 128, 0, stream>>>(p); break;
        case OutputGrad: transform_warp<OutputGrad, BF, BF><<<grid, 128, 0, stream>>>(p); break;
        case SwiGLU: transform_warp<SwiGLU, BF, BF><<<grid, 128, 0, stream>>>(p); break;
        case SwiGLUGrad: transform_warp<SwiGLUGrad, BF, BF><<<grid, 128, 0, stream>>>(p); break;
        default: return int(cudaErrorInvalidValue);
    }
    return int(cudaGetLastError());
}
#endif
