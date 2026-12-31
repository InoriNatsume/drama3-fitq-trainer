// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Colab Linux, little-endian request/response stream. Diagnostics go to stderr.
#include "say_a/codec.h"
#include "say_a/engine.h"
#include "say_a/prompt.h"
#include "say_a/safetensors.h"
#include "say_a/wav.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace say_a::fitq2 {
extern thread_local const SafetensorsFile* trainer_overlay;
extern thread_local std::set<std::string> trainer_tower_loaded;
extern thread_local bool trainer_prefix32;
extern thread_local int trainer_lora_loaded;
}
using namespace say_a::fitq2;
using Path = std::filesystem::path;

static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

static uint32_t number() {
    uint32_t n;
    if (!std::cin.read(reinterpret_cast<char*>(&n), sizeof n))
        throw std::runtime_error("Incomplete request");
    return n;
}

template<class T>
static std::vector<T> read_array(size_t n) {
    std::vector<T> data(n);
    if (!std::cin.read(reinterpret_cast<char*>(data.data()), n * sizeof(T)))
        throw std::runtime_error("Incomplete array");
    return data;
}

static std::string text() {
    auto n = number();
    if (n == 0 || n > (1u << 20)) throw std::runtime_error("Invalid text length");
    auto bytes = read_array<char>(n);
    return {bytes.data(), n};
}

static void send(uint32_t n) {
    std::cout.write(reinterpret_cast<const char*>(&n), sizeof n);
}

template<class T>
static void send(const std::vector<T>& v) {
    std::cout.write(reinterpret_cast<const char*>(v.data()), v.size()*sizeof(T));
}

static void finish() {
    std::cout.flush();
    if (!std::cout) throw std::runtime_error("Output failed");
}

static PromptFrames prompt(const Qwen3Tokenizer& tok, const Drama3Config& cfg, int speaker,
                           const std::vector<ReferenceTurn>& refs = {}) {
    auto line = text();
    if (extract_speaker_id(line) < 0)
        line = "<|speaker:" + std::to_string(speaker) + "|> " + line;
    if (!refs.empty() && extract_speaker_id(line) != speaker)
        throw std::runtime_error("Reference speaker mismatch");
    auto p = build_drama3_prompt(tok, cfg, line, refs);
    int audio_rows = 0;
    for (const auto& ref : refs) audio_rows += ref.frames;
    if (p.sys_prefix_len < audio_rows)
        throw std::runtime_error("Missing reference audio");
    return p;
}

static auto read_recording(Drama3Codec& codec, int limit) {
    auto n = number();
    if (n == 0 || n > (64u << 20)) throw std::runtime_error("Invalid WAV length");
    auto bytes = read_array<uint8_t>(n);
    auto pcm = load_wav_mono_at_rate_from_bytes(bytes.data(), n);
    if (pcm.empty() || pcm.size() > static_cast<size_t>(limit)*kCodecHopLength)
        throw std::runtime_error("Recording exceeds context");
    return codec.encode_pcm(pcm.data(), pcm.size());
}

static void load_encoder(Drama3Codec& codec, const Path& root) {
    CodecLoadOptions opt;
    opt.device = CodecDevice::Cuda;
    opt.load_decoder = false;
    opt.load_encoder = true;
    codec.load(root / "drama3_codec.safetensors", opt);
}

static void encode(const Path& root, int limit, int speaker) {
    auto cfg = Drama3Config::load_from_file(root / "config.json");
    Qwen3Tokenizer tok;
    tok.load_from_file(root / "tokenizer.json");
    Drama3Codec codec;
    load_encoder(codec, root);
    while (std::cin.peek() != EOF) {
        auto p = prompt(tok, cfg, speaker);
        auto audio = read_recording(codec, limit);
        auto count = audio.num_frames;
        if (audio.num_codebooks != 10 || p.cols != 11 || count < 1 ||
            p.rows + count + 1 > limit || audio.codes.size() != size_t(count)*10)
            throw std::runtime_error("Invalid or overlong utterance");
        auto& rows = p.data;
        rows.resize(size_t(p.rows + count + 1)*11, 0);
        for (int t=0; t<count; ++t) {
            auto* row = rows.data() + (p.rows + t)*11;
            for (int cb=0; cb<10; ++cb) {
                int code = audio.codes[cb*count+t];
                if (code < 0 || code >= cfg.tower.vocab_size)
                    throw std::runtime_error("Invalid codec index");
                row[1+cb] = code;
            }
            row[0] = cfg.semantic_start_token_id + row[1];
        }
        rows[(p.rows+count)*11] = cfg.eos_token_id;
        send(uint32_t(p.rows));
        send(uint32_t(p.rows+count+1));
        send(rows);
        finish();
    }
}

static void extract(Drama3Engine& engine, int limit, bool prefix) {
    const auto& cfg = engine.model().cfg;
    std::vector<int64_t> rows(size_t(limit) * 11);
    std::vector<float> hidden;
    while (std::cin.peek() != EOF) {
        auto p = number(), total = number(), compare = number();
        if (p < 1 || total > unsigned(limit) || total < 3 || p >= total-1)
            throw std::runtime_error("Invalid cache shape");
        if (!std::cin.read(reinterpret_cast<char*>(rows.data()), total * 11 * sizeof(int64_t)))
            throw std::runtime_error("Incomplete array");
        for (uint32_t i=0; i<total; ++i) {
            auto id = rows[i*11];
            if (id < 0 || id >= cfg.text.vocab_size) throw std::runtime_error("Invalid token");
        }
        trainer_prefix32 = prefix;
        hidden = engine.eval_teacher_forced(rows.data(), total, p, true, std::move(hidden)).hidden_gen;
        trainer_prefix32 = false;
        send(hidden);
        if (compare) {
            auto ref = engine.eval_teacher_forced(rows.data(), total, p);
            send(ref.hidden_gen);
            if (prefix) send(ref.c0_logits);
            send(ref.tw_logits);
        }
        finish();
    }
}

static CodecDevice decoder_device() {
    const char* setting = std::getenv("DRAMA_CODEC_DEVICE");
    const std::string_view device = setting ? setting : "auto";
    // Say-A Auto checks free VRAM and retries on CPU on load or decode failure.
    if (device.empty() || device == "auto") return CodecDevice::Auto;
    if (device == "cuda") return CodecDevice::Cuda;
    if (device == "cpu") return CodecDevice::Cpu;
    throw std::invalid_argument("Invalid DRAMA_CODEC_DEVICE");
}

// Resident mode returns little-endian PCM16 as soon as FITQ emits frames.
// Each packet starts with a sample count. Zero ends one independent utterance.
static void stream_audio(Drama3Engine& engine, Drama3Codec& decoder, const Drama3Config& cfg,
                         const PromptFrames& p, const DecodeOptions& options) {
    constexpr int chunk = 8;
    decoder.begin_decode_stream(chunk);
    auto emit = [&](const int64_t* rows, int count, int cols, double) {
        while (count > 0) {
            const int n = std::min(count, chunk);
            auto codes = Drama3Codec::extract_semantic_codes(rows, n, cols,
                cfg.semantic_start_token_id, cfg.semantic_end_token_id);
            rows += n * cols;
            count -= n;
            if (!codes.num_frames) continue;
            auto wav = decoder.decode_stream_chunk(
                codes.codes.data(), codes.num_codebooks, codes.num_frames);
            std::vector<int16_t> pcm;
            pcm.reserve(wav.samples.size());
            for (float x : wav.samples) {
                const long v = std::isfinite(x) ? std::lround(double(x) * 32767.0) : 0;
                pcm.push_back(static_cast<int16_t>(std::clamp(v, -32768L, 32767L)));
            }
            if (pcm.size() != size_t(codes.num_frames) * kCodecHopLength)
                throw std::runtime_error("Invalid codec output");
            send(uint32_t(pcm.size()));
            send(pcm);
            finish();
        }
        return true;
    };
    try {
        engine.generate(p.data.data(), p.rows, options, emit, p.sys_prefix_len);
    } catch (...) {
        decoder.end_decode_stream();
        throw;
    }
    decoder.end_decode_stream();
    send(0u);
    finish();
}

int main(int argc, char** argv) try {
    if (argc < 5) return 2;
    std::string mode = argv[1];
    Path root = argv[2];
    int limit = std::stoi(argv[3]), speaker = std::stoi(argv[4]);
    if (limit < 3 || limit > 65536 || speaker < 0 || speaker > kMaxSpeakerId) return 2;
    if (mode == "encode") {
        encode(root, limit, speaker);
        return 0;
    }
    SafetensorsFile overlay;
    if (mode == "sample" || mode == "clone" || mode == "serve" || mode == "joint_eval") {
        if (argc != 9 && argc != 10) return 2;
        if (std::string(argv[5]) != "-") {
            overlay.open(argv[5]);
            trainer_overlay = &overlay;
        }
    } else if (mode != "hidden" && mode != "prefix32") return 2;
    std::vector<ReferenceTurn> refs;
    if (mode == "clone") {
        auto count = number();
        if (!count || count >= unsigned(limit)) throw std::runtime_error("Invalid reference count");
        Drama3Codec encoder;
        load_encoder(encoder, root);
        int remaining = limit;
        for (uint32_t i = 0; i < count; ++i) {
            auto& ref = refs.emplace_back();
            ref.speaker_id = speaker;
            ref.text = text();
            if (extract_speaker_id(ref.text) < 0)
                ref.text = "<|speaker:" + std::to_string(speaker) + "|> " + ref.text;
            if (extract_speaker_id(ref.text) != speaker)
                throw std::runtime_error("Wrong speaker in transcript");
            auto audio = read_recording(encoder, remaining);
            if (audio.num_frames < 1 || audio.num_frames >= remaining || audio.num_codebooks != 10)
                throw std::runtime_error("Invalid reference audio");
            ref.frames = audio.num_frames;
            ref.num_codebooks = audio.num_codebooks;
            ref.codes = std::move(audio.codes);
            remaining -= ref.frames;
            send(uint32_t(ref.frames));
            finish();
        }
    }
    PlanRequest req;
    req.device_index = 0;
    req.requested_dtype = DTYPE_BF16;
    req.max_seq_len = limit;
    std::shared_ptr<Drama3Model> model = load_drama3_model(root,req);
    if (trainer_lora_loaded != (argc == 10 ? std::stoi(argv[9]) : 0))
        throw std::runtime_error("Backbone LoRA count mismatch");
    if (trainer_overlay && (trainer_tower_loaded.empty() ||
        trainer_tower_loaded.size() + 2u * trainer_lora_loaded != overlay.num_tensors()))
        throw std::runtime_error("Incomplete Audio Tower overlay");
    if (model->cfg.tower.num_codebooks != 10 || model->cfg.text.hidden_size != 2048 ||
        model->cfg.tower.vocab_size != 4096) return 5;
    Drama3Engine engine(model);
    if (mode == "hidden" || mode == "prefix32" || mode == "joint_eval") {
        extract(engine, limit, mode != "hidden");
        return 0;
    }
    Qwen3Tokenizer tok;
    tok.load_from_file(root / "tokenizer.json");
    DecodeOptions options;
    options.seed = std::stoi(argv[6]);
    options.temperature = std::stof(argv[7]);
    options.top_p = std::stof(argv[8]);
    Drama3Codec decoder;
    CodecLoadOptions opts;
    // The resident GPU1 handshake commits the entire stream to CUDA.
    opts.device = mode == "serve" ? CodecDevice::Cuda : decoder_device();
    opts.cuda_device = req.device_index;
    decoder.load(root / "drama3_codec.safetensors",opts);
    if (!decoder.has_decoder() || (opts.device == CodecDevice::Cuda && !decoder.using_cuda()))
        throw std::runtime_error("Requested decoder unavailable");
    if (mode == "serve") {
        std::cout.write("GPU1", 4);
        finish();
    }
    while (std::cin.peek() != EOF) {
        if (mode == "serve") {
            PromptFrames p;
            try {
                p = prompt(tok, model->cfg, speaker);
            } catch (const std::invalid_argument&) {
                send(0u);
                finish();
                continue;
            }
            if (p.rows >= limit) {
                send(0u);
                finish();
                continue;
            }
            stream_audio(engine, decoder, model->cfg, p, options);
            continue;
        }
        auto p = prompt(tok,model->cfg,speaker,refs);
        if (p.rows >= limit) throw std::runtime_error("Prompt exceeds context");
        Path output = text();
        auto y = engine.generate(p.data.data(),p.rows,options,nullptr,p.sys_prefix_len);
        auto codes = Drama3Codec::extract_semantic_codes(y.frames.data(), y.num_frames,
            y.frame_cols,model->cfg.semantic_start_token_id,model->cfg.semantic_end_token_id);
        if (codes.num_frames < 1) throw std::runtime_error("No audio");
        auto wav = decoder.decode_codes(codes.codes.data(),codes.num_codebooks,codes.num_frames);
        write_wav_pcm16_atomic(output,wav.samples.data(),wav.samples.size(),wav.sample_rate);
        send(uint32_t(wav.samples.size()));
        finish();
    }
    return 0;
} catch (const std::exception&) {
    std::cerr << "Drama bridge failed while processing the current request.\n";
    return 5;
}
