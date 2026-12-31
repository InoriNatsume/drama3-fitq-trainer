"""Chunked FP32 gated delta rule for the backbone. Layout is [B, H, T, D].

Each value head owns a state. Query/key heads are shared by consecutive
value heads, including in the backward reduction. Only chunk boundaries
need a saved state, never the full sequence of rank-one updates.
"""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def supported(q, k, v, g, beta):
    return (
        triton is not None
        and q.is_cuda
        and q.shape == k.shape
        and q.size(0) == v.size(0)
        and q.size(2) == v.size(2)
        and v.size(1) % q.size(1) == 0
        and g.shape == beta.shape == v.shape[:3]
        and 0 < q.size(-1) <= 128
        and 0 < v.size(-1) <= 128
        and all(
            x.device == q.device
            and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
            for x in (q, k, v, g, beta)
        )
    )


if triton is not None:

    @triton.jit
    def _halves(x):
        rows: tl.constexpr = x.shape[0]
        half: tl.constexpr = x.shape[1] // 2
        return tl.split(tl.permute(tl.reshape(x, (rows, 2, half)), (0, 2, 1)))

    @triton.jit
    def _dot64(a, bt):
        a0, a1 = _halves(a)
        b0, b1 = _halves(bt)
        acc = tl.dot(a0, tl.trans(b0), input_precision="ieee")
        return tl.dot(a1, tl.trans(b1), acc, input_precision="ieee")

    @triton.jit
    def _mm(a, b):
        # Keep the live operands of each FP32 dot small on SM89.
        if a.shape[1] == 128:
            a0, a1 = _halves(a)
            b0, b1 = _halves(tl.trans(b))
            return _dot64(a0, b0) + _dot64(a1, b1)
        elif a.shape[1] == 64:
            return _dot64(a, tl.trans(b))
        else:
            return tl.dot(a, b, input_precision="ieee")

    @triton.jit
    def _normalize(
        X,
        Y,
        Inv,
        Grad,
        SB,
        SH,
        ST,
        SD,
        T,
        H: tl.constexpr,
        D: tl.constexpr,
        SCALE: tl.constexpr,
        K: tl.constexpr,
        BACKWARD: tl.constexpr,
    ):
        t = tl.program_id(0) * 16 + tl.arange(0, 16)
        head = tl.program_id(1)
        row = head * T + t
        col = tl.arange(0, K)
        mask = (t[:, None] < T) & (col[None, :] < D)
        offset = row[:, None] * D + col[None, :]
        if BACKWARD:
            y = tl.load(Y + offset, mask, 0.0)
            inv = tl.load(Inv + row, t < T, 0.0)
            dy = tl.load(Grad + offset, mask, 0.0)
            projection = tl.sum(y * dy, 1) / (SCALE * SCALE)
            dx = (dy - y * projection[:, None]) * (inv * SCALE)[:, None]
            tl.store(Grad + offset, dx, mask)
        else:
            # Read the strided split of the convolution directly.
            base = (head // H) * SB + (head % H) * SH
            src = base + t[:, None] * ST + col[None, :] * SD
            x = tl.load(X + src, mask, 0.0).to(tl.float32)
            inv = tl.rsqrt(tl.sum(x * x, 1) + 1.0e-6)
            tl.store(Y + offset, x * (inv * SCALE)[:, None], mask)
            tl.store(Inv + row, inv, t < T)

    @triton.jit
    def _decay(G, t, T, C: tl.constexpr):
        g = tl.load(G + t, t < T, 0.0).to(tl.float32)
        prefix = tl.cumsum(g, 0)
        # Padded lanes add zero. Use the same scan for the tail and diagonal.
        last = tl.sum(tl.where(tl.arange(0, C) == C - 1, prefix, 0.0), 0)
        return prefix, last

    @triton.jit
    def _causal(prefix, C: tl.constexpr):
        i = tl.arange(0, C)
        diff = prefix[:, None] - prefix[None, :]
        return tl.exp(tl.where(i[:, None] >= i[None, :], diff, -float("inf")))

    @triton.jit
    def _prepare(
        Q,
        Key,
        G,
        Beta,
        Mat,
        T,
        GROUP: tl.constexpr,
        D: tl.constexpr,
        K: tl.constexpr,
        C: tl.constexpr,
    ):
        chunk, head = tl.program_id(0), tl.program_id(1)
        i = tl.arange(0, C)
        t = chunk * C + i
        qk = tl.zeros((C, C), tl.float32)
        kk = tl.zeros((C, C), tl.float32)
        for start in range(0, D, K):
            d = start + tl.arange(0, K)
            mask = (t[:, None] < T) & (d[None, :] < D)
            off = (head // GROUP * T + t[:, None]) * D + d[None, :]
            q = tl.load(Q + off, mask, 0.0)
            k = tl.load(Key + off, mask, 0.0)
            qk += _mm(q, tl.trans(k))
            kk += _mm(k, tl.trans(k))
        b = tl.load(Beta + head * T + t, t < T, 0.0).to(tl.float32)
        prefix, _ = _decay(G + head * T, t, T, C)
        decay = _causal(prefix, C)
        base = (head * tl.cdiv(T, C) + chunk) * (3 * C * C)
        pos = base + i[:, None] * C + i[None, :]
        tl.store(Mat + pos, qk * decay)

        # L = strict_lower(decay * K K^T), B = diag(beta).
        # W = (I + LB)^-1. Since (LB)^C = 0, repeated squaring gives
        # the exact finite series in log2(C) stages, without divisions.
        lower = tl.where(i[:, None] > i[None, :], kk * decay, 0.0)
        eye = (i[:, None] == i[None, :]).to(tl.float32)
        power = -lower * b[None, :]
        w = eye + power
        for _stage in tl.static_range(4):  # C = 32, powers 2, 4, 8, 16
            power = _mm(power, power)
            w = w + _mm(w, power)
        tl.store(Mat + pos + C * C, w)
        # Z = (I + BL)^-1 = I - B W L. Valid even for beta == 0.
        z = eye - b[:, None] * _mm(w, lower)
        tl.store(Mat + pos + 2 * C * C, z)

    @triton.jit
    def _scan(
        Q,
        Key,
        V,
        G,
        Beta,
        Mat,
        History,
        U,
        Out,
        DOut,
        DV,
        DG,
        DB,
        T,
        GROUP: tl.constexpr,
        D: tl.constexpr,
        E: tl.constexpr,
        K: tl.constexpr,
        V_TILE: tl.constexpr,
        C: tl.constexpr,
        BACKWARD: tl.constexpr,
    ):
        # One independent slice of the state per program. The loop carries
        # H forward, or its adjoint in reverse. History stores H_in or dH_out.
        tile, head = tl.program_id(0), tl.program_id(1)
        n = tl.cdiv(T, C)
        i = tl.arange(0, C)
        d = tl.arange(0, K)
        e = tile * V_TILE + tl.arange(0, V_TILE)
        state = tl.zeros((K, V_TILE), tl.float32)
        carry = 0.0
        for step in range(n):
            chunk = n - 1 - step if BACKWARD else step
            t = chunk * C + i
            slot = head * n + chunk
            boundary = (slot * D + d[:, None]) * E + e[None, :]
            tl.store(History + boundary, state, (d[:, None] < D) & (e[None, :] < E))
            pos = slot * (3 * C * C) + i[:, None] * C + i[None, :]
            p = tl.load(Mat + pos)
            prefix, last = _decay(G + head * T, t, T, C)
            decay = tl.exp(prefix)
            tail = tl.exp(last - prefix)
            b = tl.load(Beta + head * T + t, t < T, 0.0).to(tl.float32)
            off = (head // GROUP * T + t[:, None]) * D + d[None, :]
            mask = (t[:, None] < T) & (d[None, :] < D)
            k = tl.load(Key + off, mask, 0.0)
            q = tl.load(Q + off, mask, 0.0)
            voff = (head * T + t[:, None]) * E + e[None, :]
            valid = (t[:, None] < T) & (e[None, :] < E)
            v = tl.load(V + voff, valid, 0.0).to(tl.float32)
            if BACKWARD:
                do = tl.load(DOut + voff, valid, 0.0)
                z = tl.load(Mat + pos + 2 * C * C)
                dd = _mm(tl.trans(p), do) + tail[:, None] * _mm(k, state)
                r = _mm(tl.trans(z), dd)
                dv = b[:, None] * r
                tl.store(DV + voff, dv, valid)
                u = tl.load(U + voff, valid, 0.0)
                part = (tile * tl.num_programs(1) + head) * T + t
                tl.store(DB + part, tl.sum(u * r, 1), t < T)
                # <H_in,dH_in> = <H_out,dH_out> + <O,dO> - <V,dV>.
                # Thus dg is a suffix sum, with no inverse decay or division.
                out = tl.load(Out + voff, valid, 0.0)
                flux = tl.sum(out * do - v * dv, 1)
                dg = tl.cumsum(flux, 0, reverse=True) + carry
                tl.store(DG + part, dg, t < T)
                carry = carry + tl.sum(flux, 0)
                state = state * tl.exp(last) + _mm(tl.trans(q), decay[:, None] * do)
                state -= _mm(tl.trans(k), decay[:, None] * dv)
            else:
                w = tl.load(Mat + pos + C * C)
                u = _mm(w, v - decay[:, None] * _mm(k, state))
                tl.store(U + voff, u, valid)
                delta = b[:, None] * u
                out = decay[:, None] * _mm(q, state) + _mm(p, delta)
                tl.store(Out + voff, out, valid)
                state = state * tl.exp(last) + _mm(tl.trans(k), tail[:, None] * delta)

    @triton.jit
    def _backward_qk(
        Q,
        Key,
        G,
        Beta,
        U,
        DOut,
        DV,
        History,
        DHistory,
        DQ,
        DK,
        T,
        GROUP: tl.constexpr,
        D: tl.constexpr,
        E: tl.constexpr,
        K_TILE: tl.constexpr,
        V_WIDTH: tl.constexpr,
        C: tl.constexpr,
    ):
        chunk, shared, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        i = tl.arange(0, C)
        t = chunk * C + i
        d = tile * K_TILE + tl.arange(0, K_TILE)
        off = (shared * T + t[:, None]) * D + d[None, :]
        mask = (t[:, None] < T) & (d[None, :] < D)
        q = tl.load(Q + off, mask, 0.0)
        k = tl.load(Key + off, mask, 0.0)
        dq = tl.zeros((C, K_TILE), tl.float32)
        dk = tl.zeros((C, K_TILE), tl.float32)
        for group in range(GROUP):
            head = shared * GROUP + group
            prefix, last = _decay(G + head * T, t, T, C)
            decay = tl.exp(prefix)
            causal = _causal(prefix, C)
            b = tl.load(Beta + head * T + t, t < T, 0.0).to(tl.float32)
            slot = head * tl.cdiv(T, C) + chunk
            dp = tl.zeros((C, C), tl.float32)
            dl = tl.zeros((C, C), tl.float32)
            for start in range(0, E, V_WIDTH):
                e = start + tl.arange(0, V_WIDTH)
                voff = (head * T + t[:, None]) * E + e[None, :]
                valid = (t[:, None] < T) & (e[None, :] < E)
                delta = b[:, None] * tl.load(U + voff, valid, 0.0)
                do = tl.load(DOut + voff, valid, 0.0)
                dv = tl.load(DV + voff, valid, 0.0)
                dp += _mm(do, tl.trans(delta))
                dl -= _mm(dv, tl.trans(delta))
                boundary = (slot * D + d[:, None]) * E + e[None, :]
                active = (d[:, None] < D) & (e[None, :] < E)
                h = tl.load(History + boundary, active, 0.0)
                dh = tl.load(DHistory + boundary, active, 0.0)
                dq += decay[:, None] * _mm(do, tl.trans(h))
                dk -= decay[:, None] * _mm(dv, tl.trans(h))
                dk += tl.exp(last - prefix)[:, None] * _mm(delta, tl.trans(dh))
            # Differentiate the two local Gram products. K participates
            # on both sides of the strictly lower-triangular solve.
            dp *= causal
            dl = tl.where(i[:, None] > i[None, :], dl * causal, 0.0)
            dq += _mm(dp, k)
            dk += _mm(tl.trans(dp), q) + _mm(dl + tl.trans(dl), k)
        tl.store(DQ + off, dq, mask)
        tl.store(DK + off, dk, mask)


_CHUNK = 32


class _GatedDelta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta):
        batch, heads, length, width = v.shape
        shared, dim = q.size(1), q.size(-1)
        group = heads // shared
        chunks = triton.cdiv(length, _CHUNK)
        k_width = max(16, triton.next_power_of_2(dim))
        v_tile = 16
        grid = (triton.cdiv(width, v_tile), batch * heads)
        norm_grid = (triton.cdiv(length, 16), batch * shared)

        def normalize(x, scale):
            y = torch.empty(x.shape, device=x.device, dtype=torch.float32)
            inv = y.new_empty(x.shape[:3])
            _normalize[norm_grid](
                x,
                y,
                inv,
                None,
                *x.stride(),
                length,
                shared,
                dim,
                scale,
                k_width,
                False,
            )
            return y, inv

        q, qi = normalize(q, dim**-0.5)
        k, ki = normalize(k, 1.0)
        v, g, beta = v.contiguous(), g.contiguous(), beta.contiguous()
        mat = q.new_empty((batch * heads, chunks, 3, _CHUNK, _CHUNK))
        history = q.new_empty((batch * heads, chunks, dim, width))
        u = q.new_empty(v.shape)
        out = torch.empty_like(u)
        _prepare[(chunks, batch * heads)](
            q,
            k,
            g,
            beta,
            mat,
            length,
            group,
            dim,
            min(k_width, 32),
            _CHUNK,
            num_stages=1,
            num_warps=8,
        )
        _scan[grid](
            q,
            k,
            v,
            g,
            beta,
            mat,
            history,
            u,
            out,
            None,
            None,
            None,
            None,
            length,
            group,
            dim,
            width,
            k_width,
            v_tile,
            _CHUNK,
            False,
            num_stages=1,
            num_warps=8,
        )
        ctx.save_for_backward(q, k, qi, ki, v, g, beta, mat, history, u, out)
        ctx.launch = grid, norm_grid, chunks, k_width, v_tile
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, qi, ki, v, g, beta, mat, history, u, out = ctx.saved_tensors
        batch, heads, length, width = v.shape
        shared, dim = q.size(1), q.size(-1)
        group = heads // shared
        grid, norm_grid, chunks, k_width, v_tile = ctx.launch
        dout = dout.contiguous()
        dq, dk = torch.empty_like(q), torch.empty_like(k)
        dv = torch.empty_like(out)
        dh = torch.empty_like(history)
        dg = q.new_empty((grid[0], *g.shape))
        db = torch.empty_like(dg)
        _scan[grid](
            q,
            k,
            v,
            g,
            beta,
            mat,
            dh,
            u,
            out,
            dout,
            dv,
            dg,
            db,
            length,
            group,
            dim,
            width,
            k_width,
            v_tile,
            _CHUNK,
            True,
            num_stages=1,
            num_warps=8,
        )
        k_tile = min(k_width, 32)
        v_width = 32
        _backward_qk[(chunks, batch * shared, triton.cdiv(dim, k_tile))](
            q,
            k,
            g,
            beta,
            u,
            dout,
            dv,
            history,
            dh,
            dq,
            dk,
            length,
            group,
            dim,
            width,
            k_tile,
            v_width,
            _CHUNK,
            num_stages=1,
            num_warps=8,
        )
        for y, inv, grad, scale in ((q, qi, dq, dim**-0.5), (k, ki, dk, 1.0)):
            _normalize[norm_grid](
                None,
                y,
                inv,
                grad,
                *grad.stride(),
                length,
                shared,
                dim,
                scale,
                k_width,
                True,
            )
        return dq, dk, dv, dg.sum(0), db.sum(0)


def gated_delta(q, k, v, g, beta):
    """Run the CUDA implementation with compact query and key heads."""
    with torch.cuda.device(q.device):
        return _GatedDelta.apply(q, k, v, g, beta)
