"""Synthetic tests for the trainable Drama 3 suffix on the Colab runtime."""

import os
import unittest
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from drama_trainer.backends.drama3.model.backbone import (
    BackboneSuffix,
    TextShape,
    _causal_attention,
    _gated_delta,
    _linear_delta,
    _route,
    delta_weights,
)
from drama_trainer.backends.drama3.model.tower import LoRA


def recurrent_reference(q, k, v, g, beta):
    q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt() / q.size(-1) ** 0.5
    k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    s = q.new_zeros((*q.shape[:2], q.size(-1), v.size(-1)))
    outputs = []
    for t in range(q.size(2)):
        s = s * g[:, :, t, None, None].exp()
        key = k[:, :, t : t + 1]
        correction = beta[:, :, t, None, None] * (v[:, :, t : t + 1] - key @ s)
        s = s + key.transpose(-1, -2) @ correction
        outputs.append(q[:, :, t : t + 1] @ s)
    return torch.cat(outputs, 2)


class TinyExperts(nn.Module):
    def forward(self, x, ids, weights):
        return x.float() * ((ids + 1) * weights).sum(-1, keepdim=True) / 10


def toy_suffix():
    cfg = TextShape(
        hidden_size=8,
        num_hidden_layers=2,
        layer_types=("linear_attention", "full_attention"),
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        partial_rotary_factor=0.5,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=6,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
    )

    def w(*dims):
        return torch.randn(*dims) * 0.2

    weights = {"model.language_model.norm.weight": w(8), "lm_head.weight": w(11, 8)}
    for i in range(2):
        layer = {
            "input_layernorm.weight": w(8),
            "post_attention_layernorm.weight": w(8),
            "mlp.shared_expert_gate.weight": w(1, 8),
            "mlp.gate.weight": w(4, 8),
            "mlp.shared_expert.gate_proj.weight": w(6, 8),
            "mlp.shared_expert.up_proj.weight": w(6, 8),
            "mlp.shared_expert.down_proj.weight": w(8, 6),
        }
        if i == 0:
            layer.update(
                {
                    "linear_attn.in_proj_qkv.weight": w(16, 8),
                    "linear_attn.in_proj_z.weight": w(8, 8),
                    "linear_attn.out_proj.weight": w(8, 8),
                    "linear_attn.in_proj_a.weight": w(2, 8),
                    "linear_attn.in_proj_b.weight": w(2, 8),
                    "linear_attn.A_log": w(2),
                    "linear_attn.dt_bias": w(2),
                    "linear_attn.conv1d.weight": w(16, 1, 4),
                    "linear_attn.norm.weight": w(4),
                }
            )
        else:
            layer.update(
                {
                    "self_attn.q_proj.weight": w(16, 8),
                    "self_attn.k_proj.weight": w(4, 8),
                    "self_attn.v_proj.weight": w(4, 8),
                    "self_attn.o_proj.weight": w(8, 8),
                    "self_attn.q_norm.weight": w(4),
                    "self_attn.k_norm.weight": w(4),
                }
            )
        weights.update(
            {f"model.language_model.layers.{i}.{k}": v for k, v in layer.items()}
        )
    experts = {i: TinyExperts() for i in range(2)}
    tuning = LoRA(
        rank=2, alpha=4, dropout=0, groups=("backbone_attn", "backbone_shared_mlp")
    )
    return BackboneSuffix(cfg, 0, weights, experts, tuning), weights, tuning


class BackboneTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)

    def test_chunked_delta_matches_recurrence_and_gradients(self):
        inputs = [
            torch.randn(2, 3, 13, d, dtype=torch.float64, requires_grad=True)
            for d in (4, 4, 5)
        ]
        inputs += [
            (-torch.rand(2, 3, 13, dtype=torch.float64)).requires_grad_(),
            torch.rand(2, 3, 13, dtype=torch.float64, requires_grad=True),
        ]
        direct = recurrent_reference(*inputs)
        chunked = _gated_delta(*inputs, chunk_size=6)
        torch.testing.assert_close(chunked, direct)
        upstream = torch.randn_like(direct)
        expected = torch.autograd.grad(direct, inputs, upstream)
        actual = torch.autograd.grad(chunked, inputs, upstream)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b)

    def test_topk_boundary_tie(self):
        ids, weights = _route(torch.tensor([[0.5, 1.0, 0.5, 1.0]]), 3)
        self.assertEqual(ids.tolist(), [[1, 3, 0]])
        torch.testing.assert_close(weights.sum(-1), torch.ones(1))

    def test_route_stable_ids_weights_and_gradients(self):
        self._check_route_stable_ids_weights_and_gradients("cpu")

    @pytest.mark.cuda
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_route_stable_ids_weights_and_gradients_cuda(self):
        self._check_route_stable_ids_weights_and_gradients("cuda")

    def _check_route_stable_ids_weights_and_gradients(self, device):
        for dtype in (torch.float32, torch.bfloat16):
            logits = torch.randn(19, 256, device=device, dtype=dtype)
            logits[:5].round_()
            logits[0].zero_()
            logits[1, ::3] = 1000
            logits[2, 0] = 1000  # underflow ties among the other probabilities
            logits[3, :10] = 4
            logits.requires_grad_()
            for count in (1, 8, 256):
                probs = logits.float().softmax(-1)
                ref = probs.argsort(dim=-1, descending=True, stable=True)[:, :count]
                want = probs.gather(-1, ref)
                want = (want / want.sum(-1, keepdim=True)).to(dtype).float()
                ids, actual = _route(logits, count)
                self.assertTrue(ids.is_contiguous())
                torch.testing.assert_close(ids, ref)
                torch.testing.assert_close(actual, want)
                grad = torch.randn_like(want)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, logits, grad)[0],
                    torch.autograd.grad(want, logits, grad)[0],
                )

    def test_rope_cache(self):
        self._check_rope_cache("cpu")

    @pytest.mark.cuda
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_rope_cache_cuda(self):
        self._check_rope_cache("cuda")

    def _check_rope_cache(self, target_device):
        model, _, _ = toy_suffix()
        keys = set(model.state_dict())
        with torch.inference_mode():
            first = model._rope(torch.empty(1, 9, 8))
        short = model._rope(torch.empty(2, 4, 8))
        for x, y in zip(first, short, strict=True):
            self.assertEqual(x.data_ptr(), y.data_ptr())
            torch.testing.assert_close(x[:4], y)
            self.assertFalse(y.is_inference())
        previous = first
        cases = [("cpu", 15, torch.float32), ("cpu", 7, torch.bfloat16)]
        if target_device == "cuda":
            cases.append(("cuda", 7, torch.bfloat16))
        for device, length, dtype in cases:
            x = torch.empty(1, length, 8, device=device, dtype=dtype)
            actual = model._rope(x)
            self.assertNotEqual(actual[0].data_ptr(), previous[0].data_ptr())
            pos = torch.arange(length, device=device).float()
            dim = model.cfg.rot_dim
            idx = torch.arange(0, dim, 2, device=device).float()
            angle = torch.outer(pos, model.cfg.rope_theta ** (-idx / dim))
            for table, expected in zip(actual, (angle.cos(), angle.sin()), strict=True):
                torch.testing.assert_close(
                    table, expected.to(dtype).float(), atol=0, rtol=0
                )
            previous = actual
        self.assertEqual(keys, set(model.state_dict()))

    def test_causal_gqa_and_legacy_fallback(self):
        self._check_causal_gqa_and_legacy_fallback("cpu")

    @pytest.mark.cuda
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_causal_gqa_and_legacy_fallback_cuda(self):
        self._check_causal_gqa_and_legacy_fallback("cuda")

    def _check_causal_gqa_and_legacy_fallback(self, device):
        sdpa = F.scaled_dot_product_attention

        def legacy(q, k, v, *, is_causal):
            return sdpa(q, k, v, is_causal=is_causal)

        q, k, v = inputs = [
            torch.randn(2, h, 13, 32, device=device, requires_grad=True)
            for h in (16, 2, 2)
        ]
        ref = sdpa(
            q, k.repeat_interleave(8, 1), v.repeat_interleave(8, 1), is_causal=True
        )
        grad = torch.randn_like(ref)
        expected = torch.autograd.grad(ref, inputs, grad)
        for fn in (sdpa, legacy):
            with patch.object(F, "scaled_dot_product_attention", fn):
                actual = _causal_attention(q, k, v)
            torch.testing.assert_close(actual, ref, atol=2e-5, rtol=2e-5)
            for a, b in zip(
                torch.autograd.grad(actual, inputs, grad), expected, strict=True
            ):
                torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)

    def test_grouped_delta_fallback(self):
        q, k = torch.randn(2, 2, 3, 35, 8).unbind()
        v = torch.randn(2, 6, 35, 7)
        g, b = torch.rand(2, 2, 6, 35).unbind()
        actual = _linear_delta(q, k, v, -g, b)
        ref = recurrent_reference(
            q.repeat_interleave(2, 1), k.repeat_interleave(2, 1), v, -g, b
        )
        torch.testing.assert_close(actual, ref)

    def test_linear_attention_padding_and_gated_norm(self):
        model, _, _ = toy_suffix()
        layer = model.layers["0"]
        h = torch.randn(2, 11, 8, requires_grad=True)
        qkv = layer.qkv(h).transpose(1, 2)
        conv = F.conv1d(F.pad(qkv, (3, 0)), layer.conv, groups=16)
        q, k, v = F.silu(conv.transpose(1, 2)).split((4, 4, 8), -1)
        g = -layer.a_log.exp() * F.softplus(F.linear(h, layer.a_proj) + layer.dt_bias)
        beta = F.linear(h, layer.b_proj).sigmoid()
        state = recurrent_reference(
            q.unsqueeze(1).expand(-1, 2, -1, -1),
            k.unsqueeze(1).expand(-1, 2, -1, -1),
            v.unflatten(-1, (2, 4)).transpose(1, 2),
            g.transpose(1, 2),
            beta.transpose(1, 2),
        ).transpose(1, 2)
        rms = (state.square().mean(-1, keepdim=True) + layer.cfg.rms_norm_eps).rsqrt()
        gated = (state * rms * layer.gate_norm).flatten(-2) * F.silu(layer.z(h))
        expected = layer.linear_out(gated)
        actual = layer._linear_attention(h)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, h, grad)[0],
            torch.autograd.grad(expected, h, grad)[0],
        )

    def test_compact_router(self):
        model, _, _ = toy_suffix()
        layer = model.layers["0"]
        h = torch.randn(2, 11, 8, requires_grad=True)
        valid = torch.tensor([0, 3, 7, 10, 11, 15])
        dense = layer._moe(h).flatten(0, 1)[valid]
        compact = layer._moe(h, valid=valid).flatten(0, 1)[valid]
        torch.testing.assert_close(compact, dense)
        torch.testing.assert_close(
            torch.autograd.grad(compact.sum(), h)[0],
            torch.autograd.grad(dense.sum(), h)[0],
        )

    @pytest.mark.cuda
    @unittest.skipIf(os.environ.get("TRITON_INTERPRET") == "1", "interpreter enabled")
    def test_triton_delta(self):
        self._check_triton_delta()

    @unittest.skipUnless(
        os.environ.get("TRITON_INTERPRET") == "1", "interpreter disabled"
    )
    def test_triton_delta_cpu_interpreter(self):
        self._check_triton_delta()

    def _check_triton_delta(self):
        from drama_trainer.backends.drama3.kernels import triton_delta as td

        interpret = os.environ.get("TRITON_INTERPRET") == "1"
        if td.triton is None or not (interpret or torch.cuda.is_available()):
            self.skipTest("requires CUDA + Triton or the Triton CPU interpreter")
        device = "cpu" if interpret else "cuda"
        cases = [
            (2, 2, 4, 35, 17, 23),
            (1, 1, 1, 32, 16, 16),
            (1, 16, 32, 67, 128, 128),
        ]
        for batch, hk, hv, t, d, e in cases:
            with self.subTest(shape=(batch, hk, hv, t, d, e)):
                dtype = torch.bfloat16 if not interpret and d == 128 else torch.float32
                q, k, v = [
                    torch.randn(batch, t, h, w, device=device, dtype=dtype).transpose(
                        1, 2
                    )
                    for h, w in ((hk, d), (hk, d), (hv, e))
                ]
                g = -torch.rand(batch, t, hv, device=device).transpose(1, 2)
                g[:, :, 3] = -120
                beta = torch.rand_like(g)
                beta[:, :, ::7] = 0
                inputs = [a.requires_grad_() for a in (q, k, v, g, beta)]
                ref = _gated_delta(
                    q.float().repeat_interleave(hv // hk, 1),
                    k.float().repeat_interleave(hv // hk, 1),
                    v.float(),
                    g,
                    beta,
                )
                if interpret:
                    actual = td._GatedDelta.apply(*inputs)
                else:
                    self.assertTrue(td.supported(*inputs))
                    with patch(
                        "drama_trainer.backends.drama3.model.backbone._gated_delta",
                        side_effect=AssertionError,
                    ):
                        actual = _linear_delta(*inputs)
                grad = torch.randn_like(ref)
                torch.testing.assert_close(actual, ref, atol=2e-5, rtol=2e-4)
                expected = torch.autograd.grad(ref, inputs, grad)
                result = torch.autograd.grad(actual, inputs, grad)
                for name, a, b in zip(
                    ("q", "k", "v", "g", "beta"), result, expected, strict=True
                ):
                    with self.subTest(gradient=name):
                        tol = 0.008 if a.dtype == torch.bfloat16 else 3e-4
                        torch.testing.assert_close(a, b, atol=3e-5, rtol=tol)

    def test_causality_checkpointing_and_export(self):
        suffix, weights, tuning = toy_suffix()
        x = torch.randn(2, 9, 8)
        suffix.eval()
        initial, logits = suffix(x)
        self.assertEqual(initial.shape, (2, 9, 8))
        self.assertEqual(logits.shape, (2, 9, 11))
        torch.testing.assert_close(logits, initial @ weights["lm_head.weight"].T)
        changed = x.clone()
        changed[:, 5:] = torch.randn_like(changed[:, 5:])
        torch.testing.assert_close(suffix(changed)[0][:, :5], initial[:, :5])
        suffix.set_adapters(False)
        torch.testing.assert_close(suffix(x)[0], initial)
        suffix.set_adapters(True)
        suffix.train()
        suffix(x)[1].square().mean().backward()
        for key, p in suffix.named_parameters():
            self.assertIsNotNone(p.grad, key)
            self.assertTrue(torch.isfinite(p.grad).all(), key)
            if key.endswith(".b"):
                self.assertGreater(float(p.grad.abs().max()), 0, key)
                with torch.no_grad():
                    p.normal_(0, 0.03)
        self.assertTrue(all(k.endswith((".a", ".b")) for k in suffix.state_dict()))
        state = {f"backbone.{k}": v for k, v in suffix.state_dict().items()}
        state["tower.blocks.0.q.a"] = torch.ones(1)
        deltas = delta_weights(state, tuning)
        self.assertEqual(len(deltas), 13)
        merged = suffix.merged_weights()
        self.assertEqual(set(merged), set(deltas))
        for key, (a, b) in deltas.items():
            torch.testing.assert_close(merged[key], weights[key] + b @ a)
        del state["backbone.layers.0.qkv.a"]
        with self.assertRaises(ValueError):
            delta_weights(state, tuning)
