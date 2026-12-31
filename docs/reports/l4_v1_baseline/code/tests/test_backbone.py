"""Synthetic tests for the trainable Drama 3 suffix on the Colab runtime."""

import unittest

import torch
from torch import nn

from drama_trainer.backbone import (
    BackboneSuffix,
    TextShape,
    _gated_delta,
    _route,
    delta_weights,
)
from drama_trainer.tower import LoRA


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
