"""Synthetic joint-loss and adapter checks for the Colab test suite."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from test_training import example, tiny_weights
from torch import nn
from torch.nn import functional as F

from drama_trainer.backends.drama3 import register_drama3_backend
from drama_trainer.backends.drama3.data.cache import (
    batch,
    cache,
    cached_rows,
    comparison_record,
    save_record,
    state_path,
)
from drama_trainer.backends.drama3.model.joint import JointModel, semantic_sum
from drama_trainer.backends.drama3.model.tower import (
    ATTN,
    FFN,
    AudioTower,
    LoRA,
    Projection,
    Shape,
    _causal_attention,
    norm,
    rotate,
)
from drama_trainer.backends.drama3.say_a.parity import compare_scores
from drama_trainer.backends.drama3.say_a.runtime import Run
from drama_trainer.backends.drama3.say_a.sampling import backbone_overlay
from drama_trainer.config import Config, ConfigError, Dataset, Failure
from drama_trainer.core.loop import Settings, update


def _unfused(block, bases, h, e, angles, enabled):
    """Original per-projection math, including the independent dropout draws."""
    cfg = block.cfg
    eps = cfg.norm_eps

    def project(name, x):
        out = F.linear(x, bases[name])
        if not enabled:
            return out
        m = getattr(block, name)
        delta = F.linear(F.linear(m.dropout(x.float()), m.a), m.b)
        return (out.float() + delta * m.scale).to(out.dtype)

    def heads(t):
        return t.unflatten(-1, (-1, cfg.head_dim)).transpose(1, 2)

    def rope(t):
        cos, sin = angles
        width = 2 * cos.size(-1)
        part = t[..., :width].float()
        if cfg.rotary_interleaved:
            a, b = part[..., ::2], part[..., 1::2]
        else:
            a, b = part.chunk(2, -1)
        pair = (a * cos - b * sin, a * sin + b * cos)
        z = (
            torch.stack(pair, -1).flatten(-2)
            if cfg.rotary_interleaved
            else torch.cat(pair, -1)
        )
        return torch.cat((z.to(t.dtype), t[..., width:]), -1)

    x = project(
        "eh", torch.cat((norm(e, block.enorm, eps), norm(h, block.hnorm, eps)), -1)
    )
    y = norm(x, block.anorm, eps)
    q = rope(norm(heads(project("q", y)), block.qnorm, eps))
    k = rope(norm(heads(project("k", y)), block.knorm, eps))
    v = heads(project("v", y))
    repeat = cfg.n_head // cfg.n_local_heads
    a = (
        F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(repeat, 1),
            v.repeat_interleave(repeat, 1),
            is_causal=True,
        )
        .transpose(1, 2)
        .flatten(-2)
    )
    gated = (a.float() * project("gate", y).float().sigmoid()).to(a.dtype)
    x = x + project("out", gated)
    y = norm(x, block.fnorm, eps)
    ff = (F.silu(project("w1", y).float()) * project("w3", y).float()).to(y.dtype)
    return norm(x + project("w2", ff), block.final, eps)


class FusedTowerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.cfg = Shape(
            dim=32,
            n_head=4,
            n_local_heads=2,
            head_dim=8,
            intermediate_size=48,
            shared_enrichment_layers=0,
            num_codebooks=2,
            vocab_size=16,
            rotary_percent=0.5,
        )

    def _check_block(self, dtype, device, training):
        cfg = self.cfg
        weights = {
            k: w.to(device=device, dtype=dtype) for k, w in tiny_weights(cfg).items()
        }
        tuning = LoRA(rank=4, alpha=6, dropout=0.25)
        tower = AudioTower(cfg, weights, tuning).train(training)
        block = tower.blocks[0]
        with torch.no_grad():
            for name, p in block.named_parameters():
                if name.endswith(".b"):
                    p.normal_(std=0.1)

        prefix = cfg.prefix(0)
        q = cfg.n_head * cfg.head_dim
        kv = cfg.n_local_heads * cfg.head_dim
        qkv = ("q", "gate", "k", "v")
        spans = weights[prefix + ATTN + "wqkv.weight"].split((q, q, kv, kv))
        names = {
            "eh": "eh_proj",
            "out": ATTN + "wo",
            "w1": FFN + "w1",
            "w2": FFN + "w2",
            "w3": FFN + "w3",
        }
        bases = {key: weights[prefix + name + ".weight"] for key, name in names.items()}
        bases.update(zip(qkv, spans))
        keys = {f"blocks.0.{name}.{factor}" for name in bases for factor in ("a", "b")}
        self.assertEqual(set(tower.state_dict()), keys)
        self.assertEqual(
            set(tower.state_dict(prefix="tower.")), {"tower." + k for k in keys}
        )
        self.assertTrue(all(p.dtype == torch.float32 for p in tower.parameters()))

        def merged(name):
            m = getattr(block, name)
            return (
                bases[name].float() + (tuning.alpha / tuning.rank) * (m.b @ m.a)
            ).to(dtype)

        expected = {
            prefix + name + ".weight": merged(key) for key, name in names.items()
        }
        expected[prefix + ATTN + "wqkv.weight"] = torch.cat(
            [merged(key) for key in qkv]
        )
        torch.testing.assert_close(block.merged_weights(), expected, rtol=0, atol=0)

        h, e = (
            torch.randn(2, 7, cfg.dim, device=device, dtype=dtype, requires_grad=True)
            for _ in range(2)
        )
        angles = tower._angles(h)
        upstream = torch.randn_like(h)
        inputs = {"h": h, "e": e, **dict(block.named_parameters())}

        def check(actual, reference, name):
            if dtype == torch.float32:
                torch.testing.assert_close(
                    actual, reference, rtol=2e-5, atol=5e-6, msg=name
                )
            else:
                # BF16 GQA and the shared input gradient round at different points.
                error = (actual.float() - reference.float()).norm()
                self.assertLessEqual(
                    error.item(), 0.03 * reference.float().norm().item(), name
                )

        torch.manual_seed(123)
        ref = _unfused(block, bases, h, e, angles, True)
        ref_grads = torch.autograd.grad(ref, tuple(inputs.values()), upstream)
        torch.manual_seed(123)
        out = block(h, e, angles)
        check(out, ref, "output")
        grads = torch.autograd.grad(out, tuple(inputs.values()), upstream)
        for name, grad, ref_grad in zip(inputs, grads, ref_grads):
            check(grad, ref_grad, name)

        tower.set_adapters(False)
        self.assertEqual(block.merged_weights(), {})
        with patch.object(F, "linear", wraps=F.linear) as linear:
            disabled = block(h, e, angles)
        self.assertEqual(linear.call_count, 5)
        self.assertIs(linear.call_args_list[1].args[1], block._wqkv_base)
        self.assertIs(linear.call_args_list[3].args[1], block._w13_base)
        check(disabled, _unfused(block, bases, h, e, angles, False), "disabled")
        tower.set_adapters(True)
        self.assertEqual(set(tower.state_dict()), keys)
        torch.testing.assert_close(block.merged_weights(), expected, rtol=0, atol=0)

    def test_unfused_parity(self):
        self._check_block(torch.float32, "cpu", training=True)
        self.cfg = replace(self.cfg, rotary_interleaved=False)
        self._check_block(torch.bfloat16, "cpu", training=False)

    @pytest.mark.cuda
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_unfused_parity_cuda(self):
        self.cfg = replace(self.cfg, n_head=16, head_dim=256, rotary_percent=0.25)
        self._check_block(torch.bfloat16, "cuda", training=True)

    def test_rope_cache_and_base_views(self):
        tower = AudioTower(self.cfg, tiny_weights(self.cfg), LoRA(rank=2))
        h = torch.randn(1, 7, self.cfg.dim).bfloat16()
        with torch.inference_mode():
            full = tower._angles(h)
        short = tower._angles(h[:, :4])
        for cached, view in zip(full, short):
            self.assertEqual(cached.data_ptr(), view.data_ptr())
        x = torch.randn(1, 2, 4, 8, requires_grad=True)
        rotate(x, short, False).sum().backward()
        self.assertIsNotNone(x.grad)
        larger = tower._angles(h.repeat(1, 2, 1))
        self.assertEqual(larger[0].size(0), 14)
        fresh = tower._angles(h.float())
        angle = torch.outer(
            torch.arange(7).float(),
            self.cfg.rope_base ** (-torch.arange(0, 4, 2).float() / 4),
        )
        for bf, fp, expected in zip(full, fresh, (angle.cos(), angle.sin())):
            torch.testing.assert_close(bf, expected.bfloat16().float(), rtol=0, atol=0)
            torch.testing.assert_close(fp, expected, rtol=0, atol=0)

        block = tower.float().blocks[0]
        for base, projections in (
            (block._wqkv_base, (block.q, block.gate, block.k, block.v)),
            (block._w13_base, (block.w1, block.w3)),
        ):
            self.assertTrue(base.is_contiguous())
            offset = 0
            for proj in projections:
                self.assertEqual(proj.base.data_ptr(), base[offset].data_ptr())
                offset += proj.base.size(0)

    def test_gqa_fallback(self):
        q = torch.randn(2, 4, 5, 8)
        k, v = torch.randn(2, 2, 2, 5, 8)
        sdpa = F.scaled_dot_product_attention
        ref = sdpa(
            q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True
        )
        torch.testing.assert_close(_causal_attention(q, k, v), ref)

        def legacy(q, k, v, *, is_causal):
            return sdpa(q, k, v, is_causal=is_causal)

        with patch.object(F, "scaled_dot_product_attention", legacy):
            torch.testing.assert_close(_causal_attention(q, k, v), ref)
        with patch.object(
            F, "scaled_dot_product_attention", side_effect=RuntimeError("out of memory")
        ) as call:
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                _causal_attention(q, k, v)
            call.assert_called_once()

    def test_checkpointed_forward_reuses_inference_cache(self):
        cfg = replace(self.cfg, num_codebooks=3, semantic_start_token_id=10)
        tower = AudioTower(
            cfg, tiny_weights(cfg), LoRA(rank=2, dropout=0), checkpointing=True
        )
        frames = torch.zeros(1, 6, 4, dtype=torch.long)
        frames[..., 0] = cfg.semantic_start_token_id
        mask = torch.ones(1, 5, dtype=torch.bool)
        h = torch.randn(1, 5, cfg.dim, dtype=torch.bfloat16, requires_grad=True)
        with torch.inference_mode():
            expected = tower.eval()(h, frames, mask)
        with patch.object(
            torch, "outer", side_effect=AssertionError("unexpected RoPE rebuild")
        ):
            actual = tower.train()(h, frames, mask)
            actual.sum().backward()
        torch.testing.assert_close(actual, expected)
        self.assertTrue(torch.isfinite(h.grad).all())


class TinySuffix(nn.Module):
    def __init__(self, cfg, tuning):
        super().__init__()
        self.proj = Projection(torch.eye(cfg.dim).bfloat16(), tuning)
        self.register_buffer(
            "head", torch.randn(cfg.vocab_size + 1, cfg.dim), persistent=False
        )

    def forward(self, prefix):
        h = self.proj(prefix)
        return h, F.linear(h.float(), self.head)

    def set_adapters(self, enabled):
        self.proj.enabled = enabled


class JointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        cfg = self.cfg = Shape(
            dim=16,
            n_head=2,
            n_local_heads=1,
            head_dim=8,
            intermediate_size=32,
            vocab_size=16,
            rotary_percent=0.5,
            semantic_start_token_id=50,
            eos_token_id=2,
        )
        self.records: list[dict] = [
            {**example(cfg, 3, 4), "split_layer": 32},
            {**example(cfg, 2, 1), "split_layer": 32},
        ]
        self.records[0]["frames"][1, 0] = cfg.eos_token_id
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run_joint = self.make_run(backbone_suffix_layers=8)

    def make_run(self, **opts):
        p = self.root
        lora = {"rank": 2, "alpha": 4, "dropout": 0.0, **opts}
        cfg = Config(
            Dataset(p, p / "data.csv", "audio", "text"), p, p, p, {"lora": lora}
        )
        return Run(cfg, p / "bridge", 12, 0, self.cfg, {}, [], "base", "test")

    def test_comparison_preserves_training_fingerprint(self):
        run = self.run_joint
        rows = [(2, self.root / "a", "a", "A"), (3, self.root / "b", "b", "B")]
        extra = {
            k: torch.ones(1)
            for k in ("native_hidden", "reference", "semantic_reference")
        }
        save_record(state_path(run, "A"), {**self.records[0], **extra})
        path = state_path(run, "B")
        save_record(path, self.records[1])
        original = path.read_bytes()
        with (
            patch(
                "drama_trainer.backends.drama3.data.cache.build_rows", return_value=rows
            ) as build,
            patch("drama_trainer.backends.drama3.data.cache.bridge") as bridge,
            patch(
                "drama_trainer.backends.drama3.data.cache.extract",
                return_value={**self.records[1], **extra},
            ),
        ):
            before = cached_rows(run)[1]
            self.assertIn("reference", comparison_record(run))
            build.return_value = rows[::-1]
            self.assertEqual(cache(run)["reused"], 2)
            self.assertIn("semantic_reference", comparison_record(run))
            cache(run)
            bridge.assert_called_once_with(run, "prefix32")
            self.assertEqual(path.read_bytes(), original)
            build.return_value = rows
            self.assertEqual(cached_rows(run)[1], before)
            build.return_value = rows[::-1]
            save_record(
                path, {**self.records[1], "hidden": self.records[1]["hidden"] + 1}
            )
            with self.assertRaises(Failure):
                comparison_record(run)

    def test_parity_checks_each_head_and_kl(self):
        ref = torch.ones(4, 9, 16)
        self.assertEqual(
            len(compare_scores(ref, ref, "codebook", {})["per_codebook"]), 9
        )
        changed = ref.clone()
        changed[:, 4] += 0.04  # global relative L2 is only 0.0133
        with self.assertRaisesRegex(Failure, "q5"):
            compare_scores(changed, ref, "adapted_codebook", {})
        changed[:, 4, 0] += 3
        with self.assertRaisesRegex(Failure, "q5"):
            compare_scores(changed, ref, "codebook", {"codebook_max_l2": 10})
        with self.assertRaisesRegex(Failure, "EOS"):
            compare_scores(ref[:, 0] * 2, ref[:, 0], "semantic", {})

    def test_configuration_and_wrong_cache_boundary(self):
        old = self.make_run()
        self.assertEqual(old.split_layer, 40)
        self.assertEqual(old.adapter_metadata()["format"], "drama3-lora-v1")
        self.assertNotIn("split_layer", old.adapter_metadata())
        self.assertEqual(self.run_joint.split_layer, 32)
        self.assertEqual(self.run_joint.adapter_metadata()["split_layer"], "32")
        self.assertIn("backbone_attn", self.run_joint.tuning().groups)
        for options in (
            {"backbone_suffix_layers": 9},
            {"target": "joint"},
            {"backbone_suffix_layers": 8, "groups": ["tower_attn"]},
            {"backbone_suffix_layers": 8, "groups": ["backbone_attn"]},
        ):
            with self.assertRaises(ConfigError):
                self.make_run(**options).tuning()
        with self.assertRaises(Failure):
            batch(self.records, self.cfg, 12, "cpu", split_layer=40)
        with self.assertRaises(Failure):
            batch([example(self.cfg, 2, 3)], self.cfg, 12, "cpu", split_layer=32)

    def test_prefix_cache_namespace(self):
        old = state_path(self.make_run(), "same")
        joint = state_path(self.run_joint, "same")
        self.assertNotEqual(old, joint)
        self.assertEqual(joint.parent, self.root / "prefix32")
        self.assertEqual(joint, state_path(self.run_joint, "same"))

    def test_export_rejects_incomplete_backbone(self):
        pytest.importorskip("safetensors")
        from safetensors.torch import save_file

        run = self.run_joint
        stem = "model.language_model.layers.32.linear_attn."
        name = stem + "in_proj_qkv.weight"
        matrices = {name: {"kind": "plain8", "shape": [8, 16]}}
        run.manifest["tensors"] = matrices
        path = self.root / "joint.safetensors"
        state = {
            "backbone.layers.32.qkv.a": torch.ones(2, 16),
            "backbone.layers.32.qkv.b": torch.ones(8, 2),
            "tower.blocks.0.q.a": torch.ones(2, 16),
            "tower.blocks.0.q.b": torch.ones(16, 2),
        }
        save_file(state, str(path), metadata=run.adapter_metadata())
        factors = backbone_overlay(run, path)
        self.assertEqual(factors[name + ".lora_A"].dtype, torch.bfloat16)
        self.assertTrue((factors[name + ".lora_B"] == 2).all())
        matrices[stem + "in_proj_z.weight"] = {"kind": "plain8", "shape": [8, 16]}
        with self.assertRaises(Failure):
            backbone_overlay(run, path)

    def test_semantic_alignment_including_eos(self):
        hidden, f, mask = batch(self.records, self.cfg, 12, "cpu", split_layer=32)
        z = torch.randn(*hidden.shape[:2], 17, requires_grad=True)
        loss = semantic_sum(z, f, mask)
        y = torch.cat([f[0, 3:7, 1] + 1, torch.tensor([0, f[1, 2, 1].item() + 1, 0])])
        truth = F.cross_entropy(torch.cat([z[0, 2:7], z[1, 1:3]]), y, reduction="sum")
        torch.testing.assert_close(loss, truth)
        loss.backward()
        self.assertEqual(
            z.grad.abs().sum(-1).ne(0).int().tolist(),
            [[0, 0, 1, 1, 1, 1, 1], [0, 1, 1, 0, 0, 0, 0]],
        )

    def test_update_and_safe_reload(self):
        pytest.importorskip("safetensors")
        from safetensors.torch import save_file

        register_drama3_backend()
        run = self.run_joint
        tuning = run.tuning()
        weights = tiny_weights(self.cfg)
        tower = AudioTower(self.cfg, weights, tuning)
        model = JointModel(TinySuffix(self.cfg, tuning), tower)
        settings = Settings.read({"micro_batch_size": 1, "gradient_accumulation": 2}, 1)
        sem, residual = [], []
        for record in self.records:
            args = batch([record], self.cfg, 12, "cpu", split_layer=32)
            q0, other = model(*args)
            sem.append(q0.item())
            residual.append(other.sum().item())
            # Gradients through q1..q9 must also reach the suffix.
            grad = torch.autograd.grad(other.sum(), model.backbone.proj.b)[0]
            self.assertGreater(grad.abs().max().item(), 0)
        stats = update(
            model,
            settings.build_optimizer(model.parameters()),
            self.records,
            settings,
            12,
            "cpu",
        )
        self.assertEqual((stats["frames"], stats["semantic_tokens"]), (5, 7))
        self.assertAlmostEqual(stats["semantic_loss"], sum(sem) / 7, places=5)
        self.assertAlmostEqual(stats["codebook_loss"], sum(residual) / 45, places=5)
        self.assertEqual(stats["loss"], stats["semantic_loss"] + stats["codebook_loss"])
        # A's first loss gradient is zero when B starts at zero.
        q0, residual = model(*batch(self.records, self.cfg, 12, "cpu", split_layer=32))
        grad_a, grad_b = torch.autograd.grad(
            q0 + residual.sum(), (model.backbone.proj.a, model.backbone.proj.b)
        )
        for grad in (grad_a, grad_b):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().max().item(), 0)
        for module in (model.backbone, model.tower):
            self.assertTrue(
                any(
                    bool(p.count_nonzero())
                    for n, p in module.named_parameters()
                    if n.endswith(".b")
                )
            )
        path = self.root / "joint.safetensors"
        run.save_adapter(model, path)
        state = run.adapter_state(path)
        self.assertEqual(set(state), set(model.state_dict()))
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        run.load_adapter(model, path)
        for name, p in model.named_parameters():
            self.assertTrue(torch.equal(state[name], p))
        copy = AudioTower(self.cfg, weights, tuning)
        run.load_adapter(copy, path)
        for name, p in copy.named_parameters():
            self.assertTrue(torch.equal(state["tower." + name], p))
        with self.assertRaises(Failure):
            self.make_run().load_adapter(copy, path)
        del state["backbone.proj.a"]
        broken = self.root / "broken.safetensors"
        save_file(state, str(broken), metadata=run.adapter_metadata())
        with self.assertRaises(Failure):
            run.adapter_state(broken)
