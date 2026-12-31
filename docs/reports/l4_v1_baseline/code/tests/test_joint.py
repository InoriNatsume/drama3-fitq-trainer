"""Synthetic joint-loss and adapter checks for the Colab test suite."""

import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from test_training import example, tiny_weights
from torch import nn
from torch.nn import functional as F

from drama_trainer.cache import batch, state_path
from drama_trainer.config import Config, ConfigError, Dataset
from drama_trainer.joint import JointModel, semantic_sum
from drama_trainer.runtime import Failure, Run
from drama_trainer.sampling import backbone_overlay
from drama_trainer.tower import AudioTower, Projection, Shape
from drama_trainer.training import Settings, update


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
