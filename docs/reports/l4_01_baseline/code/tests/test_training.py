"""Colab-only synthetic cases for the real Tower, optimizer and serialization paths."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from drama_trainer.cache import batch, check_frames
from drama_trainer.config import Config, Dataset
from drama_trainer.runtime import Failure, Run, digest
from drama_trainer.sampling import overlay
from drama_trainer.tower import ATTN, FFN, AudioTower, LoRA, Shape
from drama_trainer.training import (
    Settings,
    order_for,
    restore,
    save_checkpoint,
    train,
    update,
)


def tiny_weights(cfg: Shape) -> dict[str, torch.Tensor]:
    def weight(*shape):
        return (torch.randn(*shape) * 0.15).bfloat16()

    d = cfg.dim
    q = cfg.n_head * cfg.head_dim
    kv = cfg.n_local_heads * cfg.head_dim
    mid = cfg.intermediate_size
    result = {
        "audio_decoder.codebook_embeddings.weight": weight(
            cfg.num_codebooks * cfg.vocab_size, d
        )
    }
    for i in range(cfg.depth):
        prefix = cfg.prefix(i)
        embedding = (
            "semantic_embedding"
            if i < cfg.shared_enrichment_layers
            else "codebook_embedding"
        )
        layer = {
            embedding: weight(cfg.vocab_size, d),
            "eh_proj": weight(d, d * 2),
            ATTN + "wqkv": weight(2 * q + 2 * kv, d),
            ATTN + "wo": weight(d, q),
            ATTN + "q_norm": weight(cfg.head_dim),
            ATTN + "k_norm": weight(cfg.head_dim),
            FFN + "w1": weight(mid, d),
            FFN + "w2": weight(d, mid),
            FFN + "w3": weight(mid, d),
        }
        for key in (
            "enorm",
            "hnorm",
            "transformer_layer.attention_norm",
            "transformer_layer.ffn_norm",
            "final_layernorm",
        ):
            layer[key] = weight(d)
        result.update({prefix + k + ".weight": v for k, v in layer.items()})
    for j in range(cfg.num_codebooks - 1):
        result[f"audio_decoder_mtp.heads.{j}.weight"] = weight(cfg.vocab_size, d)
    return result


def example(cfg: Shape, prompt: int, count: int) -> dict:
    frames = torch.zeros((prompt + count + 1, 11), dtype=torch.long)
    frames[:prompt, 0] = 4
    frames[-1, 0] = cfg.eos_token_id
    frames[prompt:-1, 1:] = torch.randint(cfg.vocab_size, (count, 10))
    frames[prompt:-1, 0] = frames[prompt:-1, 1] + cfg.semantic_start_token_id
    return {
        "frames": frames,
        "hidden": torch.randn(len(frames) - 1, cfg.dim).bfloat16(),
        "prompt": prompt,
    }


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.cfg = Shape(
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
        self.weights = tiny_weights(self.cfg)
        self.rows = [example(self.cfg, 3, 4), example(self.cfg, 2, 2)]
        self.settings = Settings.read(
            {"epochs": 2, "learning_rate": 0.01, "gradient_accumulation": 2}, None
        )

    def tower(self, dropout: float = 0.0):
        return AudioTower(
            self.cfg, self.weights, LoRA(2, 4, dropout), checkpointing=True
        )

    def test_target_positions(self):
        h, frames, mask = batch(self.rows, self.cfg, 12, "cpu")
        self.assertEqual(
            mask.tolist(),
            [
                [False, False, True, True, True, True, False],
                [False, True, True, False, False, False, False],
            ],
        )
        self.assertEqual(h.shape[1] + 1, frames.shape[1])
        frames[0, 3, 0] += 1
        with self.assertRaises(Failure):
            check_frames(self.cfg, frames[0], 3, 12)

    @torch.no_grad()
    def test_no_future_or_target_leak_and_no_padding_loss(self):
        tower = self.tower().eval()
        h, f, m = batch(self.rows, self.cfg, 12, "cpu")
        expected = tower(h, f, m, scores=True)
        self.assertEqual(tuple(expected.shape), (6, 9, 16))
        changed = f.clone()
        # q5 in the first audio row cannot influence predictions q1..q5 for that row.
        changed[0, 3, 6] = (changed[0, 3, 6] + 1) % 16
        changed[0, 4:, 2:] = (changed[0, 4:, 2:] + 1) % 16
        actual = tower(h, changed, m, scores=True)
        torch.testing.assert_close(actual[0, :5], expected[0, :5], rtol=0, atol=0)
        torch.testing.assert_close(actual[4:], expected[4:], rtol=0, atol=0)
        h[1, 3:] = 100
        torch.testing.assert_close(
            tower(h, f, m, scores=True), expected, rtol=0, atol=0
        )
        summed = tower(h, f, m)
        truth = f[:, 1:, 2:][m]
        manual = (
            -expected.log_softmax(-1).gather(2, truth.unsqueeze(-1)).squeeze(-1).sum(0)
        )
        torch.testing.assert_close(summed, manual)

    def test_frozen_base_update_merge_and_reload(self):
        before = {k: v.clone() for k, v in self.weights.items()}
        tower = self.tower()
        self.assertEqual(len(list(tower.parameters())), 2 * 117)
        opt = self.settings.build_optimizer(tower.parameters())
        report = update(tower, opt, self.rows, self.settings, 12, "cpu")
        self.assertEqual(report["frames"], 6)
        self.assertGreater(report["gradient_norm"], 0)
        for key, weight in self.weights.items():
            self.assertTrue(torch.equal(weight, before[key]))
        self.assertTrue(all(name.endswith((".a", ".b")) for name in tower.state_dict()))
        with torch.no_grad():
            merged = dict(self.weights)
            for block in tower.blocks:
                merged.update(block.merged_weights())
            self.assertFalse(
                torch.equal(
                    merged[self.cfg.prefix(0) + ATTN + "wqkv.weight"],
                    before[self.cfg.prefix(0) + ATTN + "wqkv.weight"],
                )
            )
            args = batch(self.rows, self.cfg, 12, "cpu")
            new = self.tower()
            new.load_state_dict(tower.state_dict())
            self.assertTrue(torch.equal(tower.eval()(*args), new.eval()(*args)))

    def test_shard_adapter_and_overlay_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shard = root / "base.safetensors"
            config = Config(
                Dataset(root, root / "data.csv", "audio", "text"),
                root,
                root,
                root,
                {"lora": {"rank": 2, "alpha": 4, "dropout": 0.0}},
            )
            tensors, records = {}, {}
            for i, (name, value) in enumerate(self.weights.items()):
                key = f"data_{i}"
                tensors[key] = value.flatten()
                records[name] = {
                    "kind": "exact",
                    "shard": 0,
                    "parts": {"data": key},
                    "shape": list(value.shape),
                }
            save_file(tensors, str(shard))
            original = digest(shard)
            run = Run(
                config,
                root / "bridge",
                12,
                0,
                self.cfg,
                {"tensors": records},
                [shard],
                original,
                "test",
            )
            tower = run.tower("cpu")
            opt = self.settings.build_optimizer(tower.parameters())
            update(tower, opt, self.rows, self.settings, 12, "cpu")
            adapter = root / "adapter.safetensors"
            run.save_adapter(tower, adapter)
            merged = root / "merged.safetensors"
            overlay(run, adapter, merged)
            changed = load_file(str(merged))
            self.assertEqual(len(changed), 6 * self.cfg.depth)
            for block in tower.blocks:
                for name, value in block.merged_weights().items():
                    self.assertTrue(torch.equal(value, changed[name]))
            self.assertEqual(digest(shard), original)
            run.identity = "another-base"
            with self.assertRaises(Failure):
                run.load_adapter(tower, adapter)

    @unittest.skipUnless(torch.cuda.is_available(), "Colab CUDA")
    def test_training_stop_and_resume_with_partial_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = Config(
                Dataset(root, root / "data.csv", "audio", "text"),
                root,
                root,
                root / "run",
                {
                    "training": {
                        "epochs": 1,
                        "micro_batch_size": 2,
                        "learning_rate": 0.01,
                    },
                    "logging": {"tensorboard": False},
                    "lora": {"rank": 2, "alpha": 4, "dropout": 0.0},
                },
            )
            run = Run(config, root / "bridge", 12, 0, self.cfg, {}, [], "base", "test")
            files = []
            for i, record in enumerate([*self.rows, self.rows[0]]):
                path = root / f"{i}.pt"
                torch.save(record, path)
                files.append(path)
            with (
                patch(
                    "drama_trainer.training.cached_rows", return_value=(files, "rows")
                ),
                patch.object(
                    run, "tower", side_effect=lambda device: self.tower().to(device)
                ),
            ):
                partial = train(run, max_steps=1)
                self.assertFalse(partial["complete"])
                done = train(run, resume=Path(partial["checkpoint"]))
                self.assertEqual(done["step"], 2)
                self.assertTrue(done["complete"])
                loaded = self.tower()
                run.load_adapter(loaded, Path(done["adapter"]))
                self.assertTrue((root / "run" / "status.json").is_file())

    def test_epoch_order_and_warmup(self):
        s = Settings.read({"epochs": 2, "warmup_steps": 2}, None)
        self.assertEqual(s.rate(0, 10), s.lr / 2)
        self.assertEqual(s.rate(1, 10), s.lr)
        self.assertLess(s.rate(9, 10), s.lr)
        self.assertEqual(order_for(2, 12, 42), order_for(2, 12, 42))
        self.assertEqual(sorted(order_for(2, 12, 42)), list(range(12)))

    @unittest.skipUnless(torch.cuda.is_available(), "Colab CUDA")
    def test_resume_next_update_including_dropout(self):
        tower = self.tower(0.15).cuda()
        opt = self.settings.build_optimizer(tower.parameters())
        update(tower, opt, self.rows, self.settings, 12, "cuda")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "step.pt"
            save_checkpoint(path, tower, opt, "same", 1, 2)
            update(tower, opt, self.rows, self.settings, 12, "cuda")
            other = self.tower(0.15).cuda()
            opt2 = self.settings.build_optimizer(other.parameters())
            with self.assertRaises(Failure):
                restore(path, other, opt2, "different", 4, 2)
            self.assertEqual(restore(path, other, opt2, "same", 4, 2), 1)
            update(other, opt2, self.rows, self.settings, 12, "cuda")
            for a, b in zip(tower.parameters(), other.parameters(), strict=True):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
