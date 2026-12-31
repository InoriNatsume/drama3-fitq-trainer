"""CPU and Colab cases for the real Tower, optimizer and serialization paths."""

import struct
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from drama_trainer.backends.drama3 import (
    Drama3Backend,
    register_drama3_backend,
    to_legacy_config,
)
from drama_trainer.backends.drama3.data.cache import batch, check_frames, extract
from drama_trainer.backends.drama3.model.tower import ATTN, FFN, AudioTower, LoRA, Shape
from drama_trainer.backends.drama3.say_a.runtime import Run, digest, signature
from drama_trainer.backends.drama3.say_a.sampling import overlay
from drama_trainer.cli import _latest_adapter, _status
from drama_trainer.config import (
    AppConfig,
    Config,
    ConfigError,
    Dataset,
    Failure,
    migrate_v1_dict,
)
from drama_trainer.core.loop import (
    Settings,
    _identity,
    _prefetch,
    epoch_order,
    microbatch_size,
    order_for,
    restore,
    save_checkpoint,
    train_run,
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
        register_drama3_backend()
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

    def test_partial_save_uses_last_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "run.json").write_text("{}")
            adapter = out / "adapter-000000001.safetensors"
            adapter.touch()
            self.assertIsNone(_latest_adapter(out))
            torch.save({"status": {"step": 1}}, out / "step-000000001.pt")
            self.assertEqual(_status(out), {"step": 1})
            (out / "status.json").write_text('{"step": 1}')
            (out / "adapter-000000002.safetensors").touch()
            self.assertEqual(_latest_adapter(out), adapter)
            torch.save({"status": {"step": 2}}, out / "step-000000002.pt")
            self.assertEqual(_status(out), {"step": 2})

    def test_long_batch_preserves_loss_normalization(self):
        settings = Settings.read({"micro_batch_size": 8, "max_padded_tokens": 1536}, 1)
        self.assertEqual(microbatch_size(settings, 8, 192), 8)
        self.assertEqual(microbatch_size(settings, 8, 193), 4)
        self.assertEqual(microbatch_size(settings, 7, 345), 4)
        settings = Settings.read({"micro_batch_size": 2, "max_padded_tokens": 8}, 1)
        tower = self.tower()
        with torch.no_grad():
            losses = [tower(*batch([r], self.cfg, 12, "cpu")) for r in self.rows]
        stats = update(
            tower,
            settings.build_optimizer(tower.parameters()),
            self.rows,
            settings,
            12,
            "cpu",
        )
        self.assertEqual((stats["micro_batch"], stats["padding_rows"]), (1, 0))
        self.assertAlmostEqual(stats["loss"], (sum(losses) / 6).mean().item(), places=5)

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

    def test_verified_batch_skips_only_frame_validation(self):
        expected = batch(self.rows, self.cfg, 12, "cpu")
        with patch("drama_trainer.backends.drama3.data.cache.check_frames") as check:
            actual = batch(self.rows, self.cfg, 12, "cpu", verify=False)
            check.assert_not_called()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.rows[0]["frames"][-1, 0] = 0
        with self.assertRaises(Failure):
            batch(self.rows, self.cfg, 12, "cpu")
        with self.assertRaises(Failure):
            batch(self.rows, self.cfg, 12, "cpu", verify=False, split_layer=32)
        self.rows[0]["hidden"] = self.rows[0]["hidden"].float()
        with self.assertRaises(Failure):
            batch(self.rows, self.cfg, 12, "cpu", verify=False)

    def test_bridge_frame_payload_matches_little_endian_int64(self):
        frames = torch.arange(-33, 33, dtype=torch.int32).reshape(11, 6).T
        stream = Mock()
        stream.tensor.return_value = torch.zeros(5, self.cfg.dim)
        for split in (32, 40):
            run = SimpleNamespace(shape=self.cfg, split_layer=split)
            extract(run, stream, 2, frames, False)
            stream.send.assert_called_with(
                struct.pack("<III", 2, 6, 0),
                struct.pack("<66q", *frames.flatten().tolist()),
            )

    def test_training_identity_with_optional_flags(self):
        legacy = {
            "epochs": 1,
            "batch": 1,
            "accumulation": 1,
            "seed": 42,
            "lr": 4e-5,
            "warmup": 0,
            "minimum": 0.0,
            "decay": 0.01,
            "clip": 1.0,
            "optimizer": "adamw",
            "scheduler": "cosine",
            "checkpointing": True,
            "muon_adjust": None,
        }

        def identity(**flags):
            return _identity(Settings.read(flags, 1), {"base": "test"}, "data")

        expected = signature([legacy, {"base": "test"}, "data"])
        self.assertEqual(identity(), expected)
        self.assertEqual(
            identity(length_bucketing=False, compile_model=False), expected
        )
        for name in ("length_bucketing", "compile_model"):
            self.assertNotEqual(identity(**{name: True}), expected)
            with self.assertRaises(ConfigError):
                Settings.read({name: 1}, 1)

    def test_prefetch_resumes_across_epochs_in_order_and_stops(self):
        paths = list(range(11))
        lengths = [100 + i for i in paths]
        settings = replace(self.settings, batch=2, length_bucketing=True)
        first, second = [epoch_order(settings, e, 11, lengths) for e in (0, 1)]
        expected = [first[4:8], first[8:], second[:4], second[4:8]]
        started = Event()

        def load(i):
            if i == first[8]:
                started.set()
            return i

        with (
            patch("drama_trainer.core.loop.read", side_effect=load) as read,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            batches = _prefetch(pool, paths, settings, lengths, 1, 5, 3)
            self.assertEqual(next(batches), expected[0])
            self.assertTrue(started.wait(5))
            self.assertEqual(list(batches), expected[1:])
            self.assertEqual(read.call_count, 15)

    def test_prefetch_propagates_read_failure_at_its_step(self):
        with (
            patch("drama_trainer.core.loop.read", side_effect=[1, OSError("cache")]),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            batches = _prefetch(
                pool, [0, 1], replace(self.settings, accumulation=1), None, 0, 2, 2
            )
            self.assertEqual(next(batches), [1])
            with self.assertRaisesRegex(OSError, "cache"):
                next(batches)

    def test_compile_preserves_adapter_names_and_gradients(self):
        tower = self.tower()
        names = list(tower.state_dict())
        compile_fn = torch.compile
        with patch(
            "torch.compile",
            side_effect=lambda fn, **kw: compile_fn(fn, backend="eager", **kw),
        ):
            Drama3Backend().prepare_model(
                tower, AppConfig(kernel={"compile_model": True})
            )
        self.assertEqual(list(tower.state_dict()), names)
        opt = self.settings.build_optimizer(tower.parameters())
        self.assertFalse(opt.defaults.get("fused"))
        stats = update(tower, opt, self.rows, self.settings, 12, "cpu")
        self.assertGreater(stats["gradient_norm"], 0)
        self.tower().load_state_dict(tower.state_dict(), strict=True)

    def test_nonfinite_loss_stops_before_step_even_with_finite_gradients(self):
        tower = self.tower()
        opt = self.settings.build_optimizer(tower.parameters())
        forward = tower.forward
        with (
            patch.object(
                tower,
                "forward",
                side_effect=lambda *args: forward(*args) + float("inf"),
            ) as call,
            patch.object(opt, "step") as step,
            self.assertRaisesRegex(Failure, "손실값"),
        ):
            update(tower, opt, self.rows, self.settings, 12, "cpu")
        self.assertEqual(call.call_count, 2)
        step.assert_not_called()

    def test_nonfinite_parameters_after_optimizer_step(self):
        tower = self.tower()
        opt = self.settings.build_optimizer(tower.parameters())

        def corrupt():
            next(tower.parameters()).detach().fill_(float("nan"))

        with (
            patch.object(opt, "step", side_effect=corrupt),
            self.assertRaisesRegex(Failure, "파라미터"),
        ):
            update(tower, opt, self.rows, self.settings, 12, "cpu")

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
        pytest.importorskip("safetensors")
        from safetensors.torch import load_file, save_file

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
            with (
                patch.object(run, "tower", return_value=tower),
                patch.object(tower.blocks[0], "merged_weights", return_value={}),
                self.assertRaisesRegex(Failure, "Audio Tower"),
            ):
                overlay(run, adapter, merged)
            run.identity = "another-base"
            with self.assertRaises(Failure):
                run.load_adapter(tower, adapter)

    @pytest.mark.cuda
    @unittest.skipUnless(torch.cuda.is_available(), "Colab CUDA")
    def test_training_stop_and_resume_with_partial_batch(self):
        self._check_stop_and_resume("cuda")

    def test_training_stop_and_resume_cpu(self):
        pytest.importorskip("safetensors")
        self._check_stop_and_resume("cpu")

    def _check_stop_and_resume(self, device):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            legacy = {
                "schema_version": 1,
                "training": {
                    "output_dir": (root / "run").as_posix(),
                    "epochs": 1,
                    "micro_batch_size": 2,
                    "learning_rate": 0.01,
                    "length_bucketing": True,
                },
                "dataset": {"max_seq_len": 12},
                "logging": {"tensorboard": False},
                "gradient_capture": {
                    "enabled": True,
                    "windows": [[1, 2]],
                    "dir": str(root),
                },
                "lora": {"rank": 2, "alpha": 4, "dropout": 0.0},
            }
            config = AppConfig.model_validate(migrate_v1_dict(legacy))
            backend = Drama3Backend()
            run = Run(
                to_legacy_config(config),
                root / "bridge",
                12,
                0,
                self.cfg,
                {},
                [],
                "base",
                "test",
            )
            files = []
            for i, record in enumerate([*self.rows, self.rows[0]]):
                path = root / f"{i}.pt"
                torch.save(record, path)
                files.append(path)
            with (
                patch.object(Run, "open", return_value=run),
                patch(
                    "drama_trainer.backends.drama3.data.cache.cached_rows",
                    return_value=(files, "rows"),
                ),
                patch.object(
                    run, "tower", side_effect=lambda device: self.tower().to(device)
                ),
            ):
                partial = train_run(backend, config, max_steps=1, device=device)
                self.assertFalse(partial["complete"])
                done = train_run(
                    backend,
                    config,
                    resume_checkpoint=Path(partial["checkpoint"]),
                    device=device,
                )
                self.assertEqual(done["step"], 2)
                self.assertTrue(done["complete"])
                captures = [
                    torch.load(
                        root / f"grad-{i:09d}.pt", weights_only=True, map_location="cpu"
                    )
                    for i in (1, 2)
                ]
                self.assertTrue(captures[0]["capture_id"])
                self.assertEqual(captures[0]["capture_id"], captures[1]["capture_id"])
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

    @pytest.mark.cuda
    @unittest.skipUnless(torch.cuda.is_available(), "Colab CUDA")
    def test_legacy_adamw_resume_moves_step_counters_to_cuda(self):
        model = torch.nn.Linear(2, 2).cuda()
        legacy = torch.optim.AdamW(model.parameters(), fused=False)
        model(torch.ones(1, 2, device="cuda")).sum().backward()
        legacy.step()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "step.pt"
            save_checkpoint(path, model, legacy, "same", 1, 2)
            opt = self.settings.build_optimizer(model.parameters())
            restore(path, model, opt, "same", 4, 2)
            self.assertTrue(opt.param_groups[0]["fused"])
            self.assertTrue(all(state["step"].is_cuda for state in opt.state.values()))
            opt.step()
            self.assertTrue(
                all(state["step"].item() == 2 for state in opt.state.values())
            )

    @pytest.mark.cuda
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
