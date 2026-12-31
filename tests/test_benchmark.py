"""Benchmark selection and profiling checks for Colab."""

import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from test_backbone import toy_suffix

from drama_trainer.backends.drama3 import Drama3Backend, to_legacy_config
from drama_trainer.backends.drama3.kernels.fitq_weights import _route_slots
from drama_trainer.backends.drama3.model.joint import JointModel
from drama_trainer.cli import _parser
from drama_trainer.config import AppConfig, ConfigError
from drama_trainer.core.benchmark import (
    Profiler,
    benchmark_run,
    routing_stats,
    select_batch,
)
from drama_trainer.core.contracts import CachedDataset
from drama_trainer.core.loop import (
    Settings,
    batch_layout,
    epoch_order,
    order_for,
)


class MockTower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = None
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])


class BenchmarkTests(unittest.TestCase):
    def test_modes(self):
        args = ["benchmark", "--config", "example.toml", "--mixed", "--profile"]
        options = _parser().parse_args(args)
        self.assertTrue(options.mixed and options.profile)
        with self.assertRaises(ConfigError):
            _parser().parse_args([*args, "--longest"])
        settings = Settings.read({"micro_batch_size": 4}, 1)
        lengths = [4, 8, 6]
        self.assertEqual(select_batch(lengths, settings, "mean"), [2, 0, 1, 2])
        self.assertEqual(select_batch(lengths, settings, "longest"), [1, 2, 0, 1])
        for sizes in (lengths, [5] * 8):
            with self.assertRaises(ConfigError):
                select_batch(sizes, settings, "mixed")

    def test_mixed_uses_real_splits_and_skips_partial_batch(self):
        settings = Settings.read({"micro_batch_size": 4, "max_padded_tokens": 40}, 1)
        order = order_for(0, 10, settings.seed)
        lengths = [0] * len(order)
        # First batch splits into two uniform pairs. Second has 12 padded rows.
        for i, n in zip(order, [20, 20, 5, 5, 10, 6, 6, 6, 3, 19], strict=True):
            lengths[i] = n
        self.assertEqual(select_batch(lengths, settings, "mixed"), order[4:8])

    def test_bucket_order_and_padding_with_accumulation(self):
        # Replicate the mixed profile's length classes with nearby utterances.
        lengths = [
            n + j % 2 for n in (80, 44, 208, 96, 50, 76, 315, 130) for j in range(32)
        ]
        settings = Settings.read(
            {
                "micro_batch_size": 4,
                "gradient_accumulation": 2,
                "length_bucketing": True,
            },
            2,
        )
        count = len(lengths)
        order = epoch_order(settings, 0, count, lengths)
        self.assertEqual(order, epoch_order(settings, 0, count, lengths))
        self.assertEqual(sorted(order), list(range(count)))
        other = epoch_order(settings, 1, count, lengths)
        self.assertNotEqual(order, other)
        self.assertNotEqual([i for i in order if i < 32], [i for i in other if i < 32])
        plain = replace(settings, length_bucketing=False)
        self.assertEqual(epoch_order(plain, 0, count, lengths), order_for(0, count, 42))

        def padding(indices):
            sizes = [lengths[i] for i in indices]
            width, rows = batch_layout(settings, sizes)
            self.assertEqual(width, 4)
            return rows

        batches = [order[i : i + 8] for i in range(0, count, 8)]
        chosen = select_batch(lengths, settings, "mixed")
        self.assertEqual(chosen, max(batches, key=padding))
        worst = padding(chosen)
        valid = sum(lengths[i] - 1 for i in chosen)
        self.assertLess(worst / (valid + worst), 0.05)
        mixed = select_batch(lengths, plain, "mixed")
        self.assertLess(worst, batch_layout(plain, [lengths[i] for i in mixed])[1])

    def test_bucketed_sparse_tail_and_zero_padding(self):
        settings = Settings.read({"micro_batch_size": 8, "length_bucketing": True}, 1)
        self.assertEqual(batch_layout(settings, [44] * 4 + [315] * 4), (4, 0))
        self.assertEqual(batch_layout(settings, [44] * 8), (8, 0))
        lengths = [44] * 8 + [315] * 3
        chosen = select_batch(lengths, settings, "mixed")
        self.assertEqual(sorted(chosen), list(range(8)))

    def test_joint_compilation_excludes_custom_kernels(self):
        model = JointModel(toy_suffix()[0], MockTower())
        keys = list(model.state_dict())
        config = AppConfig(
            kernel={"compile_model": True}, training={"gradient_checkpointing": False}
        )
        with patch("torch.compile", side_effect=lambda fn, **options: fn) as compile_fn:
            self.assertIs(Drama3Backend().prepare_model(model, config), model)
        compiled = [call.args[0].__name__ for call in compile_fn.call_args_list]
        self.assertCountEqual(compiled, ["forward", "_full_attention"])
        self.assertFalse(model.tower.checkpointing)
        self.assertFalse(model.backbone.checkpointing)
        self.assertEqual(list(model.state_dict()), keys)

    def test_benchmark_uses_training_flags_and_reports_memory(self):
        config = AppConfig(
            training={
                "micro_batch_size": 2,
                "length_bucketing": True,
                "gradient_checkpointing": False,
            },
            kernel={"compile_model": True},
        )
        backend = Drama3Backend()
        run = Mock(split_layer=40, limit=320, config=to_legacy_config(config))
        run.model.return_value = MockTower()
        paths = [Path(f"{n}.pt") for n in [45, 46, 315, 315]]
        with (
            patch.object(
                backend, "cached_dataset", return_value=CachedDataset("id", paths)
            ),
            patch(
                "drama_trainer.backends.drama3.say_a.runtime.Run.open", return_value=run
            ),
            patch(
                "drama_trainer.core.benchmark.read",
                side_effect=lambda path: {"frames": range(int(path.stem))},
            ),
            patch(
                "drama_trainer.core.benchmark.update",
                return_value={
                    "micro_batch": 2,
                    "padding_rows": 1,
                    "lr": 1e-4,
                    "loss": 1.0,
                },
            ) as update,
            patch("torch.compile", side_effect=lambda fn, **options: fn) as compile_fn,
            patch("torch.cuda") as cuda,
        ):
            cuda.mem_get_info.return_value = (10, 30)
            cuda.memory_allocated.return_value = 12
            cuda.max_memory_allocated.return_value = 17
            report = benchmark_run(backend, config, steps=1, mixed=True)
        compile_fn.assert_called_once()
        self.assertFalse(run.model.return_value.checkpointing)
        self.assertFalse(update.call_args.kwargs["verify"])
        self.assertFalse(report["gradient_checkpointing"])
        self.assertTrue(report["length_bucketing"] and report["compile_model"])
        self.assertEqual(sorted(report["lengths"]), [45, 46])
        step = report["measurements"][0]
        self.assertEqual(
            (step["allocated"], step["peak_allocated"], step["padding_rows"]),
            (12, 17, 1),
        )

    def test_padding_and_expert_width(self):
        ids = torch.tensor([[0, 2], [0, 1], [0, 1], [1, 2], [2, 3], [1, 3]])
        report = routing_stats(ids, [1, 3], 5)
        self.assertEqual(report["valid_rows"], 4)
        self.assertEqual(report["padding_rows"], 2)
        self.assertEqual(report["padding_assignments"], 4)
        self.assertEqual(report["padding_by_expert"], [2, 2, 0, 0, 0])
        self.assertEqual(report["max_valid_tokens_per_expert"], 3)
        _, width = _route_slots(ids, 5)
        self.assertEqual(report["slots_per_projection"], 5 * width)

    @pytest.mark.cuda
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_profile_preserves_gradients_and_counts_forward_only(self):
        torch.manual_seed(42)
        model = toy_suffix()[0].cuda().train()
        prefix = torch.randn(2, 5, 8, device="cuda")
        prefix[1, 3:] = 0

        def gradients(profile):
            model.zero_grad(set_to_none=True)
            _, logits = model(prefix, profile=profile)
            logits.sum().backward()
            return [p.grad.detach().clone() for p in model.parameters()]

        expected = gradients(None)
        profile = Profiler()
        profile.start_chunk([6, 4])
        actual = gradients(profile)
        torch.cuda.synchronize()
        report = profile.report()
        self.assertIn("recompute.backbone", report["inclusive_ms"])
        self.assertIn("recompute.routed_experts", report["inclusive_ms"])
        self.assertEqual([r["layer"] for r in report["routing"]], [0, 1])
        for r in report["routing"]:
            self.assertEqual((r["valid_rows"], r["padding_rows"]), (8, 2))
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b)
