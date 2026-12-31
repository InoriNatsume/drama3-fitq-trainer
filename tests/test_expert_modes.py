"""Run on Colab, including a second pass after building the pinned bridge."""

import unittest
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from test_backbone import toy_suffix

from drama_trainer.backends.drama3.kernels import packed_cuda
from drama_trainer.backends.drama3.kernels.fitq_weights import (
    _CODES,
    RoutedExperts,
    _compile_decoder,
    _decode_tiles,
    _decoder_headers,
    _PackedProjection,
)
from drama_trainer.backends.drama3.kernels.packed_cuda import (
    FrozenProduct,
    assignment_layout,
    compact_layout,
    compile_product,
    product_spec,
)
from drama_trainer.backends.drama3.model.backbone import _route
from drama_trainer.backends.drama3.model.joint import valid_prefix_indices
from drama_trainer.config import ConfigError
from drama_trainer.core.benchmark import _difference, routing_stats
from drama_trainer.core.loop import Settings


class CompactTests(unittest.TestCase):
    def test_valid_expert_inputs_and_probabilities(self):
        layer = toy_suffix()[0].layers["0"]
        h = torch.randn(2, 4, 8)
        keep = torch.tensor([0, 1, 4, 5, 6, 7])
        x = h.flatten(0, 1)
        scores = torch.nn.functional.linear(x[keep], layer.router)
        ids, weights = _route(scores, layer.cfg.num_experts_per_tok)
        with patch.object(
            layer.experts, "forward", wraps=layer.experts.forward
        ) as experts:
            layer._moe(h, valid=keep)
        torch.testing.assert_close(
            experts.call_args.args, (x[keep], ids, weights), rtol=1e-5, atol=1e-6
        )

    def test_stable_order_offsets_and_tile_coverage(self):
        for ids in (
            torch.empty(0, 2, dtype=torch.long),
            torch.tensor([[5, 1], [3, 2], [5, 2], [1, 5]]),
            torch.tensor([[2, 5]] * 64 + [[5, 1]]),
        ):
            order, ends = compact_layout(ids, 7)
            self.assertEqual(order.dtype, torch.int32)
            self.assertEqual(ends.dtype, torch.int32)
            self.assertEqual(
                order.tolist(),
                sorted(range(ids.numel()), key=ids.flatten().tolist().__getitem__),
            )
            for rows in (16, 32, 64):
                idx, offsets, tiles = assignment_layout(ids, 7, rows)
                torch.testing.assert_close((idx, offsets), (order, ends))
                stop = blocks = 0
                for e in range(7):
                    count = int((ids == e).sum())
                    stop += count
                    blocks += (count + rows - 1) // rows
                    self.assertEqual((int(ends[e]), int(tiles[e])), (stop, blocks))
        for bad in (0, 8, 17, 128):
            with self.assertRaises(ValueError):
                assignment_layout(ids, 7, bad)

    def test_cached_tile_size(self):
        api = Mock()
        api.tile_bytes.return_value = 160
        spec = product_spec(api, 12, 256, 128, 32)
        self.assertEqual(spec.tile_bytes, 160)
        self.assertIs(product_spec(api, 12, 256, 128, 32), spec)
        api.tile_bytes.assert_called_once_with(12)

    def test_product_cache_keys(self):
        # Model cache hits without touching the filesystem or invoking nvcc.
        headers = Path("headers")
        with (
            patch.object(Path, "mkdir"),
            patch.object(Path, "is_file", return_value=True),
            patch.object(
                Path,
                "read_bytes",
                side_effect=[
                    b"src",
                    b"h",
                    b"src",
                    b"h",
                    b"src2",
                    b"h",
                    b"src",
                    b"h2",
                    b"src",
                    b"h",
                ],
            ),
            patch.object(packed_cuda, "_load_library", side_effect=lambda path: path),
            patch.object(packed_cuda.subprocess, "run") as compiler,
        ):
            key, again, source, decoder, sm = [
                packed_cuda._library(arch, headers) for arch in [(8, 9)] * 4 + [(8, 0)]
            ]
            compiler.assert_not_called()
            self.assertEqual(key, again)
            self.assertEqual(len({key, source, decoder, sm}), 4)

    def test_roundoff_and_route_change_are_separate(self):
        a = torch.ones(2, dtype=torch.bfloat16)
        b = torch.nextafter(a, a * 2)
        errors = _difference(
            {"y": a, "id": torch.tensor([0, 1])},
            {"y": b, "id": torch.tensor([0, 2])},
        )
        self.assertEqual(errors["id"]["mismatches"], 1)
        self.assertEqual(errors["y"]["outside_one_ulp"], 0)
        self.assertEqual(_difference({"y": a}, {"y": a}), {})

    def test_prompt_eos_predictor_and_right_padding(self):
        audio = torch.tensor([[False, True, False, False], [False, True, True, False]])
        self.assertEqual(valid_prefix_indices(audio).tolist(), [0, 1, 2, 4, 5, 6, 7])
        self.assertEqual(Settings.read({}, 1).expert_mode, "dense")
        with self.assertRaises(ConfigError):
            Settings.read({"expert_mode": "packed0"}, 1)

    def test_grouped_slots_with_empty_and_skewed_experts(self):
        ids = torch.zeros(33, 1, dtype=torch.long)
        for rows, expected in ((16, 48), (32, 64), (64, 64)):
            order, ends, tiles = assignment_layout(ids, 3, rows)
            self.assertEqual(order.tolist(), list(range(33)))
            self.assertEqual(ends.tolist(), [33] * 3)
            self.assertEqual(tiles.tolist(), [expected // rows] * 3)
            stats = routing_stats(ids, [1, 32], 3, True, rows)
            self.assertEqual(stats["slots_per_projection"], expected)
            self.assertEqual(stats["padding_assignments"], 0)
            self.assertEqual(stats["padding_rows"], 31)

    def test_full_routing_and_two_updates(self):
        torch.manual_seed(11)
        x = torch.randn(2, 7, 8)
        x[0, 3:] = 0
        keep = torch.tensor([0, 1, 2, *range(7, 14)])

        def collect(compact, checkpointing):
            torch.manual_seed(123)
            model = toy_suffix()[0].train()
            model.checkpointing = checkpointing
            for m in model.modules():
                if isinstance(m, torch.nn.Dropout):
                    m.p = 0.15
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            steps = []
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                prefix = x.clone().requires_grad_()
                hidden, logits = model(prefix, valid=keep if compact else None)
                h, y = [t.flatten(0, 1).index_select(0, keep) for t in (hidden, logits)]
                (h.square().mean() + y.square().mean()).backward()
                grads = {k: p.grad.clone() for k, p in model.named_parameters()}
                for suffix in [".a", ".b"] if step else [".b"]:
                    self.assertTrue(
                        any(
                            g.abs().max() > 0
                            for k, g in grads.items()
                            if k.endswith(suffix)
                        )
                    )
                optimizer.step()
                steps.append(
                    (
                        h.detach(),
                        y.detach(),
                        prefix.grad,
                        grads,
                        [p.detach().clone() for p in model.parameters()],
                    )
                )
            return steps

        reference = collect(False, False)
        for compact, checkpointing in ((False, True), (True, False), (True, True)):
            torch.testing.assert_close(
                collect(compact, checkpointing), reference, rtol=2e-4, atol=2e-5
            )


class GroupedTests(unittest.TestCase):
    def check_grouped(self, device):
        torch.manual_seed(216)

        def projection(n, k):
            return _PackedProjection(
                torch.randn(6, n, k).bfloat16(),
                torch.rand(6, n) / 12,
                torch.randint(2, (6, k)) * 2 - 1,
                torch.randint(2, (6, n)) * 2 - 1,
            )

        model = RoutedExperts(projection(256, 128), projection(128, 128)).to(device)
        ids = torch.tensor([[4, 0], [2, 4], [4, 2]] * 11, device=device)
        x = torch.randn(len(ids), 128, device=device).bfloat16().requires_grad_()
        weights = torch.rand(ids.shape, device=device, requires_grad=True)
        dy = torch.randn_like(x.float())

        def compare(y):
            return y, *torch.autograd.grad(y, (x, weights), dy)

        ref = compare(model(x, ids, weights))
        model.compact = True
        if device == "cuda":
            with patch(
                "drama_trainer.backends.drama3.kernels.fitq_weights._route_slots",
                side_effect=AssertionError("unexpected padding"),
            ):
                actual = compare(model(x, ids, weights))
        else:
            # CPU uses bmm. Exercise the same sorted projection interface with
            # a differentiable reference for grouped_mm, including empty groups.
            torch.testing.assert_close(compare(model(x, ids, weights)), ref)
            order, offs = compact_layout(ids, 6)
            expert = ids.flatten()[order].int()

            def grouped(a, b, *, offs):
                ends = [0, *offs.tolist()]
                return torch.cat(
                    [
                        a[start:end] @ b[i]
                        for i, (start, end) in enumerate(pairwise(ends))
                    ]
                )

            with patch(
                "drama_trainer.backends.drama3.kernels.fitq_weights._grouped_mm",
                return_value=grouped,
            ):
                args = (expert, offs, None, model.h)
                mid = model.gate_up(x, *args, gather=order, top_k=2)
                out = model.down(mid, *args, swiglu=True, scatter=order)
                actual = compare(
                    (out.view(*ids.shape, -1).float() * weights[..., None]).sum(1)
                )
        torch.testing.assert_close(actual, ref, rtol=0.02, atol=0.006)

    def test_cpu_jagged_projection_reference(self):
        self.check_grouped("cpu")

    @pytest.mark.cuda
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA")
    def test_compact_grouped_mm_and_gradients(self):
        self.check_grouped("cuda")


BRIDGE = Path("build/drama_bridge")


@pytest.mark.cuda
@unittest.skipUnless(
    torch.cuda.is_available() and BRIDGE.is_file(), "CUDA + native build"
)
class PackedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decode = staticmethod(_compile_decoder(BRIDGE))
        cls.api = compile_product(
            _decoder_headers(BRIDGE), torch.cuda.get_device_capability()
        )

    def test_grouped_directory_reuses_stable_ranges(self):
        for rows in (16, 32, 64):
            ids = torch.tensor([255, 3] * rows + [6, 255], device="cuda")[:, None]
            order, plan = packed_cuda.grouped_layout(ids, 256, rows, self.api)
            self.assertEqual(order.dtype, torch.int32)
            self.assertEqual(plan.dtype, torch.int32)
            self.assertEqual(
                order.tolist(), sorted(range(len(ids)), key=ids.tolist().__getitem__)
            )
            self.assertEqual(
                plan[:5].tolist(),
                [
                    [-1, 0, 4],
                    [3, 0, rows],
                    [6, rows, 1],
                    [255, rows + 1, rows],
                    [255, 2 * rows + 1, 1],
                ],
            )

    def test_sorted_unaligned_partial_tiles_and_reused_blocks(self):
        torch.manual_seed(203)
        # Three 32-wide K stages, two N tiles, both with a 16-wide tail.
        n, k, rows = 112, 80, 32
        code = _CODES.index("fq5")
        spec = product_spec(self.api, code, n, k, rows)
        size = spec.tile_bytes * (n // 16) * (k // 16)
        raw = torch.randint(256, (9, size), dtype=torch.uint8)
        q, centre = _decode_tiles(self.decode, raw, "fq5", n, k)
        w = (q.float() - centre).bfloat16().cuda()
        ids = torch.tensor([8, 0, 2, 5, 7, 6] + [8] * 64, device="cuda")
        order, plan = packed_cuda.grouped_layout(ids[:, None], 9, rows, self.api)
        x = torch.randint(-2, 3, (1 + len(ids) * k,), device="cuda").bfloat16()
        x = x[1:].view(len(ids), k).requires_grad_()
        actual = FrozenProduct.apply(x, raw.cuda(), None, plan, spec)
        ref = torch.bmm(w[ids[order]], x.unsqueeze(-1)).squeeze(-1)
        dy = torch.randint(-2, 3, (n, len(ids)), device="cuda").bfloat16().T
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual, x, dy),
            torch.autograd.grad(ref, x, dy),
            rtol=0,
            atol=0,
        )

    def test_every_format_and_transpose(self):
        torch.manual_seed(77)
        n, k = 32, 48
        for code, name in enumerate(_CODES):
            size = self.api.tile_bytes(code) * (n // 16) * (k // 16)
            raw = torch.randint(256, (4, size), dtype=torch.uint8)
            q, centre = _decode_tiles(self.decode, raw, name, n, k)
            w = (q.float() - centre).bfloat16().cuda()
            data = raw.cuda()
            for rows in (16, 32, 64):
                ids = torch.tensor([2, 0] * (rows - 1) + [2, 2, 3], device="cuda")
                layout = packed_cuda.grouped_layout(
                    ids[:, None], len(w), rows, self.api
                )
                spec = (self.api, code, n, k, rows)
                # Include an unaligned contiguous view to exercise vector load guards.
                x = torch.randint(-3, 4, (1 + len(ids) * k,), device="cuda").bfloat16()
                x = x[1:].view(len(ids), k)
                x.requires_grad_()
                actual = FrozenProduct.apply(x, data, *layout, spec)
                expected = torch.bmm(w[ids], x.unsqueeze(-1)).squeeze(-1)
                dy = torch.randint(-2, 3, actual.shape, device="cuda").bfloat16()
                dx = torch.autograd.grad(actual, x, dy)[0]
                ref = torch.autograd.grad(expected, x, dy)[0]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(dx, ref, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                FrozenProduct.apply(x, data[:, :-1].contiguous(), *layout, spec)

    def test_expert_input_and_probability_gradients(self):
        torch.manual_seed(47)
        code = _CODES.index("fq5")

        def projections(n, k):
            size = self.api.tile_bytes(code) * (n // 16) * (k // 16)
            raw = torch.randint(256, (4, size), dtype=torch.uint8)
            q, centre = _decode_tiles(self.decode, raw, "fq5", n, k)
            weights = (q.float() - centre).bfloat16().cuda()
            si, so = [torch.randint(2, (4, d), device="cuda") * 2 - 1 for d in (k, n)]
            args = (torch.rand(4, n, device="cuda") * 0.001, si, so)
            return (
                _PackedProjection(weights, *args),
                _PackedProjection(raw.cuda(), *args, spec=(self.api, code, n, k, 32)),
            )

        gate, down = projections(256, 128), projections(128, 128)
        reference, candidate = [RoutedExperts(gate[i], down[i]) for i in (0, 1)]
        compact = RoutedExperts(gate[0], down[0])
        compact.compact = True
        x = torch.randn(33, 128, device="cuda").bfloat16()
        router = torch.randn(4, 128, device="cuda").bfloat16()
        x[0].zero_()
        x.requires_grad_()
        dy = torch.randn_like(x.float())
        for fixed in (True, False):

            def evaluate(module, fixed=fixed):
                ids, prob = _route(x @ router.T, 2)
                if fixed:
                    ids = torch.tensor([[0, 2]], device="cuda").expand(len(x), 2)
                    prob = torch.full(ids.shape, 0.5, device="cuda", requires_grad=True)
                else:
                    self.assertEqual(ids[0].tolist(), [0, 1])
                y = module(x, ids, prob)
                return y, *torch.autograd.grad(y, (x, prob), dy)

            ref = evaluate(reference)
            torch.testing.assert_close(evaluate(compact), ref, rtol=0.02, atol=0.002)
            for rows in (16, 32, 64):
                for p in (candidate.gate_up, candidate.down):
                    p.spec = product_spec(
                        self.api, code, p.scales.size(1), p.sign_in.size(1), rows
                    )
                candidate.tile_rows = rows
                torch.testing.assert_close(
                    evaluate(candidate), ref, rtol=0.02, atol=0.002
                )
