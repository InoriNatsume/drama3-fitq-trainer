"""Small deterministic FITQ checks for the Colab runtime."""

import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from drama_trainer.fitq_weights import (
    Plain8Projection,
    RoutedExperts,
    _a8_ste,
    _compile_decoder,
    _decode_tiles,
    _hadamard,
    _PackedProjection,
    _plain8,
    _rotate,
    _route_slots,
    _signs,
)
from drama_trainer.tower import LoRA


class FitqWeightTests(unittest.TestCase):
    def test_signs_lsb_first(self):
        data = torch.tensor([0b10001011, 2], dtype=torch.uint8)
        expected = [-1, -1, 1, -1, 1, 1, 1, -1, 1, -1]
        self.assertEqual(_signs(data, 10).tolist(), expected)
        with self.assertRaises(ValueError):
            _signs(data[:1], 10)

    def test_hadamard_plain8_both_axes(self):
        torch.manual_seed(812)
        h = _hadamard("cpu")
        q = torch.randint(0, 256, (256, 128), dtype=torch.uint8)
        scales = torch.rand(256) / 32
        si = torch.randint(0, 2, (128,)) * 2 - 1
        so = torch.randint(0, 2, (256,)) * 2 - 1
        w = _plain8(q, scales, si, so, h)
        # Construct both normalized rotations explicitly, independent of _rotate.
        left = torch.block_diag(h, h).double() * so[:, None]
        right = h.double() * si
        ref = (left @ ((q.double() - 128) * scales[:, None]) @ right) / 128
        torch.testing.assert_close(w.float(), ref.float(), rtol=0.004, atol=2e-5)
        self.assertTrue(w.is_contiguous())

    def test_a8_straight_through(self):
        x = torch.zeros((2, 128))
        x[1, :3] = torch.tensor([-127.0, 9.7, 27.2])
        x.requires_grad_()
        y = _a8_ste(x)
        self.assertEqual(y[1, :3].tolist(), [-127, 10, 27])
        self.assertEqual(y[0].count_nonzero(), 0)
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_plain8_uses_original_coordinates_for_lora(self):
        torch.manual_seed(512)
        si = torch.randint(0, 2, (128,)) * 2 - 1
        so = torch.randint(0, 2, (256,)) * 2 - 1
        base = torch.randn(256, 128).bfloat16()
        module = Plain8Projection(base, LoRA(rank=2, alpha=4, dropout=0), si, so)
        with torch.no_grad():
            module.b.normal_(std=0.3)
        self.assertEqual(set(module.state_dict()), {"a", "b"})
        x = torch.eye(128)[:4].reshape(1, 4, 128).bfloat16().requires_grad_()
        matrix = _hadamard("cpu")
        left = torch.block_diag(matrix, matrix)
        # A signed impulse has constant magnitude after rotation, so its A8
        # value is exactly representable and independent of the quantizer.
        rotated = ((x.float() * si) @ matrix / (128**0.5)).bfloat16()
        y = F.linear(rotated, base)
        native = (y.float() @ left * (128**-0.5) * so).bfloat16()
        delta = F.linear(F.linear(x.float(), module.a), module.b)
        expected = (native.float() + delta * 2).bfloat16()
        actual = module(x)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        for t in (module.a, module.b, x):
            self.assertGreater(t.grad.abs().max(), 0)
        module.enabled = False
        torch.testing.assert_close(module(x), native)

    def test_expert_routing_and_gradients(self):
        torch.manual_seed(111)
        ids = torch.tensor([[2, 0], [1, 2], [2, 1], [1, 2]])
        slots, width = _route_slots(ids, 4)
        self.assertEqual(width, 4)
        self.assertEqual(len(slots.unique()), ids.numel())
        self.assertEqual((slots // width).tolist(), ids.flatten().tolist())

        def proj(n, k):
            return _PackedProjection(
                torch.randn(4, n, k),
                torch.rand(4, n) / 10,
                torch.randint(0, 2, (4, k)) * 2 - 1,
                torch.randint(0, 2, (4, n)) * 2 - 1,
            )

        model = RoutedExperts(proj(256, 128), proj(128, 128))
        self.assertEqual(len(model.state_dict()), 0)
        self.assertEqual(len(list(model.parameters())), 0)
        x = torch.randn(4, 128, requires_grad=True)
        weights = torch.rand(4, 2, requires_grad=True)
        y = model(x, ids, weights)

        def single(p, a, i):
            a = _a8_ste(_rotate(a * p.sign_in[i], model.h))
            return _rotate((p.codes[i] @ a) * p.scales[i], model.h) * p.sign_out[i]

        rows = []
        for row, experts in enumerate(ids.tolist()):
            terms = []
            for j, i in enumerate(experts):
                gate, up = single(model.gate_up, x[row], i).chunk(2)
                terms.append(single(model.down, F.silu(gate) * up, i) * weights[row, j])
            rows.append(sum(terms))
        expected = torch.stack(rows)
        torch.testing.assert_close(y, expected, rtol=1e-4, atol=1e-5)
        y_grad = torch.autograd.grad(y.square().sum(), (x, weights))
        expected_grad = torch.autograd.grad(expected.square().sum(), (x, weights))
        for actual, reference in zip(y_grad, expected_grad):
            self.assertTrue(torch.isfinite(actual).all())
            self.assertGreater(actual.abs().max(), 0)
            torch.testing.assert_close(actual, reference, rtol=2e-4, atol=2e-5)

    @unittest.skipUnless(Path("build/drama_bridge").is_file(), "Run after native build")
    def test_packed_decoder_layout_and_size_check(self):
        decode = _compile_decoder(Path("build/drama_bridge"))
        # Four 16x16 FQ5 tiles in K-major order. For zero coarse codes, the
        # lowest three bits of the first fine byte encode q[0,0] in units of 7.
        raw = torch.zeros(2, 4, 40 * 4, dtype=torch.uint8)
        raw[:, :, 64] = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.uint8)
        q, centre = _decode_tiles(decode, raw.flatten(1), "fq5", 32, 32)
        self.assertEqual(centre, 114.5)
        self.assertEqual(
            q[:, ::16, ::16].tolist(),
            [
                [[0, 14], [7, 21]],
                [[28, 42], [35, 49]],
            ],
        )
        with self.assertRaises(ValueError):
            _decode_tiles(decode, raw[:, :3].contiguous().flatten(1), "fq5", 32, 32)
