import unittest

import torch

from diffsynth.models.minimax_h3_dit import _modulate_gate, _modulate_scale_shift


class TestMiniMaxH3AdaLN(unittest.TestCase):
    def check_modulation(self, device, dtype, indices, rows):
        # Match the non-contiguous views returned by MiniMaxH3AdalnProj.
        tables = torch.arange(rows * 24, device=device, dtype=dtype).reshape(rows, 24) / 16
        shift, scale, gate = tables.requires_grad_().chunk(3, dim=-1)
        indices = torch.tensor(indices, device=device)
        x = torch.ones(len(indices), 8, device=device, dtype=dtype)
        x[:, 1::2] = -0.5
        other = x.flip(1)
        dy = torch.ones_like(x)
        dy[0, 0] = 16384  # Small partial sums can disappear even for short sequences.

        y = _modulate_scale_shift(x, shift, scale, indices)
        z = _modulate_gate(x, gate, other, indices)
        with torch.no_grad():
            expected_y = x * (1 + scale[indices]) + shift[indices]
            expected_z = x + gate[indices] * other
        torch.testing.assert_close(y, expected_y, atol=0, rtol=0)
        torch.testing.assert_close(z, expected_z, atol=0, rtol=0)

        def row_sums(grad):
            return torch.stack([grad[indices == i].sum(0, dtype=torch.float64) for i in range(rows)]).to(dtype)

        grads = torch.autograd.grad((y, z), (shift, scale, gate), (dy, dy))
        for actual, expected in zip(grads, (row_sums(dy), row_sums(dy * x), row_sums(dy * other))):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_cpu(self):
        self.check_modulation("cpu", torch.bfloat16, [2, 0, 2, 0] * 1024, 3)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                self.check_modulation("cuda", dtype, [0] * 2048, 1)
                self.check_modulation("cuda", dtype, [2, 0, 2, 0] * 4096, 3)
