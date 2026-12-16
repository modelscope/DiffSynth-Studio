import unittest

import torch

from diffsynth.models.minimax_h3_dit import _modulate_gate, _modulate_scale_shift


TOKEN_COUNTS = (1, 2, 3, 512, 2048, 3072, 3073, 4096, 16384, 52800)


def interleaved(count):
    return [[2, 0, 2, 0][i % 4] for i in range(count)]


class TestMiniMaxH3AdaLN(unittest.TestCase):
    def check_modulation(self, device, dtype, indices, rows):
        # Match the non-contiguous views returned by MiniMaxH3AdalnProj.
        tables = torch.arange(rows * 24, device=device, dtype=dtype).reshape(rows, 24) / 16
        shift, scale, gate = tables.requires_grad_().chunk(3, dim=-1)
        indices = torch.tensor(indices, device=device)
        x = torch.ones(len(indices), 8, device=device, dtype=dtype)
        x[:, 1::2] = -0.5
        other = x.flip(1)
        # 0.5 keeps every row sum within fp16 range at 52800 tokens and exact in fp32, so the
        # FP64 reference rounded once is reachable bit for bit. The spike drops small partial sums.
        dy = torch.full_like(x, 0.5)
        dy[0, 0] = 16384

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
        for dtype in (torch.bfloat16, torch.float32):
            for count in (1, 3, 512, 4096):
                with self.subTest(dtype=dtype, count=count):
                    self.check_modulation("cpu", dtype, [0] * count, 1)
                    self.check_modulation("cpu", dtype, interleaved(count), 3)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        previous = torch.are_deterministic_algorithms_enabled()
        try:
            for deterministic in (False, True):
                torch.use_deterministic_algorithms(deterministic)
                for dtype in (torch.bfloat16, torch.float16, torch.float32):
                    for count in TOKEN_COUNTS:
                        with self.subTest(dtype=dtype, count=count, deterministic=deterministic):
                            self.check_modulation("cuda", dtype, [0] * count, 1)
                            self.check_modulation("cuda", dtype, interleaved(count), 3)
        finally:
            torch.use_deterministic_algorithms(previous)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_shuffled_indices(self):
        generator = torch.Generator(device="cuda").manual_seed(0)
        indices = torch.randint(0, 3, (16384,), device="cuda", generator=generator).tolist()
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                self.check_modulation("cuda", dtype, indices, 3)

    def test_frozen_table_matches_index_select(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                with self.subTest(device=device, dtype=dtype):
                    table = torch.arange(3 * 24, device=device, dtype=dtype).reshape(3, 24) / 16
                    shift, scale, gate = table.chunk(3, dim=-1)
                    indices = torch.tensor(interleaved(4096), device=device)
                    x = torch.ones(len(indices), 8, device=device, dtype=dtype, requires_grad=True)
                    other = x.flip(1)
                    y = _modulate_scale_shift(x, shift, scale, indices)
                    z = _modulate_gate(x, gate, other, indices)
                    torch.testing.assert_close(y, x * (1 + scale[indices]) + shift[indices], atol=0, rtol=0)
                    torch.testing.assert_close(z, x + gate[indices] * other, atol=0, rtol=0)
                    torch.autograd.backward((y, z), (torch.ones_like(y), torch.ones_like(z)))
                    self.assertIsNotNone(x.grad)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_frozen_projection_with_trainable_upstream(self):
        # A frozen adaln_proj still needs grad through the table to reach a trainable time_embedder.
        torch.manual_seed(0)
        device, dtype = "cuda", torch.bfloat16
        rows, dim, hidden, count = 3, 32, 8, 52800
        indices = torch.tensor([0] * (count - 1056) + [1] * 256 + [2] * 800, device=device)
        projection = torch.nn.Linear(dim, 3 * hidden, device=device, dtype=dtype).requires_grad_(False)
        upstream = torch.randn(rows, dim, device=device, requires_grad=True)
        x = torch.ones(count, hidden, device=device, dtype=dtype)
        other = x.flip(1)
        dy = torch.full_like(x, 0.5)

        shift, scale, gate = projection(upstream.to(dtype)).chunk(3, dim=-1)
        self.assertFalse(shift.is_leaf)
        self.assertTrue(shift.requires_grad)
        y = _modulate_scale_shift(x, shift, scale, indices)
        z = _modulate_gate(x, gate, other, indices)
        (grad,) = torch.autograd.grad((y, z), upstream, (dy, dy))

        def row_sums(g):
            return torch.stack([g[indices == i].sum(0, dtype=torch.float64) for i in range(rows)])

        expected = torch.cat([row_sums(dy), row_sums(dy * x), row_sums(dy * other)], dim=-1)
        expected = expected @ projection.weight.double()
        error = ((grad.double() - expected).norm() / expected.norm()).item()
        self.assertLess(error, 0.02, f"upstream gradient relative L2 error {error:.4f}")


if __name__ == "__main__":
    unittest.main()
