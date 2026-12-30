"""Regression test for DiffusionTrainingModule.transfer_data_to_device.

Some backends do not support float64 and silently demote it to float32 during
``Tensor.to(device)`` (MPS is the known upstream case; CUDA-compat layers on
other accelerators behave the same way). The helper used to decide whether to
cast to the model dtype by checking ``data.dtype`` *after* the device transfer,
so a precision-sensitive float64 tensor was mistaken for an ordinary float32
model input and quantized to bfloat16. MiniMax-H3 builds its 3D RoPE position
grids in float64, so this corrupts RoPE phases.

Run from the repository root:

    python -m pytest tests/test_transfer_data_to_device.py -v

or, without pytest:

    python -m unittest discover -s tests -p 'test_transfer_data_to_device.py' -v
"""
import os
import sys
import unittest

import torch

# Keep the test runnable from a plain checkout without `pip install -e .`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diffsynth.diffusion.training_module import DiffusionTrainingModule  # noqa: E402


class DemoteFloat64OnDeviceTransfer(torch.Tensor):
    """Tensor that emulates a backend with no float64 support.

    A real device transfer is simulated with ``to("cpu")``; the subclass
    demotes float64 to float32 exactly as MPS / CUDA-compat layers do. Dtype
    casts such as ``to(torch.bfloat16)`` are left untouched so that the helper
    under test still behaves normally.
    """

    def to(self, *args, **kwargs):
        result = torch.Tensor.to(self, *args, **kwargs)
        dtype = kwargs.get("dtype")
        if args and isinstance(args[0], torch.dtype):
            dtype = args[0]
        if self.dtype == torch.float64 and dtype is None:
            result = torch.Tensor.to(result, torch.float32)
        return result


class TestTransferDataToDevice(unittest.TestCase):
    def setUp(self):
        self.module = DiffusionTrainingModule()

    def test_float64_positions_keep_precision_on_dtype_demoting_backend(self):
        # Non-integer coordinates are exactly where bfloat16 loses precision:
        # 1024.5 becomes 1024.0, shifting RoPE phases by half a grid step.
        positions = torch.tensor(
            [[[1.25, 2.5, 3.75], [1024.5, 7.75, 9.125]]], dtype=torch.float64
        ).as_subclass(DemoteFloat64OnDeviceTransfer)

        result = self.module.transfer_data_to_device(
            positions, "cpu", torch.bfloat16
        )

        self.assertNotEqual(result.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(result.float(), positions.float()))

    def test_nested_cached_payload_keeps_positions(self):
        # Real pipelines pass a (shared, posi, nega) tuple whose `packed` dict
        # holds img_position_ids; the helper must recurse without downcasting.
        positions = torch.tensor([[[0.0, 1.25, 2.5]]], dtype=torch.float64)
        positions = positions.as_subclass(DemoteFloat64OnDeviceTransfer)
        payload = ({"input_latents": torch.randn(2, 2)},
                   {"packed": {"img_position_ids": positions}},
                   {})

        result = self.module.transfer_data_to_device(
            payload, "cpu", torch.bfloat16
        )

        self.assertEqual(result[0]["input_latents"].dtype, torch.bfloat16)
        self.assertNotEqual(
            result[1]["packed"]["img_position_ids"].dtype, torch.bfloat16
        )
        self.assertTrue(torch.equal(
            result[1]["packed"]["img_position_ids"].float(), positions.float()
        ))

    def test_ordinary_float_tensors_still_cast_to_model_dtype(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                tensor = torch.ones(2, 2, dtype=dtype)
                result = self.module.transfer_data_to_device(
                    tensor, "cpu", torch.bfloat16
                )
                self.assertEqual(result.dtype, torch.bfloat16)

    def test_float64_on_backend_that_supports_it_is_untouched(self):
        # CUDA keeps float64. The fix must not change that path.
        positions = torch.tensor([[[1.25, 2.5, 3.75]]], dtype=torch.float64)
        result = self.module.transfer_data_to_device(
            positions, "cpu", torch.bfloat16
        )
        self.assertEqual(result.dtype, torch.float64)

    def test_none_and_non_tensor_values(self):
        self.assertIsNone(
            self.module.transfer_data_to_device(None, "cpu", torch.bfloat16)
        )
        self.assertEqual(
            self.module.transfer_data_to_device(3, "cpu", torch.bfloat16), 3
        )


if __name__ == "__main__":
    unittest.main()
