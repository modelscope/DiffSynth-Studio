import unittest

import torch

from diffsynth.models.wan_video_vae import WanVideoVAE


class TestWanVideoVAE(unittest.TestCase):
    def test_tile_mask_with_zero_overlap_on_one_or_both_axes(self):
        # Mask construction only needs the tile shape, not the VAE weights.
        with torch.device("meta"):
            vae = WanVideoVAE()
        tile = torch.empty(1, 3, 1, 4, 4)
        bounds = (True, False, True, False)

        mask = vae.build_mask(tile, bounds, border_width=(0, 0))
        torch.testing.assert_close(mask, torch.ones(1, 1, 1, 4, 4))

        # With only horizontal overlap, the right edge still fades normally.
        mask = vae.build_mask(tile, bounds, border_width=(0, 2))
        expected = torch.tensor([1.0, 1.0, 1.0, 0.5]).expand(1, 1, 1, 4, 4)
        torch.testing.assert_close(mask, expected)

        mask = vae.build_mask(tile, bounds, border_width=(2, 0))
        torch.testing.assert_close(mask, expected.transpose(-2, -1))
