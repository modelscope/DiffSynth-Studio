import unittest

from PIL import Image

from diffsynth.core.data.operators import ImageCropAndResize


class TestDynamicResize(unittest.TestCase):
    def test_grid_boundary(self):
        for size, expected in [
            ((704, 396), (1280, 720)),
            ((396, 704), (720, 1280)),
            ((1408, 792), (1280, 720)),
            ((792, 1408), (720, 1280)),
            ((640, 360), (1280, 720)),
        ]:
            with self.subTest(size=size):
                op = ImageCropAndResize(
                    min_pixels=921600, max_pixels=921600,
                    height_division_factor=16, width_division_factor=16,
                )
                self.assertEqual(op(Image.new("RGB", size)).size, expected)

    def test_alignment_still_rounds_down(self):
        op = ImageCropAndResize(
            min_pixels=262144, max_pixels=1048576,
            height_division_factor=16, width_division_factor=16,
        )
        self.assertEqual(op.get_height_width(Image.new("RGB", (320, 180))), (384, 672))

    def test_aligned_edge_is_retained(self):
        op = ImageCropAndResize(
            min_pixels=921600, max_pixels=1048576,
            height_division_factor=16, width_division_factor=16,
        )
        image = Image.new("RGB", (704, 396))
        image.paste("red", (0, 0, 704, 2))
        self.assertGreater(op(image).getpixel((640, 0))[0], 200)

    def test_scaled_dimensions_against_integer_bounds(self):
        for size in [(704, 396), (396, 704), (1408, 792), (792, 1408), (987, 681)]:
            image = Image.new("RGB", size)
            for limit in (921599, 921600, 921601):
                for grid in (1, 16, 32):
                    with self.subTest(size=size, limit=limit, grid=grid):
                        op = ImageCropAndResize(
                            min_pixels=limit, max_pixels=limit,
                            height_division_factor=grid, width_division_factor=grid,
                        )
                        h, w = op.get_height_width(image)
                        for x, y, result in [(size[0], size[1], w), (size[1], size[0], h)]:
                            self.assertEqual(result % grid, 0)
                            self.assertLessEqual(result**2 * y, limit * x)
                            self.assertLess(limit * x, (result + grid)**2 * y)
