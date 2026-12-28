import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from diffsynth.core.data.operators import LoadVideo


class FrameSamplingTest(unittest.TestCase):
    def setUp(self):
        self.reader = Mock()
        self.reader.count_frames.return_value = 121
        self.reader.get_meta_data.return_value = {"fps": 24.0, "duration": 5.04}
        self.loader = LoadVideo(
            num_frames=121, time_division_factor=8, time_division_remainder=1,
            frame_rate=24, fix_frame_rate=True,
        )

    def test_native_rate_clip(self):
        import imageio.v2 as imageio
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "native.mp4")
            with imageio.get_writer(path, fps=24, codec="libx264", quality=8) as writer:
                for i in range(121):
                    writer.append_data(np.full((16, 16, 3), i * 2, dtype=np.uint8))
            frames = self.loader(path)
        self.assertEqual(len(frames), 121)
        self.assertGreater(frames[-1].getpixel((0, 0))[0], 235)

    def test_rounded_duration_at_native_rate(self):
        self.assertEqual(self.loader.get_num_frames(self.reader), 121)

    def test_native_rate_respects_requested_limit(self):
        self.loader.num_frames = 81
        self.assertEqual(self.loader.get_num_frames(self.reader), 81)

    def test_short_video_still_aligns_to_eight_n_plus_one(self):
        self.reader.count_frames.return_value = 120
        self.reader.get_meta_data.return_value = {"fps": 24.0, "duration": 5.0}
        self.assertEqual(self.loader.get_num_frames(self.reader), 113)

    def test_different_rate_still_uses_duration(self):
        self.reader.get_meta_data.return_value = {"fps": 30.0, "duration": 4.03}
        self.assertEqual(self.loader.get_available_num_frames(self.reader), 96)
        self.assertEqual(self.loader.get_num_frames(self.reader), 89)


if __name__ == "__main__":
    unittest.main()
