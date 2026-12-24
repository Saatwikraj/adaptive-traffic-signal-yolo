import unittest

import numpy as np

from src.config import DISPLAY_HEIGHT, DISPLAY_WIDTH
from src.dashboard import HEADER_HEIGHT, build_dashboard


class TestDashboard(unittest.TestCase):
    """Unit tests for the 2x2 dashboard layout and status header."""

    def _make_frames(self, height=360, width=640, fill_value=0):
        return [
            np.full((height, width, 3), fill_value, dtype=np.uint8)
            for _ in range(4)
        ]

    def test_output_shape_and_dtype(self):
        frames = self._make_frames()
        canvas = build_dashboard(frames, "ACTIVE: LANE 1 (GREEN) | TIME LEFT: 10s")
        self.assertEqual(canvas.shape, (DISPLAY_HEIGHT, DISPLAY_WIDTH, 3))
        self.assertEqual(canvas.dtype, np.uint8)

    def test_invalid_frame_count_raises_error(self):
        three_frames = self._make_frames()[:3]
        with self.assertRaises(ValueError):
            build_dashboard(three_frames, "ACTIVE: LANE 1 (GREEN) | TIME LEFT: 5s")

    def test_mismatched_frame_sizes_are_resized(self):
        frames = self._make_frames(height=240, width=320)
        canvas = build_dashboard(frames, "ACTIVE: LANE 2 (YELLOW) | TIME LEFT: 2s")
        self.assertEqual(canvas.shape, (DISPLAY_HEIGHT, DISPLAY_WIDTH, 3))

    def test_header_boundary_and_status_dot_colors(self):
        frames = self._make_frames(fill_value=255)

        green_canvas = build_dashboard(frames, "ACTIVE: LANE 1 (GREEN) | TIME LEFT: 8s")
        self.assertTrue(np.array_equal(green_canvas[0, 0], [24, 24, 24]))
        self.assertTrue(np.array_equal(green_canvas[HEADER_HEIGHT, 0], [255, 255, 255]))
        green_header = green_canvas[:HEADER_HEIGHT, :, :]
        self.assertTrue(np.any(np.all(green_header == [0, 255, 0], axis=-1)))

        yellow_canvas = build_dashboard(frames, "ACTIVE: LANE 1 (YELLOW) | TIME LEFT: 2s")
        yellow_header = yellow_canvas[:HEADER_HEIGHT, :, :]
        self.assertTrue(np.any(np.all(yellow_header == [0, 255, 255], axis=-1)))

        red_canvas = build_dashboard(frames, "ACTIVE: ALL (RED) | TIME LEFT: 0s")
        red_header = red_canvas[:HEADER_HEIGHT, :, :]
        self.assertTrue(np.any(np.all(red_header == [0, 0, 255], axis=-1)))


if __name__ == "__main__":
    unittest.main()