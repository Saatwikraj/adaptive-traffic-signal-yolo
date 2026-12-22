import time
import unittest

from src.config import MAX_GREEN_TIME, MIN_GREEN_TIME, YELLOW_TIME
from src.signal_controller import SignalController


class TestSignalController(unittest.TestCase):
    """Unit tests for adaptive green-time calculation and signal state transitions."""

    def test_green_duration_clamping(self):
        controller = SignalController(num_lanes=4)
        self.assertEqual(controller.calculate_green_duration(0.0), MIN_GREEN_TIME)
        self.assertEqual(controller.calculate_green_duration(4.0), 11.0)
        self.assertEqual(controller.calculate_green_duration(50.0), MAX_GREEN_TIME)

    def test_lane_colors_during_green_and_yellow(self):
        controller = SignalController(num_lanes=4)
        self.assertEqual(controller.get_lane_color(0), "G")
        self.assertEqual(controller.get_lane_color(1), "R")
        self.assertEqual(controller.get_lane_color(2), "R")
        self.assertEqual(controller.get_lane_color(3), "R")

        controller.state = "YELLOW"
        self.assertEqual(controller.get_lane_color(0), "Y")
        self.assertEqual(controller.get_lane_color(1), "R")

    def test_early_stop_triggers_yellow_when_lane_clears(self):
        controller = SignalController(num_lanes=4)
        controller.green_duration = MAX_GREEN_TIME
        controller.start_time = time.time() - (MIN_GREEN_TIME + 1)

        # Active lane (lane 0) density dropped below threshold (2.0)
        controller.update([1.0, 8.0, 5.0, 3.0])
        self.assertEqual(controller.state, "YELLOW")

    def test_yellow_transitions_to_next_lane_and_wraps_around(self):
        controller = SignalController(num_lanes=4)
        controller.current_lane = 3
        controller.state = "YELLOW"
        controller.start_time = time.time() - (YELLOW_TIME + 1)

        controller.update([6.0, 2.0, 4.0, 1.0])
        self.assertEqual(controller.state, "GREEN")
        self.assertEqual(controller.current_lane, 0)
        self.assertEqual(controller.green_duration, 14.0)  # 5 + (6.0 * 1.5)


if __name__ == "__main__":
    unittest.main()