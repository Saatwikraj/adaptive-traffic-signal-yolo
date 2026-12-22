import time

from src.config import (
    DENSITY_TIME_MULTIPLIER,
    EARLY_STOP_DENSITY_THRESHOLD,
    MAX_GREEN_TIME,
    MIN_GREEN_TIME,
    YELLOW_TIME,
)


class SignalController:
    """Manages 4-lane traffic signal states and density-based green durations."""

    def __init__(self, num_lanes=4):
        self.num_lanes = num_lanes
        self.current_lane = 0
        self.state = "GREEN"  # Active states: "GREEN" or "YELLOW"
        self.start_time = time.time()
        self.green_duration = MIN_GREEN_TIME

    def calculate_green_duration(self, density):
        """Compute green duration from weighted lane density, clamped to min/max bounds."""
        computed = MIN_GREEN_TIME + (density * DENSITY_TIME_MULTIPLIER)
        return min(max(computed, MIN_GREEN_TIME), MAX_GREEN_TIME)

    def get_lane_color(self, lane_index):
        """Return signal code ('G', 'Y', or 'R') for the given lane index."""
        if lane_index == self.current_lane:
            return "G" if self.state == "GREEN" else "Y"
        return "R"

    def get_time_remaining(self):
        """Return remaining seconds for the current GREEN or YELLOW phase."""
        elapsed = time.time() - self.start_time
        active_duration = self.green_duration if self.state == "GREEN" else YELLOW_TIME
        return max(0, int(active_duration - elapsed))

    def get_status_text(self):
        """Return a formatted status string for the live dashboard banner."""
        remaining = self.get_time_remaining()
        return f"ACTIVE: LANE {self.current_lane + 1} ({self.state}) | TIME LEFT: {remaining}s"

    def update(self, traffic_densities):
        """Evaluate elapsed time and lane density to advance the signal state machine."""
        elapsed = time.time() - self.start_time

        if self.state == "GREEN":
            time_up = elapsed >= self.green_duration
            early_stop = (
                elapsed >= MIN_GREEN_TIME
                and traffic_densities[self.current_lane] < EARLY_STOP_DENSITY_THRESHOLD
            )

            if time_up or early_stop:
                self.state = "YELLOW"
                self.start_time = time.time()
                reason = "early stop (low traffic)" if early_stop and not time_up else "timer expired"
                print(f"[SIGNAL] Lane {self.current_lane + 1} -> YELLOW ({reason})")

        elif self.state == "YELLOW":
            if elapsed >= YELLOW_TIME:
                self.state = "GREEN"
                self.current_lane = (self.current_lane + 1) % self.num_lanes
                next_density = traffic_densities[self.current_lane]
                self.green_duration = self.calculate_green_duration(next_density)
                self.start_time = time.time()
                print(
                    f"[SIGNAL] Lane {self.current_lane + 1} -> GREEN for "
                    f"{self.green_duration:.1f}s (Density: {next_density:.1f})"
                )