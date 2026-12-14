import random
import cv2
import numpy as np

from src.config import (
    CONFIDENCE_THRESHOLD,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    SIGNAL_COLORS,
    VEHICLE_WEIGHTS,
)


class TrafficLane:
    """Handles video capture, vehicle detection, and density scoring for a single lane."""

    def __init__(self, lane_id, video_path, model):
        self.lane_id = lane_id
        self.video_path = video_path
        self.model = model
        self.traffic_score = 0.0
        self.vehicle_count = 0
        self.detections = []
        self.current_color = SIGNAL_COLORS["R"]  # Default Red

        self.cap = cv2.VideoCapture(video_path)
        self.is_valid = self.cap.isOpened()

        if self.is_valid:
            # Skip to a random starting frame so identical test clips stay out of sync
            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames > 100:
                random_start = random.randint(0, total_frames - 100)
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, random_start)
        else:
            print(f"[WARNING] Lane {self.lane_id}: Could not open video '{video_path}'.")

    def set_color(self, color_code):
        """Update active signal border color ('G', 'Y', or 'R')."""
        self.current_color = SIGNAL_COLORS.get(color_code, SIGNAL_COLORS["R"])

    def release(self):
        """Release the OpenCV video capture handle."""
        if self.cap is not None:
            self.cap.release()