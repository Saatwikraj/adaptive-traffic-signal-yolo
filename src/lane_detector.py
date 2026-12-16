import random
import cv2
import numpy as np

from src.config import (
    CONFIDENCE_THRESHOLD,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    HEAVY_VEHICLE_COLOR,
    HUD_OVERLAY_ALPHA,
    SIGNAL_COLORS,
    STANDARD_VEHICLE_COLOR,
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

    def _read_frame(self):
        """Read and resize the next video frame, looping automatically at end of clip."""
        if not self.is_valid:
            fallback = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
            cv2.putText(
                fallback,
                f"LANE {self.lane_id}: NO VIDEO FEED",
                (120, FRAME_HEIGHT // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
            return fallback, False

        ret, frame = self.cap.read()
        if not ret:
            # Restart video from frame 0 when the clip finishes
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()

        if not ret or frame is None:
            fallback = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
            return fallback, False

        return cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT)), True

    def process_frame(self):
        """Run YOLOv8 inference on the current frame and compute weighted traffic density."""
        frame, ok = self._read_frame()
        self.detections = []

        if not ok:
            self.traffic_score = 0.0
            self.vehicle_count = 0
            return frame

        results = self.model(frame, stream=True, verbose=False)

        score = 0.0
        count = 0

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                if cls in VEHICLE_WEIGHTS and conf > CONFIDENCE_THRESHOLD:
                    count += 1
                    weight = VEHICLE_WEIGHTS[cls]
                    score += weight

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    label = self.model.names[cls]
                    self.detections.append((x1, y1, x2, y2, label, weight))

        self.traffic_score = score
        self.vehicle_count = count

        self._draw_detections(frame)
        self._draw_hud(frame)
        return frame

    def _draw_detections(self, frame):
        """Draw color-coded bounding boxes and weight labels for detected vehicles."""
        for x1, y1, x2, y2, label, weight in self.detections:
            color = HEAVY_VEHICLE_COLOR if weight > 1.0 else STANDARD_VEHICLE_COLOR
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label_text = f"{label} ({weight})"
            text_y = max(y1 - 6, 16)  # Keep label visible near top edge
            cv2.putText(
                frame,
                label_text,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    def _draw_hud(self, frame):
        """Draw the active traffic signal border and a semi-transparent lane info overlay."""
        # Signal color border around the lane frame
        cv2.rectangle(frame, (0, 0), (FRAME_WIDTH, FRAME_HEIGHT), self.current_color, 10)

        # Semi-transparent backdrop so white HUD text stays readable on bright roads
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (235, 118), (0, 0, 0), -1)
        cv2.addWeighted(
            overlay, HUD_OVERLAY_ALPHA, frame, 1.0 - HUD_OVERLAY_ALPHA, 0, frame
        )

        cv2.putText(
            frame,
            f"LANE {self.lane_id}",
            (22, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Density: {self.traffic_score:.1f}",
            (22, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Vehicles: {self.vehicle_count}",
            (22, 104),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    def set_color(self, color_code):
        """Update active signal border color ('G', 'Y', or 'R')."""
        self.current_color = SIGNAL_COLORS.get(color_code, SIGNAL_COLORS["R"])

    def release(self):
        """Release the OpenCV video capture handle."""
        if self.cap is not None:
            self.cap.release()