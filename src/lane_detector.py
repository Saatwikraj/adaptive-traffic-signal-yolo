import random
import cv2
import numpy as np

from src.config import (
    CLASS_CONFIDENCE_THRESHOLDS,
    CONFIDENCE_THRESHOLD,
    DETECT_EVERY_N_FRAMES,
    DETECTION_CONF_FLOOR,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    HEAVY_VEHICLE_COLOR,
    HUD_OVERLAY_ALPHA,
    INFERENCE_IMAGE_SIZE,
    MIN_BOX_AREA,
    NMS_IOU_THRESHOLD,
    ROI_TOP_RATIO,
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

        # Stagger inference cycles across lanes so all 4 don't block the same frame
        self._frame_index = (lane_id - 1) % max(1, DETECT_EVERY_N_FRAMES)
        self._has_inferred = False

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

    def _run_inference(self, frame):
        """Run YOLOv8 on the lane frame and update cached detections and density."""
        results = self.model(
            frame,
            conf=DETECTION_CONF_FLOOR,
            iou=NMS_IOU_THRESHOLD,
            imgsz=INFERENCE_IMAGE_SIZE,
            agnostic_nms=True,
            verbose=False,
        )

        roi_top_y = int(FRAME_HEIGHT * ROI_TOP_RATIO)
        detections = []
        score = 0.0
        count = 0

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                if cls not in VEHICLE_WEIGHTS:
                    continue

                min_conf = CLASS_CONFIDENCE_THRESHOLDS.get(cls, CONFIDENCE_THRESHOLD)
                if conf < min_conf:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x1 = max(0, min(FRAME_WIDTH - 1, x1))
                y1 = max(0, min(FRAME_HEIGHT - 1, y1))
                x2 = max(0, min(FRAME_WIDTH - 1, x2))
                y2 = max(0, min(FRAME_HEIGHT - 1, y2))

                center_y = (y1 + y2) // 2
                if center_y < roi_top_y:
                    continue

                if (x2 - x1) * (y2 - y1) < MIN_BOX_AREA:
                    continue

                count += 1
                weight = VEHICLE_WEIGHTS[cls]
                score += weight

                label = self.model.names[cls]
                detections.append((x1, y1, x2, y2, label, weight))

        self.detections = detections
        self.traffic_score = score
        self.vehicle_count = count
        self._has_inferred = True

    def process_frame(self):
        """Read the next frame, run staggered YOLO inference and render overlays."""
        frame, ok = self._read_frame()

        if not ok:
            self.detections = []
            self.traffic_score = 0.0
            self.vehicle_count = 0
            return frame

        should_infer = (
            not self._has_inferred
            or self._frame_index % max(1, DETECT_EVERY_N_FRAMES) == 0
        )
        self._frame_index += 1

        if should_infer:
            self._run_inference(frame)

        self._draw_detections(frame)
        self._draw_hud(frame)
        return frame

    def _draw_detections(self, frame):
        """Draw bounding boxes and compact weight tags on every detected vehicle."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.36
        thickness = 1

        # Draw smaller distant vehicles first so foreground cars stay sharp on top
        ordered = sorted(
            self.detections,
            key=lambda d: (d[2] - d[0]) * (d[3] - d[1]),
        )

        for x1, y1, x2, y2, label, weight in ordered:
            color = HEAVY_VEHICLE_COLOR if weight > 1.0 else STANDARD_VEHICLE_COLOR
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label_text = f"{label} ({weight})"
            (text_w, text_h), baseline = cv2.getTextSize(
                label_text, font, font_scale, thickness
            )

            tag_w = text_w + 6
            tag_h = text_h + baseline + 2

            tag_x1 = max(8, min(x1, FRAME_WIDTH - tag_w - 8))
            if y1 - tag_h - 1 >= 8:
                tag_y1 = y1 - tag_h - 1
            else:
                tag_y1 = min(y1 + 2, FRAME_HEIGHT - tag_h - 8)
            tag_x2 = tag_x1 + tag_w
            tag_y2 = tag_y1 + tag_h

            cv2.rectangle(frame, (tag_x1, tag_y1), (tag_x2, tag_y2), (18, 18, 18), -1)
            cv2.putText(
                frame,
                label_text,
                (tag_x1 + 3, tag_y2 - baseline - 1),
                font,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

    def _draw_hud(self, frame):
        """Draw the active traffic signal border and a semi-transparent lane info overlay."""
        cv2.rectangle(
            frame, (0, 0), (FRAME_WIDTH - 1, FRAME_HEIGHT - 1), self.current_color, 10
        )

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