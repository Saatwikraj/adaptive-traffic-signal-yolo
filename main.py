import argparse
import os
import time

import cv2
from ultralytics import YOLO

from src.config import MODEL_PATH, VIDEO_FILES, WINDOW_TITLE
from src.dashboard import build_dashboard
from src.lane_detector import TrafficLane
from src.signal_controller import SignalController


def parse_args():
    """Parse optional CLI arguments for custom model weights or video feeds."""
    parser = argparse.ArgumentParser(
        description="Run the 4-lane adaptive traffic signal simulation."
    )
    parser.add_argument(
        "--model",
        default=MODEL_PATH,
        help=f"Path to YOLOv8 weights file (default: {MODEL_PATH})",
    )
    parser.add_argument(
        "--videos",
        nargs=4,
        default=VIDEO_FILES,
        metavar=("LANE1", "LANE2", "LANE3", "LANE4"),
        help="Paths to the 4 lane video files",
    )
    return parser.parse_args()


def save_snapshot(frame, output_dir="snapshots"):
    """Save the current 2x2 dashboard frame as a PNG image."""
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, f"dashboard_{int(time.time())}.png")
    cv2.imwrite(filename, frame)
    print(f"[INFO] Saved snapshot to '{filename}'")


def run_simulation(model_path=MODEL_PATH, video_files=VIDEO_FILES):
    """Load YOLOv8, initialize all 4 lanes and run the live adaptive signal loop."""
    if len(video_files) != 4:
        raise ValueError(f"Expected 4 video paths, got {len(video_files)}")

    print(f"[INFO] Loading YOLO model from '{model_path}'...")
    model = YOLO(model_path)

    lanes = [TrafficLane(i + 1, path, model) for i, path in enumerate(video_files)]
    controller = SignalController(num_lanes=len(lanes))

    print("[INFO] Simulation started. Controls: 'p' pause/resume, 's' snapshot, 'q' quit.")
    paused = False
    dashboard = None

    try:
        while True:
            if not paused or dashboard is None:
                frames = []
                densities = []

                for i, lane in enumerate(lanes):
                    lane.set_color(controller.get_lane_color(i))
                    frame = lane.process_frame()
                    frames.append(frame)
                    densities.append(lane.traffic_score)

                controller.update(densities)
                dashboard = build_dashboard(frames, controller.get_status_text())

            cv2.imshow(WINDOW_TITLE, dashboard)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("p"):
                paused = not paused
                status = "PAUSED" if paused else "RESUMED"
                print(f"[INFO] Simulation {status}")
            elif key == ord("s") and dashboard is not None:
                save_snapshot(dashboard)
    finally:
        for lane in lanes:
            lane.release()
        cv2.destroyAllWindows()
        print("[INFO] Simulation stopped cleanly.")


if __name__ == "__main__":
    args = parse_args()
    run_simulation(model_path=args.model, video_files=args.videos)