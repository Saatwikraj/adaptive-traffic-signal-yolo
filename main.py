import cv2
from ultralytics import YOLO

from src.config import MODEL_PATH, VIDEO_FILES, WINDOW_TITLE
from src.dashboard import build_dashboard
from src.lane_detector import TrafficLane
from src.signal_controller import SignalController


def run_simulation(model_path=MODEL_PATH, video_files=VIDEO_FILES):
    """Load YOLOv8, initialize all 4 lanes and run the live adaptive signal loop."""
    if len(video_files) != 4:
        raise ValueError(f"Expected 4 video paths, got {len(video_files)}")

    print(f"[INFO] Loading YOLO model from '{model_path}'...")
    model = YOLO(model_path)

    lanes = [TrafficLane(i + 1, path, model) for i, path in enumerate(video_files)]
    controller = SignalController(num_lanes=len(lanes))

    print("[INFO] Simulation started. Press 'q' to exit.")

    try:
        while True:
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

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        for lane in lanes:
            lane.release()
        cv2.destroyAllWindows()
        print("[INFO] Simulation stopped cleanly.")


if __name__ == "__main__":
    run_simulation()