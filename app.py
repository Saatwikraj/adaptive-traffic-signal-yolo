import os
import time

import streamlit as st
from ultralytics import YOLO

from scripts.download_samples import download_sample_videos
from src.config import MODEL_PATH, VIDEO_FILES
from src.dashboard import build_dashboard
from src.lane_detector import TrafficLane
from src.signal_controller import SignalController

st.set_page_config(
    page_title="Adaptive Traffic Signal AI",
    layout="wide",
)


@st.cache_resource
def load_model(model_path):
    """Load and cache the YOLOv8 weights once across sessions."""
    return YOLO(model_path)


@st.cache_resource
def ensure_sample_videos():
    """Download the 4 sample lane clips from the v1.0.0 release if missing."""
    return download_sample_videos(assets_dir="assets", force=False)


def main():
    st.title("Adaptive Traffic Signal Controller")
    st.caption(
        "Real-time 4-lane YOLOv8 traffic density detection with dynamic green-light allocation."
    )

    with st.sidebar:
        st.header("Simulation Controls")
        run_sim = st.toggle("Run live simulation", value=False)
        max_frames = st.slider(
            "Frames per run",
            min_value=50,
            max_value=400,
            value=150,
            step=50,
            help="Limits each browser run so free cloud CPUs stay responsive.",
        )
        st.divider()
        st.markdown(
            "**How timing works**\n"
            "- Cars `1.0`, Motorcycles `0.8`, Buses/Trucks `2.5`\n"
            "- Green time: `5s` to `20s` based on density\n"
            "- Early switch if active lane density drops below `2.0`"
        )
        st.info(
            "Cloud CPUs run slower than local hardware. Run `python main.py` "
            "locally for full-speed desktop playback."
        )

    if not run_sim:
        if os.path.exists("docs/demo.png"):
            st.image("docs/demo.png", width="stretch")
        st.info(
            "Toggle **Run live simulation** in the left sidebar to start the "
            "live 4-lane YOLOv8 dashboard."
        )
        return

    with st.spinner("Checking sample traffic videos..."):
        ready = ensure_sample_videos()
    if not ready:
        st.error(
            "Could not prepare the 4 sample videos. Check the v1.0.0 GitHub release assets."
        )
        return

    with st.spinner(f"Loading YOLOv8 model ({MODEL_PATH})..."):
        model = load_model(MODEL_PATH)

    metric_cols = st.columns(4)
    metric_slots = [col.empty() for col in metric_cols]
    frame_slot = st.empty()
    progress_bar = st.progress(0)

    lanes = [TrafficLane(i + 1, path, model) for i, path in enumerate(VIDEO_FILES)]
    controller = SignalController(num_lanes=len(lanes))

    try:
        for step in range(max_frames):
            frames = []
            densities = []

            for i, lane in enumerate(lanes):
                lane.set_color(controller.get_lane_color(i))
                frame = lane.process_frame()
                frames.append(frame)
                densities.append(lane.traffic_score)

                state_label = {
                    "G": "GREEN",
                    "Y": "YELLOW",
                    "R": "RED",
                }.get(controller.get_lane_color(i), "RED")

                metric_slots[i].metric(
                    label=f"Lane {i + 1} ({state_label})",
                    value=f"{lane.traffic_score:.1f}",
                    delta=f"{lane.vehicle_count} vehicles",
                    delta_color="off",
                )

            controller.update(densities)
            dashboard = build_dashboard(frames, controller.get_status_text())
            frame_slot.image(dashboard, channels="BGR", width="stretch")
            progress_bar.progress((step + 1) / max_frames)
            time.sleep(0.01)

        st.success(
            "Demo cycle complete. Toggle **Run live simulation** off and on to run another cycle."
        )
    finally:
        for lane in lanes:
            lane.release()


if __name__ == "__main__":
    main()