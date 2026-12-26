import os

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

from scripts.download_samples import download_sample_videos
from src.config import (
    CLASS_CONFIDENCE_THRESHOLDS,
    CONFIDENCE_THRESHOLD,
    DENSITY_TIME_MULTIPLIER,
    DETECTION_CONF_FLOOR,
    EARLY_STOP_DENSITY_THRESHOLD,
    HEAVY_VEHICLE_COLOR,
    INFERENCE_IMAGE_SIZE,
    MAX_GREEN_TIME,
    MIN_BOX_AREA,
    MIN_GREEN_TIME,
    MODEL_PATH,
    NMS_IOU_THRESHOLD,
    ROI_TOP_RATIO,
    STANDARD_VEHICLE_COLOR,
    VEHICLE_WEIGHTS,
    VIDEO_FILES,
    YELLOW_TIME,
)
from src.dashboard import build_dashboard
from src.lane_detector import TrafficLane

st.set_page_config(
    page_title="Adaptive Traffic Signal AI",
    layout="wide",
)


def calculate_green_time(density):
    """Compute allocated green light duration using the adaptive density formula."""
    duration = MIN_GREEN_TIME + (density * DENSITY_TIME_MULTIPLIER)
    return round(min(max(duration, MIN_GREEN_TIME), MAX_GREEN_TIME), 1)


@st.cache_resource
def load_model(model_path):
    """Load and cache YOLOv8 weights once across browser sessions."""
    return YOLO(model_path)


@st.cache_resource
def ensure_sample_videos():
    """Download the 4 sample lane clips from the v1.0.0 release if missing."""
    return download_sample_videos(assets_dir="assets", force=False)


def analyze_four_lanes(active_lane_idx, phase="GREEN"):
    """Sample 1 fresh frame from each of the 4 lanes and run live YOLOv8 inference."""
    model = load_model(MODEL_PATH)
    lanes = [TrafficLane(i + 1, path, model) for i, path in enumerate(VIDEO_FILES)]

    try:
        frames = []
        lane_stats = []

        for i, lane in enumerate(lanes):
            if i == active_lane_idx:
                color_code = "Y" if phase == "YELLOW" else "G"
            else:
                color_code = "R"

            lane.set_color(color_code)
            frame = lane.process_frame()
            frames.append(frame)

            lane_stats.append(
                {
                    "lane_id": i + 1,
                    "density": lane.traffic_score,
                    "vehicles": lane.vehicle_count,
                    "green_time": calculate_green_time(lane.traffic_score),
                    "state": {"G": "GREEN", "Y": "YELLOW", "R": "RED"}[color_code],
                }
            )

        active_stat = lane_stats[active_lane_idx]
        timer_val = YELLOW_TIME if phase == "YELLOW" else int(round(active_stat["green_time"]))
        status_text = (
            f"ACTIVE: LANE {active_lane_idx + 1} ({phase}) | TIME LEFT: {timer_val}s"
        )
        dashboard = build_dashboard(frames, status_text)
        return dashboard, lane_stats, active_lane_idx, phase
    finally:
        for lane in lanes:
            lane.release()


def analyze_uploaded_image(image_bgr, model, apply_horizon_roi=False):
    """Run weighted YOLOv8 vehicle detection on a user-uploaded traffic image."""
    orig_h, orig_w = image_bgr.shape[:2]
    target_w = 960
    scale = target_w / orig_w
    resized_h = max(1, int(orig_h * scale))
    frame = cv2.resize(image_bgr, (target_w, resized_h))

    results = model(
        frame,
        conf=DETECTION_CONF_FLOOR,
        iou=NMS_IOU_THRESHOLD,
        imgsz=INFERENCE_IMAGE_SIZE,
        agnostic_nms=True,
        verbose=False,
    )

    roi_top_y = int(resized_h * ROI_TOP_RATIO)
    detections = []
    breakdown = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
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
            x1 = max(0, min(target_w - 1, x1))
            y1 = max(0, min(resized_h - 1, y1))
            x2 = max(0, min(target_w - 1, x2))
            y2 = max(0, min(resized_h - 1, y2))

            if apply_horizon_roi and ((y1 + y2) // 2) < roi_top_y:
                continue

            if (x2 - x1) * (y2 - y1) < MIN_BOX_AREA:
                continue

            label = model.names[cls]
            weight = VEHICLE_WEIGHTS[cls]
            count += 1
            score += weight
            if label in breakdown:
                breakdown[label] += 1
            detections.append((x1, y1, x2, y2, label, weight))

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    thickness = 1

    ordered = sorted(detections, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]))
    for x1, y1, x2, y2, label, weight in ordered:
        color = HEAVY_VEHICLE_COLOR if weight > 1.0 else STANDARD_VEHICLE_COLOR
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label_text = f"{label} ({weight})"
        (text_w, text_h), baseline = cv2.getTextSize(
            label_text, font, font_scale, thickness
        )
        tag_w = text_w + 8
        tag_h = text_h + baseline + 4

        tag_x1 = max(4, min(x1, target_w - tag_w - 4))
        tag_y1 = y1 - tag_h - 1 if (y1 - tag_h - 1) >= 4 else min(y1 + 2, resized_h - tag_h - 4)

        cv2.rectangle(frame, (tag_x1, tag_y1), (tag_x1 + tag_w, tag_y1 + tag_h), (18, 18, 18), -1)
        cv2.putText(
            frame,
            label_text,
            (tag_x1 + 4, tag_y1 + tag_h - baseline - 2),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    return frame, round(score, 1), count, breakdown


def main():
    st.title("Adaptive Traffic Signal Controller")
    st.caption(
        "4-lane YOLOv8 traffic density analysis and dynamic signal timing allocation."
    )

    if "next_lane" not in st.session_state:
        st.session_state.next_lane = 0
    if "live_result" not in st.session_state:
        st.session_state.live_result = None

    tab_live, tab_upload, tab_logic = st.tabs(
        [
            "Live 4-Lane Analyzer",
            "Test Your Own Road Photo",
            "Timing Formula & Reference",
        ]
    )

    with tab_live:
        st.write(
            "Sample 4 live frames from the highway feeds and run YOLOv8 + adaptive signal "
            "timing directly in the browser without video streaming lag."
        )

        btn_col1, btn_col2, _ = st.columns([2, 2, 3])
        run_green = btn_col1.button(
            "Analyze Live 4-Lane Snapshot",
            type="primary",
            width="stretch",
        )
        run_yellow = btn_col2.button(
            "Simulate Yellow Transition",
            width="stretch",
        )

        if run_green or run_yellow:
            with st.spinner("Preparing sample clips and running YOLOv8 across 4 lanes..."):
                ready = ensure_sample_videos()
                if not ready:
                    st.error(
                        "Could not download sample videos from the v1.0.0 GitHub release."
                    )
                else:
                    phase = "YELLOW" if run_yellow else "GREEN"
                    active_idx = st.session_state.next_lane
                    st.session_state.live_result = analyze_four_lanes(active_idx, phase)
                    st.session_state.next_lane = (active_idx + 1) % 4

        if st.session_state.live_result is not None:
            dashboard, lane_stats, active_idx, phase = st.session_state.live_result

            cols = st.columns(4)
            for col, stat in zip(cols, lane_stats):
                col.metric(
                    label=f"Lane {stat['lane_id']} ({stat['state']})",
                    value=f"{stat['density']:.1f} density",
                    delta=f"{stat['vehicles']} vehicles | {stat['green_time']}s green",
                    delta_color="off",
                )

            st.image(dashboard, channels="BGR", width="stretch")

            active_stat = lane_stats[active_idx]
            if phase == "YELLOW":
                st.warning(
                    f"Lane {active_stat['lane_id']} is in its **{YELLOW_TIME}s YELLOW** "
                    f"clearance phase before handing off to Lane {((active_idx + 1) % 4) + 1}."
                )
            elif active_stat["density"] < EARLY_STOP_DENSITY_THRESHOLD:
                st.info(
                    f"Lane {active_stat['lane_id']} density (`{active_stat['density']:.1f}`) "
                    f"is below `{EARLY_STOP_DENSITY_THRESHOLD}` — early-switch logic triggers "
                    f"after the minimum `{MIN_GREEN_TIME}s` green window."
                )
            else:
                st.success(
                    f"Lane {active_stat['lane_id']} allocated **{active_stat['green_time']}s GREEN** "
                    f"based on weighted density `{active_stat['density']:.1f}` "
                    f"({active_stat['vehicles']} vehicles detected)."
                )
        else:
            if os.path.exists("docs/demo.png"):
                st.image(
                    "docs/demo.png",
                    caption="Sample output from local real-time run — click 'Analyze Live 4-Lane Snapshot' above to run live YOLOv8 inference.",
                    width="stretch",
                )

        st.caption(
            "For full-speed real-time video playback across all 4 feeds simultaneously, "
            "run `python main.py` locally."
        )

    with tab_upload:
        st.write(
            "Upload any road or intersection photo to test YOLOv8 vehicle detection and "
            "weighted green-time scoring live."
        )
        uploaded_file = st.file_uploader(
            "Choose a road image (JPG or PNG)",
            type=["jpg", "jpeg", "png"],
        )
        apply_roi = st.checkbox(
            "Ignore top 20% horizon strip (recommended for elevated highway cameras)",
            value=False,
        )

        if uploaded_file is not None:
            file_bytes = np.frombuffer(uploaded_file.getvalue(), np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if image_bgr is None:
                st.error("Could not decode that image. Try another JPG or PNG file.")
            else:
                with st.spinner("Running YOLOv8 vehicle detection..."):
                    model = load_model(MODEL_PATH)
                    annotated, score, count, breakdown = analyze_uploaded_image(
                        image_bgr, model, apply_horizon_roi=apply_roi
                    )

                green_time = calculate_green_time(score)
                m1, m2, m3 = st.columns(3)
                m1.metric("Vehicles Detected", count)
                m2.metric("Weighted Density", f"{score:.1f}")
                m3.metric("Allocated Green Time", f"{green_time}s")

                st.image(annotated, channels="BGR", width="stretch")

                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Cars (1.0x)", breakdown["car"])
                b2.metric("Motorcycles (0.8x)", breakdown["motorcycle"])
                b3.metric("Buses (2.5x)", breakdown["bus"])
                b4.metric("Trucks (2.5x)", breakdown["truck"])

    with tab_logic:
        st.subheader("Interactive Green-Time Calculator")
        s1, s2, s3, s4 = st.columns(4)
        n_cars = s1.slider("Cars (1.0x)", 0, 15, 5)
        n_motos = s2.slider("Motorcycles (0.8x)", 0, 10, 1)
        n_buses = s3.slider("Buses (2.5x)", 0, 6, 1)
        n_trucks = s4.slider("Trucks (2.5x)", 0, 6, 0)

        sim_density = round(
            n_cars * 1.0 + n_motos * 0.8 + n_buses * 2.5 + n_trucks * 2.5, 1
        )
        sim_green = calculate_green_time(sim_density)
        early_flag = (
            "Triggers after 5s min green"
            if sim_density < EARLY_STOP_DENSITY_THRESHOLD
            else "Normal full green window"
        )

        r1, r2, r3 = st.columns(3)
        r1.metric("Weighted Density", f"{sim_density:.1f}")
        r2.metric("Allocated Green Time", f"{sim_green}s")
        r3.metric("Early-Switch Rule", early_flag)

        st.divider()
        st.subheader("Reference Signal Phases")
        img_col1, img_col2 = st.columns(2)
        if os.path.exists("docs/demo.png"):
            img_col1.image("docs/demo.png", caption="Green Phase Allocation", width="stretch")
        if os.path.exists("docs/demo_yellow.png"):
            img_col2.image(
                "docs/demo_yellow.png", caption="3s Yellow Transition", width="stretch"
            )


if __name__ == "__main__":
    main()