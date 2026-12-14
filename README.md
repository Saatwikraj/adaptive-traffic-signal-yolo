# Adaptive Traffic Signal Controller (YOLOv8 + OpenCV)

A real-time computer vision system that monitors 4 intersection lanes simultaneously, calculates weighted vehicle density using **YOLOv8**, and dynamically adjusts traffic signal durations to reduce idle waiting times.

## Planned Architecture
- `src/config.py` — Centralized timing bounds, COCO vehicle weights, and display parameters
- `src/lane_detector.py` — Per-lane video stream ingestion, fallback handling, and weighted YOLOv8 vehicle detection
- `src/signal_controller.py` — Adaptive green-time allocation and early-stop state machine *(in progress)*
- `main.py` — 2x2 real-time dashboard and simulation entry point *(upcoming)*

## Local Setup
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt