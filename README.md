# Adaptive Traffic Signal Controller (YOLOv8 + OpenCV)

A real-time computer vision system that monitors 4 intersection lanes simultaneously, calculates weighted vehicle density using **YOLOv8**, and dynamically adjusts traffic signal durations to reduce idle waiting times.

## Architecture
- `src/config.py` — Centralized timing bounds, COCO vehicle weights, and display parameters
- `src/lane_detector.py` — Per-lane video stream ingestion, fallback handling, weighted YOLOv8 vehicle detection, and HUD overlays
- `src/signal_controller.py` — Adaptive green-time allocation, yellow transition handling, and early-stop state machine
- `tests/test_signal_controller.py` — Automated unit tests verifying timing clamps, lane wrap-around, and early-stop logic
- `main.py` — 2x2 real-time dashboard and simulation entry point *(upcoming)*

## Adaptive Signal Logic
- **Weighted Density:** Cars (`1.0`), Motorcycles (`0.8`), Buses (`2.5`), and Trucks (`2.5`)
- **Dynamic Green Time:** `min(max(5 + density * 1.5, 5), 20)` seconds
- **Early-Stop Optimization:** Automatically switches to `YELLOW` after the minimum `5s` window if the active lane's density drops below `2.0`

## Local Setup & Tests
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Run signal controller unit tests
python -m unittest discover -s tests -v