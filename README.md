# Adaptive Traffic Signal Controller

A 4-lane traffic signal simulation built with Python, YOLOv8 and OpenCV. Instead of fixed timers, it checks vehicle density on each lane and adjusts the green light duration in real time.

## Live Demo
**[Launch 1-Click Live Web Demo](https://adaptive-traffic-signal-yolo.streamlit.app)** *(interactive 4-lane analyzer, photo tester & timing simulator — no installation required)*

https://github.com/user-attachments/assets/cffed0f5-3ece-4091-a11c-9916b3c23a9a

## Project Structure
- `main.py`: main entry point with CLI options and live keyboard controls
- `app.py`: Streamlit web app for the 1-click browser demo and road photo tester
- `packages.txt`: Linux system dependencies for cloud OpenCV deployment
- `src/config.py`: timing limits, vehicle weights, confidence thresholds and display settings
- `src/lane_detector.py`: handles lane video capture, staggered YOLOv8 inference and HUD rendering
- `src/signal_controller.py`: handles green time calculation, yellow transitions and early switching
- `src/dashboard.py`: combines all 4 lane feeds into a 2x2 grid with a dedicated top status bar
- `scripts/download_samples.py`: downloads the 4 sample lane videos from the GitHub release
- `tests/test_signal_controller.py`: unit tests for signal timing and state transitions
- `tests/test_dashboard.py`: unit tests for grid layout and header status colors
- `docs/`: screenshots showing the green and yellow signal states
- `assets/`: folder for the 4 local lane video clips (ignored by Git)

## How the Signal Timing Works
- **Vehicle weights:** Cars (`1.0`), Motorcycles (`0.8`), Buses (`2.5`) and Trucks (`2.5`)
- **Green time formula:** `min(max(5 + density * 1.5, 5), 20)` seconds
- **Early switch:** After the minimum `5s` green window, if the active lane density drops below `2.0`, the signal switches to yellow early instead of wasting time on an empty road

### Yellow Phase Transition
Before switching to the next lane, the active lane enters a `3s` yellow transition with matching border and header indicators:

![Adaptive traffic signal dashboard during yellow phase transition](docs/demo_yellow.png)

## Performance & Detection Choices
- Runs staggered YOLOv8 inference (`yolov8n.pt` every 3rd frame per lane) so 4 simultaneous video feeds stay smooth on a laptop CPU
- Enables class-agnostic NMS with stricter confidence thresholds for heavy vehicles (`0.65`) than cars and motorcycles (`0.40`)
- Ignores the top 20% horizon strip and tiny distant boxes below `180` square pixels to cut down on off-road false positives

## Known Limitations
- Pretrained COCO weights cover car, motorcycle, bus, train and truck classes but do not include dedicated ambulance or van classes, so commercial vans or emergency vehicles may be labeled as trucks or cars.
- Future improvements include custom polygon lane masks and fine-tuned weights for emergency vehicle priority.

## Setup & Usage

1. Clone the repository and install dependencies:
```bash
git clone [https://github.com/Saatwikraj/adaptive-traffic-signal-yolo.git](https://github.com/Saatwikraj/adaptive-traffic-signal-yolo.git)
cd adaptive-traffic-signal-yolo
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

2. Download the 4 sample traffic videos into `assets/`:
```bash
python scripts/download_samples.py
```
*(You can also download `sample_videos.zip` manually from the [v1.0.0 Release](https://github.com/Saatwikraj/adaptive-traffic-signal-yolo/releases/tag/v1.0.0) or drop in your own `lane1.mp4` through `lane4.mp4` clips.)*

3. Run the simulation:
```bash
python main.py
```

Optional custom arguments (for example, `yolov8s.pt` if you have a GPU):
```bash
python main.py --model yolov8s.pt --videos assets/lane1.mp4 assets/lane2.mp4 assets/lane3.mp4 assets/lane4.mp4
```

To run the web interface locally:
```bash
streamlit run app.py
```

### Keyboard Controls
- `p`: pause or resume the live feed
- `s`: save a PNG snapshot of the current 2x2 dashboard
- `q`: exit the simulation

## Running Tests
```bash
python -m unittest discover -s tests -v
```

## License
Released under the [MIT License](LICENSE).
