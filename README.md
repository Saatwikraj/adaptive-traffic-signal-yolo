# Adaptive Traffic Signal Controller

A 4-lane traffic signal simulation built with Python, YOLOv8 and OpenCV. Instead of fixed timers, it checks vehicle density on each lane and adjusts the green light duration in real time.

![Live 4-lane adaptive traffic signal dashboard](docs/demo.png)

## Project Structure
- `main.py`: main entry point with CLI options and live keyboard controls
- `src/config.py`: timing limits, vehicle weights and display settings
- `src/lane_detector.py`: reads lane video feeds, runs YOLOv8 detection and draws the lane HUD
- `src/signal_controller.py`: handles green time calculation, yellow transitions and early switching
- `src/dashboard.py`: combines all 4 lane feeds into a 2x2 grid with a dedicated top status bar
- `tests/test_signal_controller.py`: unit tests for signal timing and state transitions
- `tests/test_dashboard.py`: unit tests for grid layout and header status colors
- `docs/demo.png`: screenshot of the live simulation dashboard
- `assets/`: folder for the 4 local lane video clips (ignored by Git)

## How the Signal Timing Works
- **Vehicle weights:** Cars (`1.0`), Motorcycles (`0.8`), Buses (`2.5`) and Trucks (`2.5`)
- **Green time formula:** `min(max(5 + density * 1.5, 5), 20)` seconds
- **Early switch:** After the minimum `5s` green window, if the active lane density drops below `2.0`, the signal switches to yellow early instead of wasting time on an empty road

## Setup & Usage

1. Create a virtual environment and install dependencies:
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

2. Place your 4 video clips inside `assets/` as `lane1.mp4`, `lane2.mp4`, `lane3.mp4` and `lane4.mp4`.

3. Run the simulation:
```bash
python main.py
```

Optional custom arguments:
```bash
python main.py --model yolov8n.pt --videos assets/lane1.mp4 assets/lane2.mp4 assets/lane3.mp4 assets/lane4.mp4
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