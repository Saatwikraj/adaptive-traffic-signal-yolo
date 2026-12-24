"""
Configuration parameters for the 4-Lane Adaptive Traffic Signal Controller.
"""

# Input video feeds for the 4 intersection lanes
VIDEO_FILES = [
    "assets/lane1.mp4",
    "assets/lane2.mp4",
    "assets/lane3.mp4",
    "assets/lane4.mp4",
]

# YOLOv8 model & performance settings
MODEL_PATH = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.40
DETECTION_CONF_FLOOR = 0.30   # Low floor so agnostic NMS suppresses weaker duplicate labels
NMS_IOU_THRESHOLD = 0.50
INFERENCE_IMAGE_SIZE = 640
DETECT_EVERY_N_FRAMES = 3     # Staggered inference keeps 4-lane CPU playback smooth

# Detection filtering (applied on 640x360 lane display scale)
ROI_TOP_RATIO = 0.20          # Ignore top 20% horizon/off-road rail strip
MIN_BOX_AREA = 180            # Ignore tiny distant horizon noise (px^2)

# Display & frame dimensions
FRAME_WIDTH = 640
FRAME_HEIGHT = 360
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720
WINDOW_TITLE = "Adaptive Traffic Signal AI (Press 'q' to exit)"

# Traffic signal timing bounds (seconds)
MIN_GREEN_TIME = 5
MAX_GREEN_TIME = 20
YELLOW_TIME = 3

# Adaptive timing parameters
DENSITY_TIME_MULTIPLIER = 1.5       # Extra green seconds per weighted vehicle unit
EARLY_STOP_DENSITY_THRESHOLD = 2.0  # Switch early if active lane density drops below this

# COCO class IDs mapped to traffic congestion weight
VEHICLE_WEIGHTS = {
    2: 1.0,  # Car
    3: 0.8,  # Motorcycle
    5: 2.5,  # Bus (counts as 2.5 cars)
    7: 2.5,  # Truck (counts as 2.5 cars)
}

# Stricter bar for heavy vehicles cuts down on off-road/van misclassifications
CLASS_CONFIDENCE_THRESHOLDS = {
    2: 0.40,  # Car
    3: 0.40,  # Motorcycle
    5: 0.65,  # Bus
    7: 0.65,  # Truck
}

# BGR colors for OpenCV signal borders
SIGNAL_COLORS = {
    "G": (0, 255, 0),    # Green
    "Y": (0, 255, 255),  # Yellow
    "R": (0, 0, 255),    # Red
}

# BGR colors & transparency for vehicle boxes and HUD
HEAVY_VEHICLE_COLOR = (0, 165, 255)   # Orange (Bus / Truck)
STANDARD_VEHICLE_COLOR = (0, 255, 0)  # Green (Car / Motorcycle)
HUD_OVERLAY_ALPHA = 0.65