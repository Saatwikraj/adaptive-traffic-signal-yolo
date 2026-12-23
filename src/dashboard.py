import cv2
import numpy as np

from src.config import DISPLAY_HEIGHT, DISPLAY_WIDTH

HEADER_HEIGHT = 56


def build_dashboard(frames, status_text):
    """Arrange 4 lane frames into a 2x2 grid below a dedicated status header."""
    if len(frames) != 4:
        raise ValueError(f"Expected 4 lane frames, got {len(frames)}")

    top_row = np.hstack((frames[0], frames[1]))
    bottom_row = np.hstack((frames[2], frames[3]))
    grid = np.vstack((top_row, bottom_row))

    grid_height = DISPLAY_HEIGHT - HEADER_HEIGHT
    grid = cv2.resize(grid, (DISPLAY_WIDTH, grid_height))

    header = _build_status_header(DISPLAY_WIDTH, HEADER_HEIGHT, status_text)
    return np.vstack((header, grid))


def _build_status_header(width, height, status_text):
    """Build a dedicated top bar so the active signal status never overlaps lane HUDs."""
    header = np.full((height, width, 3), (24, 24, 24), dtype=np.uint8)
    cv2.line(header, (0, height - 1), (width, height - 1), (80, 80, 80), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.75
    thickness = 2
    (text_w, text_h), _ = cv2.getTextSize(status_text, font, font_scale, thickness)

    dot_radius = 8
    dot_gap = 14
    total_w = (dot_radius * 2) + dot_gap + text_w

    start_x = max(16, (width - total_w) // 2)
    center_y = height // 2

    if "(GREEN)" in status_text:
        dot_color = (0, 255, 0)
    elif "(YELLOW)" in status_text:
        dot_color = (0, 255, 255)
    else:
        dot_color = (0, 0, 255)

    cv2.circle(
        header,
        (start_x + dot_radius, center_y),
        dot_radius,
        dot_color,
        -1,
        cv2.LINE_AA,
    )

    text_x = start_x + (dot_radius * 2) + dot_gap
    text_y = (height + text_h) // 2
    cv2.putText(
        header,
        status_text,
        (text_x, text_y),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

    return header