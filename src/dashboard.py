import cv2
import numpy as np

from src.config import DISPLAY_HEIGHT, DISPLAY_WIDTH, HUD_OVERLAY_ALPHA


def build_dashboard(frames, status_text):
    """Arrange 4 lane frames into a 2x2 grid and draw the active signal banner."""
    if len(frames) != 4:
        raise ValueError(f"Expected 4 lane frames, got {len(frames)}")

    top_row = np.hstack((frames[0], frames[1]))
    bottom_row = np.hstack((frames[2], frames[3]))
    grid = np.vstack((top_row, bottom_row))

    if grid.shape[1] != DISPLAY_WIDTH or grid.shape[0] != DISPLAY_HEIGHT:
        grid = cv2.resize(grid, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

    _draw_status_banner(grid, status_text)
    return grid


def _draw_status_banner(canvas, status_text):
    """Draw a centered top banner showing the active lane and countdown."""
    (text_w, text_h), _ = cv2.getTextSize(
        status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2
    )
    banner_width = max(620, text_w + 48)
    banner_height = 46
    x1 = (DISPLAY_WIDTH - banner_width) // 2
    y1 = 12
    x2 = x1 + banner_width
    y2 = y1 + banner_height

    overlay = canvas.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.addWeighted(
        overlay, HUD_OVERLAY_ALPHA, canvas, 1.0 - HUD_OVERLAY_ALPHA, 0, canvas
    )
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), 1)

    text_x = x1 + (banner_width - text_w) // 2
    text_y = y1 + (banner_height + text_h) // 2

    cv2.putText(
        canvas,
        status_text,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )