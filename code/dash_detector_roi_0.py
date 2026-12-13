"""
dash_detector_roi_0.py

Same as dash_detector.py, but the yellow search only looks inside a
triangle/trapezoid in front of the robot (SEARCH_AREA). Glare on the floor
outside the mat is blacked out before the yellow search, so it can't count.
dash_detector.py itself is unchanged; this module wraps it.

Use it in place of dash_detector:  import dash_detector_roi_0 as dash_detector
"""

import cv2
import numpy as np

import dash_detector
from dash_detector import *  # same constants and helpers (CENTER_X, LOOKAHEAD_Y, open_csi_camera, ...)

# Search area corners in 640x480 image pixels (x, y), clockwise from the top.
# Symmetric triangle: apex at the middle of the top edge, sides going straight
# down to the bottom-left and bottom-right corners.
SEARCH_AREA = np.array([
    (320, 0),     # apex: 50% of the top edge
    (640, 480),   # bottom right corner
    (0, 480),     # bottom left corner
], dtype=np.int32)

# Show the search area outline on screen (handy for adjusting SEARCH_AREA)
SHOW_SEARCH_AREA = True


def find_dash_line(frame_bgr):
    """dash_detector.find_dash_line(), looking for yellow only inside SEARCH_AREA."""
    mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [SEARCH_AREA], 255)
    masked = cv2.bitwise_and(frame_bgr, frame_bgr, mask=mask)
    return dash_detector.find_dash_line(masked)


def draw_dash_line(frame, centers, line, offset_px, angle_deg):
    """dash_detector.draw_dash_line(), plus the search area outline in blue."""
    out = dash_detector.draw_dash_line(frame, centers, line, offset_px, angle_deg)
    if SHOW_SEARCH_AREA:
        cv2.polylines(out, [SEARCH_AREA], True, (255, 128, 0), 2)
    return out
