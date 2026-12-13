"""
dash_detector_filtered.py

Lane detector that ignores crossroad dashes. Same pipeline and constants as
dash_detector_roi_0 (SEARCH_AREA triangle, ROI_TOP, yellow HSV, 5x5 open,
MIN_DASH_AREA), but each blob is classified by dash_shapes.py and the line
is fitted through center dashes only, with a small outlier refit.

    centers, line, offset_px, angle_deg = find_dash_line(frame)     # same 4-tuple
    rejected = last_rejected()   # {"crossroad": [blob...], "outliers": [(x, y)...]}
    panel = draw_dash_line(frame, centers, line, offset_px, angle_deg)  # also marks rejects
"""

import math

import cv2
import numpy as np

import dash_detector
import dash_detector_roi_0
import dash_shapes
import location_config as C
from dash_detector_roi_0 import *  # same constants and helpers (CENTER_X, LOOKAHEAD_Y, SEARCH_AREA, ...)

_last = {"crossroad": [], "outliers": []}


def last_rejected():
    """Rejected crossroad blobs and refit outliers from the latest find_dash_line call."""
    return _last


def find_dash_line_ex(frame_bgr):
    """(centers, line, offset_px, angle_deg, rejected)."""
    search = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
    cv2.fillPoly(search, [dash_detector_roi_0.SEARCH_AREA], 255)
    frame = cv2.bitwise_and(frame_bgr, frame_bgr, mask=search)
    frame[:int(dash_detector.ROI_TOP * dash_detector.FRAME_H), :] = 0

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(dash_detector.YELLOW_LOW), np.array(dash_detector.YELLOW_HIGH))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    blobs = dash_shapes.classify_contours(contours, dash_detector.MIN_DASH_AREA)
    first = [b for b in blobs if b["kind"] == "center"]
    if len(first) >= 2:
        m0, b0 = np.polyfit([d["cy"] for d in first], [d["cx"] for d in first], 1)
        dash_shapes.rescue_on_line(blobs, (m0, b0), dash_detector.FRAME_H)
    # integer centroids, exactly as dash_detector does
    centers = [(int(b["cx"]), int(b["cy"])) for b in blobs if b["kind"] == "center"]
    rejected = {"crossroad": [b for b in blobs if b["kind"] == "crossroad"], "outliers": []}

    line = None
    if len(centers) >= 2:
        m, b = np.polyfit([p[1] for p in centers], [p[0] for p in centers], 1)
        for _ in range(C.OUTLIER_MAX_DROPS):
            if len(centers) <= C.OUTLIER_KEEP_MIN:
                break
            res = [abs(x - (m * y + b)) for x, y in centers]
            i = int(np.argmax(res))
            if res[i] <= C.OUTLIER_PX:
                break
            rejected["outliers"].append(centers.pop(i))
            m, b = np.polyfit([p[1] for p in centers], [p[0] for p in centers], 1)
        line = (float(m), float(b))

    global _last
    _last = rejected
    if line is not None:
        m, b = line
        return centers, line, (m * LOOKAHEAD_Y + b) - CENTER_X, math.degrees(math.atan(m)), rejected
    if len(centers) == 1:
        return centers, None, centers[0][0] - CENTER_X, None, rejected
    return [], None, None, None, rejected


def find_dash_line(frame_bgr):
    """Drop-in for dash_detector_roi_0.find_dash_line: (centers, line, offset_px, angle_deg)."""
    return find_dash_line_ex(frame_bgr)[:4]


def _x(img, x, y, r, color, th=2):
    cv2.line(img, (x - r, y - r), (x + r, y + r), color, th, cv2.LINE_AA)
    cv2.line(img, (x - r, y + r), (x + r, y - r), color, th, cv2.LINE_AA)


def draw_dash_line(frame, centers, line, offset_px, angle_deg, rejected=None):
    """dash_detector_roi_0.draw_dash_line + orange box/X on crossroad dashes, red X on outliers."""
    out = dash_detector_roi_0.draw_dash_line(frame, centers, line, offset_px, angle_deg)
    rejected = _last if rejected is None else rejected
    for b in rejected["crossroad"]:
        x, y, w, h = b["box"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 140, 255), 2)
        _x(out, int(b["cx"]), int(b["cy"]), 5, (0, 140, 255), 1)
    for (x, y) in rejected["outliers"]:
        _x(out, x, y, 8, (0, 0, 255), 2)
    return out
