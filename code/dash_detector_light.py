"""
dash_detector_light.py

Lighting-robust version of dash_detector_filtered.find_dash_line (same 4-tuple API).

Problem (new room, run 20261210_153810): under that light the lime grass has hue 34-38, inside the
yellow dash range (dashes ~30-34), so grass patches along the road edges became "dashes" and pulled
the lane line. Hue / R-G ratio overlap there, so color alone can't separate them.

Fix: a lane dash is painted ON the road. Each yellow blob is kept only if the ring around it
(skipping its blurry halo) is mostly road: bluish-grey (hue 80-140) or unsaturated. Grass patches
are surrounded by grass and are dropped before the line fit. The yellow range itself is slightly
wider (H <= YELLOW_H_MAX, V >= YELLOW_V_MIN) so dimmer / greener-looking dashes still pass;
the road check removes what that lets in.

    centers, line, offset_px, angle_deg = find_dash_line(frame)
"""

import math

import cv2
import numpy as np

import dash_detector
import dash_detector_roi_0
import dash_shapes
import location_config as C
from dash_detector_roi_0 import *  # CENTER_X, LOOKAHEAD_Y, SEARCH_AREA, ...

YELLOW_H_MAX = 37        # dash_detector: 35 (new-room dashes reach 34-36)
YELLOW_S_MIN = 35
YELLOW_V_MIN = 150       # dash_detector: 170
ROAD_RING_OUT = 25       # ring around a blob: dilate(OUT) minus dilate(IN), px
ROAD_RING_IN = 9
ROAD_H_LO, ROAD_H_HI = 80, 140
ROAD_S_LOW = 40          # unsaturated also counts as road (grey road under warm light)
ROAD_MIN_FRAC = 0.55     # blob kept if at least this much of its ring is road
MAX_BLOB_AREA = 6000     # px: bigger yellow regions are grass / clutter, never one dash

_last = {"crossroad": [], "outliers": [], "offroad": []}


def last_rejected():
    return _last


def road_fraction(hsv, blob_mask):
    ring = ((cv2.dilate(blob_mask, np.ones((ROAD_RING_OUT, ROAD_RING_OUT), np.uint8)) > 0)
            & (cv2.dilate(blob_mask, np.ones((ROAD_RING_IN, ROAD_RING_IN), np.uint8)) == 0))
    p = hsv[ring]
    if len(p) == 0:
        return 0.0
    road = ((p[:, 0] >= ROAD_H_LO) & (p[:, 0] <= ROAD_H_HI)) | (p[:, 1] < ROAD_S_LOW)
    return float(road.mean())


def find_dash_line_ex(frame_bgr):
    search = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
    cv2.fillPoly(search, [np.asarray(dash_detector_roi_0.SEARCH_AREA, np.int32)], 255)
    search[:int(dash_detector.ROI_TOP * dash_detector.FRAME_H), :] = 0

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((18, YELLOW_S_MIN, YELLOW_V_MIN)), np.array((YELLOW_H_MAX, 255, 255)))
    mask &= search
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    offroad, keep = [], []
    for c in contours:
        a = cv2.contourArea(c)
        if a < dash_detector.MIN_DASH_AREA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if a > MAX_BLOB_AREA:
            offroad.append((x + w // 2, y + h // 2)); continue
        # ring check on a local window (fast)
        pad = ROAD_RING_OUT
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
        blob = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.drawContours(blob, [c - [x0, y0]], -1, 1, -1)
        if road_fraction(hsv[y0:y1, x0:x1], blob) < ROAD_MIN_FRAC:
            offroad.append((x + w // 2, y + h // 2)); continue
        keep.append(c)

    blobs = dash_shapes.classify_contours(keep, dash_detector.MIN_DASH_AREA)
    first = [b for b in blobs if b["kind"] == "center"]
    if len(first) >= 2:
        m0, b0 = np.polyfit([d["cy"] for d in first], [d["cx"] for d in first], 1)
        dash_shapes.rescue_on_line(blobs, (m0, b0), dash_detector.FRAME_H)
    centers = [(int(b["cx"]), int(b["cy"])) for b in blobs if b["kind"] == "center"]
    rejected = {"crossroad": [b for b in blobs if b["kind"] == "crossroad"], "outliers": [], "offroad": offroad}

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
    return find_dash_line_ex(frame_bgr)[:4]


def draw_dash_line(frame, centers, line, offset_px, angle_deg, rejected=None):
    import dash_detector_filtered
    panel = dash_detector_filtered.draw_dash_line(frame, centers, line, offset_px, angle_deg, rejected)
    for x, y in _last.get("offroad", []):
        cv2.drawMarker(panel, (int(x), int(y)), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
    return panel
