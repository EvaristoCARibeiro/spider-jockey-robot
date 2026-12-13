"""
sign_reader_light.py

sign_reader_v21 with two lighting/background fixes, used by robot_controller_auto.py:

  import sign_reader_light as SR     # same API as sign_reader_v21 (process, BoxTracker, zones_px, ...)

New room (run 20261210_153810): the STRAIGHT sign was never read. The black printed frame WAS found,
but busy dark carpet behind the board touched the frame, so the frame's OUTER outline had 7-10
corners and was rejected ("ring: N vertices"). The INNER outline of the frame (the edge of the white
face) is enclosed by the black frame, so clutter can't touch it: when the outer outline fails the
4-corner test, the inner one is tested instead (4 convex corners, board aspect, size). Everything
else (thickness, content check, classifier, smoothing) is unchanged.

Second fix: each sign crop is white-balanced (brightest 20% = white) before classify_sign, so a
blue/yellow-tinted face still counts as white.

sign_reader_v21.py is not modified: this module patches its find_rings at import.
"""

import cv2
import numpy as np

import sign_reader_v21 as _v21
from sign_reader_v21 import *          # noqa: F401,F403  same public API
from sign_reader_v21 import (CLAHE_CLIP, CLAHE_TILE, RING_ADAPT_BLOCK, RING_ADAPT_C, RING_LOG_MIN_W,
                             RING_POLY_EPS, RING_ASPECT, RING_WIDTH_MIN, RING_HOLE_MIN, RING_THICKNESS,
                             content, content_ok)

INNER_POLY_EPS = 0.04        # the inner outline is clean but slightly rounded: a bit more tolerance
INNER_ASPECT = (1.0, 2.1)    # face (inside the frame) is a little wider than the frame


def _quad(c, eps):
    a = cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True)
    return a if len(a) == 4 and cv2.isContourConvex(a) else None


def find_rings(gray, red, off, FW, ring_mask=None):
    """v21 ring detector + inner-outline fallback when the outer outline has extra corners."""
    ox, oy = off
    clahe = cv2.createCLAHE(CLAHE_CLIP, (CLAHE_TILE, CLAHE_TILE))
    g = cv2.GaussianBlur(clahe.apply(gray), (3, 3), 0)
    th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
                               RING_ADAPT_BLOCK, RING_ADAPT_C)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if ring_mask is not None:
        h, w = th.shape
        ring_mask[oy:oy + h, ox:ox + w] = np.maximum(ring_mask[oy:oy + h, ox:ox + w], th)
    cnts, hier = cv2.findContours(th, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    if hier is None:
        return out
    hier = hier[0]
    for i in np.nonzero((hier[:, 3] == -1) & (hier[:, 2] != -1))[0]:
        c = cnts[i]
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < RING_LOG_MIN_W * FW:
            continue
        j, hole, hole_c = hier[i][2], 0.0, None
        while j != -1:
            a = cv2.contourArea(cnts[j])
            if a > hole:
                hole, hole_c = a, cnts[j]
            j = hier[j][0]
        src = "outer"
        quad = _quad(c, RING_POLY_EPS)
        if quad is None and hole_c is not None and _quad(hole_c, INNER_POLY_EPS) is not None:
            # outer outline polluted by touching clutter: judge the board by its inner outline,
            # and use a frame-sized box around it (frame ~ 8% of the face width on each side)
            hx, hy, hw, hh = cv2.boundingRect(hole_c)
            pad_x, pad_y = int(0.08 * hw), int(0.08 * hh)
            x, y, bw, bh = hx - pad_x, hy - pad_y, hw + 2 * pad_x, hh + 2 * pad_y
            quad, src = True, "inner"
        rx, ry = max(0, x), max(0, y)
        box = (rx + ox, ry + oy, min(gray.shape[1], x + bw) + ox, min(gray.shape[0], y + bh) + oy)
        bb = float(bw * bh)
        aspect = bw / float(bh)
        reason, dark, rd = None, 0.0, 0.0
        if src == "outer":
            thick = (cv2.contourArea(c) - hole) / bb
            if quad is None:
                n = len(cv2.approxPolyDP(c, RING_POLY_EPS * cv2.arcLength(c, True), True))
                reason = f"ring: {n} vertices"
            elif not (RING_ASPECT[0] <= aspect <= RING_ASPECT[1]):
                reason = f"ring: aspect {aspect:.2f}"
            elif bw < RING_WIDTH_MIN * FW:
                reason = "ring: too narrow"
            elif hole / bb < RING_HOLE_MIN:
                reason = f"ring: hole {hole / bb:.2f}"
            elif not (RING_THICKNESS[0] <= thick <= RING_THICKNESS[1]):
                reason = f"ring: thickness {thick:.2f}"
        else:
            if not (INNER_ASPECT[0] <= aspect <= INNER_ASPECT[1]):
                reason = f"ring(inner): aspect {aspect:.2f}"
            elif bw < RING_WIDTH_MIN * FW:
                reason = "ring(inner): too narrow"
        if reason is None:
            hx, hy, hw, hh = cv2.boundingRect(hole_c)
            dark, rd = content(gray[hy:hy + hh, hx:hx + hw], red[hy:hy + hh, hx:hx + hw])
            if not content_ok(dark, rd):
                reason = f"ring: no content d{dark:.2f} r{rd:.2f}"
        tag = "ring" if src == "outer" else "ring(inner)"
        out.append((box, reason is None, reason or f"{tag} d{dark:.2f} r{rd:.2f}", dark, rd))
    return out


WB_TOP_PCT = 80              # white balance: the brightest 20% of the crop is taken as "white"
WB_FACE_PCT = 75             # brightness normalization: this luminance percentile (the face) ...
WB_FACE_LEVEL = 225          # ... is scaled to this level
WB_MAX_GAIN = 2.0


def white_balance(roi_bgr):
    """Scale B, G, R so the brightest part of the crop (the board face) is neutral grey.
    New room: the face was blue-tinted (S ~99 > WHITE_S_MAX 80) and failed the white test."""
    if roi_bgr is None or roi_bgr.size == 0:
        return roi_bgr
    f = roi_bgr.astype(np.float32)
    lum = f.mean(axis=2)
    top = lum >= np.percentile(lum, WB_TOP_PCT)
    ref = f[top].mean(axis=0)                     # mean B, G, R of the bright part
    gain = ref.mean() / np.maximum(ref, 1.0)
    f = f * gain
    # brightness: the board face (bulk of the bright part, p75 of luminance) -> WB_FACE_LEVEL.
    # Stopped close to the STRAIGHT sign (run 20261210_163836) the face was dim grey while a few hot
    # pixels (post, margin) set the white threshold, so only 10% of the crop counted as white.
    face = np.percentile(f.mean(axis=2), WB_FACE_PCT)
    if face > 1.0:
        f = f * min(WB_MAX_GAIN, WB_FACE_LEVEL / face)
    return np.clip(f, 0, 255).astype(np.uint8)


_classify_v21 = _v21.classify_sign


def classify_sign(roi_bgr):
    """v21 classifier on a white-balanced crop."""
    return _classify_v21(white_balance(roi_bgr))


_v21.find_rings = find_rings          # find_sign_box looks it up in sign_reader_v21's globals
_v21.classify_sign = classify_sign    # process() looks it up in sign_reader_v21's globals
