#!/usr/bin/env python3
"""Sign Reader v2.1: ring (black printed frame) detection, lighting robustness,
search zone + trigger distance, and diagnostics.

New file; sign_reader.py and sign_reader_v2.py are left unchanged. This file holds
its own copy of classify_sign with the v2.1 threshold changes. Audio (Speaker) and
the 5-of-7 Smoother are imported unchanged.

Usage:
    python3 sign_reader_v21.py                         # Pi Camera 3
    python3 sign_reader_v21.py --sign-side both --ev 0.5 --ae-metering centre
    python3 sign_reader_v21.py --image f.png --explain # every candidate + final box/label
Keys: q/Esc quit, d debug, s snap, p pause, m mute, t speaker test, r reset tracker,
      arrows move the search zone, [ ] shrink/grow it, w print SEARCH_ZONE.
"""
import argparse
import os
import time
from collections import namedtuple

import cv2
import numpy as np

from sign_reader import COLORS, SIGNS, VOTE_N, Result, Smoother, _fit
from sign_reader_v2 import Speaker, iou

# ============================== CONFIG ==============================
CAM_W, CAM_H = 640, 480
WIN_W, WIN_H = 800, 480
WIN_NAME = "Sign Reader v2.1"

# ---- Camera (C2)
EV = 0.5                    # picamera2 ExposureValue; + brightens a board darkened by a bright floor
AE_METERING = "centre"      # AeMeteringMode: centre | spot | matrix

# ---- Search zone (C3), frame fractions (x0, y0, x1, y1) for the LEFT side
SEARCH_ZONE = (0.05, 0.15, 0.60, 0.65)
SIGN_SIDE = "left"          # left | right (zone mirrored) | both
TRIGGER_WIDTH = 0.11        # raw label forced to NONE until the drawn box is this wide (of frame)
ZONE_CENTER_BONUS = 0.2     # score bonus for a center at the middle of the zone (falls to 0 at the edge)
ZONE_MARGIN = 0.20          # NOT IN SPEC: search the zone grown by this (of frame w/h) per side, so a
                            # close board that sticks out of the zone is not cut; the center rule still applies
TRACK_GROW = 0.30           # when locked, also search the previous box grown by this (track may leave zone)

# ---- White face (C2)
WHITE_REL = 0.65            # white = V > WHITE_REL * pXX(V of the region) ...
WHITE_PCT = 99.5            # NOT IN SPEC (was p95): a far board is under 5% of the region, so p95
                            # fell on the background; specular pixels are excluded from the percentile
WHITE_S_MAX = 80            # ... and S < this
SPEC_V_MIN, SPEC_S_MAX = 245, 30   # specular (V > 245 and S < 30) removed from the white mask
WHITE_KERNEL = 3            # open/close kernel for the white mask (was 5)

# ---- Red (C2): dark maroon hexagon
RED_H_LO, RED_H_HI = 10, 170
RED_S_MIN, RED_V_MIN = 110, 45

# ---- Face candidates
FIND_SCALE = 1.0            # finder runs at full resolution inside the zone
BOARD_AREA_MIN, BOARD_AREA_MAX = 0.007, 0.60  # of the full frame. NOT IN SPEC: 0.007 (spec 0.01); at
                                              # 12.5% width only the inner face (~0.9%) survives the mask
BOARD_FILL_MIN = 0.75
BOARD_ASPECT_MIN, BOARD_ASPECT_MAX = 0.6, 1.6
BOARD_WIDTH_MIN = 0.09      # of frame width; tracker can lock from here
TINY_AREA = 0.005           # shapes below this are listed as "tiny" (top TINY_LOG_MAX only)
TINY_LOG_MAX = 5

# ---- Content check (Otsu only, CONTENT_DARK_GRAY_MAX removed)
CONTENT_DARK_MIN, CONTENT_DARK_MAX = 0.03, 0.45
CONTENT_RED_MIN = 0.10
CONTENT_MIN_CONTRAST = 40   # NOT IN SPEC: Otsu's dark and bright class means must differ by this
                            # many gray levels, else a blank white patch splits its noise in half

# ---- Ring detector (C1)
CLAHE_CLIP, CLAHE_TILE = 2.0, 4
RING_ADAPT_BLOCK, RING_ADAPT_C = 31, 10
RING_POLY_EPS = 0.02        # approxPolyDP epsilon, fraction of perimeter; need 4 vertices
RING_ASPECT = (1.0, 1.9)
RING_WIDTH_MIN = 0.09       # of frame width
RING_HOLE_MIN = 0.40        # hole area / bbox area
RING_THICKNESS = (0.02, 0.20)  # ring pixels / bbox area
RING_LOG_MIN_W = 0.04       # rejected rings narrower than this are not listed
RING_EXPECT_ASPECT = 1.43   # printed frame aspect, for squareness score
REFINE_GROW = 0.10          # coarse box grown by this before searching a ring inside it
REFINE_COVER = 0.50         # ring must cover this much of the coarse box
MERGE_COVER = 0.50          # coarse box dropped when a ring covers this much of it
RING_NEST_MIN = 0.30        # an outer ring is dropped when a valid ring inside it covers this much of it
                            # (removes the dark halo the adaptive threshold draws around a bright board)
SOURCE_BONUS = {"ring": 0.3, "face": 0.1, "red": 0.0}

# ---- Stop fallback
STOP_FALLBACK_AREA_MIN = 0.004
STOP_FALLBACK_GROW = 0.25
STOP_SOLIDITY_MIN = 0.90
STOP_ASPECT = (1.0, 1.8)
STOP_POLY_EPS = 0.025
STOP_VERTS = (5, 8)

# ---- Score
SCORE_W = dict(size=1.0, square=0.5, content=1.0, continuity=1.5)
SIZE_CAP, CONTENT_TARGET = 0.40, 0.10

# ---- Crop
CROP_PAD_RING = 0.03        # ring box grown 3% per side so the frame stays inside the crop
CROP_PAD_COARSE = 0.05
CROP_LONG_SIDE = 300
CROP_MIN_SIDE = 40

# ---- Tracker
CAND_CONFIRM_FRAMES, CAND_IOU, LOCK_IOU = 3, 0.5, 0.3
JUMP_CONFIRM_FRAMES, NEW_BOARD_IOU = 3, 0.1
EMA_ALPHA = 0.5
COAST_SEC = 0.5

# ---- classify_sign (copy of v1 with v2.1 changes)
CLS_WHITE_FRAC_MIN = 0.25   # Step 0 presence gate (unchanged)
CLS_STOP_AREA_MIN = 0.08
CLS_DARK_FRAC = (0.03, 0.45)
CLS_FRAME_SPAN_MIN = 0.5
CLS_ARROW_AREA = (0.04, 0.40)  # was (0.04, 0.30)
CLS_AXIS_H_MIN, CLS_AXIS_V_MAX = 1.3, 0.95
CLS_END_FRAC, CLS_TIP_RATIO_MIN = 0.10, 1.5

SNAP_DIR = "./snaps"
# ====================================================================

Candidate = namedtuple("Candidate", "box score reason ok source in_zone")


# ---------------------------- helpers ----------------------------
def _area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a, b):
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def _grow(b, f, W, H):
    gx, gy = (b[2] - b[0]) * f, (b[3] - b[1]) * f
    return (int(max(0, b[0] - gx)), int(max(0, b[1] - gy)), int(min(W, b[2] + gx)), int(min(H, b[3] + gy)))


def zones_px(zone, side, W, H):
    x0, y0, x1, y1 = zone
    zs = []
    if side in ("left", "both"):
        zs.append((x0, y0, x1, y1))
    if side in ("right", "both"):
        zs.append((1 - x1, y0, 1 - x0, y1))
    return [(int(a * W), int(b * H), int(c * W), int(d * H)) for a, b, c, d in zs]


def v_percentile(V, keep=None, pct=None):
    """Fast percentile of a uint8 channel (histogram), optionally over a boolean mask."""
    pct = WHITE_PCT if pct is None else pct
    m = None if keep is None else keep.astype(np.uint8)
    hist = cv2.calcHist([V], [0], m, [256], [0, 256]).ravel()
    tot = hist.sum()
    if tot <= 0:
        return 255.0
    return float(np.searchsorted(np.cumsum(hist), tot * pct / 100.0))


def white_mask(hsv):
    """Relative white test: V > WHITE_REL * p95(V), S < WHITE_S_MAX, specular removed."""
    _, S, V = cv2.split(hsv)
    spec = (V > SPEC_V_MIN) & (S < SPEC_S_MAX)
    thr = WHITE_REL * v_percentile(V, ~spec)
    m = ((V > thr) & (S < WHITE_S_MAX) & ~spec).astype(np.uint8) * 255
    k = np.ones((WHITE_KERNEL, WHITE_KERNEL), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def red_mask(hsv):
    H, S, V = cv2.split(hsv)
    m = (((H <= RED_H_LO) | (H >= RED_H_HI)) & (S >= RED_S_MIN) & (V >= RED_V_MIN)).astype(np.uint8) * 255
    k = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def content(gray, red):
    """(dark fraction, red fraction) of a region. Otsu dark only counts with enough contrast."""
    if gray.size < 25:
        return 0.0, 0.0
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lo, hi = g[g <= t], g[g > t]
    dark = 0.0
    if lo.size and hi.size and hi.mean() - lo.mean() >= CONTENT_MIN_CONTRAST:
        dark = lo.size / float(g.size)
    return dark, np.count_nonzero(red) / float(red.size)


def content_ok(dark, rd):
    return CONTENT_DARK_MIN <= dark <= CONTENT_DARK_MAX or rd >= CONTENT_RED_MIN


def find_rings(gray, red, off, FW, ring_mask=None):
    """Ring (black printed frame) detector on one region. Returns [(box_full, ok, reason, dark, red)]."""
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
        pts = cv2.boxPoints(cv2.minAreaRect(c))
        rx, ry, rw, rh = cv2.boundingRect(pts.astype(np.int32))
        box = (max(0, rx) + ox, max(0, ry) + oy, min(gray.shape[1], rx + rw) + ox, min(gray.shape[0], ry + rh) + oy)
        j, hole = hier[i][2], 0.0
        hole_c = None
        while j != -1:
            a = cv2.contourArea(cnts[j])
            if a > hole:
                hole, hole_c = a, cnts[j]
            j = hier[j][0]
        approx = cv2.approxPolyDP(c, RING_POLY_EPS * cv2.arcLength(c, True), True)
        bb = float(bw * bh)
        aspect = bw / float(bh)
        thick = (cv2.contourArea(c) - hole) / bb
        reason, dark, rd = None, 0.0, 0.0
        if len(approx) != 4:
            reason = f"ring: {len(approx)} vertices"
        elif not cv2.isContourConvex(approx):
            reason = "ring: not convex"
        elif not (RING_ASPECT[0] <= aspect <= RING_ASPECT[1]):
            reason = f"ring: aspect {aspect:.2f}"
        elif bw < RING_WIDTH_MIN * FW:
            reason = "ring: too narrow"
        elif hole / bb < RING_HOLE_MIN:
            reason = f"ring: hole {hole / bb:.2f}"
        elif not (RING_THICKNESS[0] <= thick <= RING_THICKNESS[1]):
            reason = f"ring: thickness {thick:.2f}"
        else:
            hx, hy, hw, hh = cv2.boundingRect(hole_c)
            dark, rd = content(gray[hy:hy + hh, hx:hx + hw], red[hy:hy + hh, hx:hx + hw])
            if not content_ok(dark, rd):
                reason = f"ring: no content d{dark:.2f} r{rd:.2f}"
        out.append((box, reason is None, reason or f"ring d{dark:.2f} r{rd:.2f}", dark, rd))
    return out


# ---------------------------- finder ----------------------------
def find_sign_box(frame_bgr, zones, prev_box=None, masks=None):
    """Pure. zones: list of pixel boxes. Returns candidates: accepted (best first), then rejected.
    prev_box adds a continuity bonus and an extra search region so a locked track may leave the zone.
    If masks is a dict, full-frame white/ring/red debug masks are put in it."""
    if frame_bgr is None or frame_bgr.ndim != 3 or min(frame_bgr.shape[:2]) < 20:
        return []
    FH, FW = frame_bgr.shape[:2]
    FA = float(FW * FH)
    if masks is not None:
        for k in ("white", "ring", "red"):
            masks[k] = np.zeros((FH, FW), np.uint8)
    ring_mask = masks["ring"] if masks is not None else None

    def in_zone(b):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        return any(z[0] <= cx <= z[2] and z[1] <= cy <= z[3] for z in zones)

    def score(b, src, dark, rd):
        bw, bh = b[2] - b[0], b[3] - b[1]
        aspect = bw / float(max(bh, 1))
        expect = RING_EXPECT_ASPECT if src == "ring" else 1.0
        sc = SCORE_W["size"] * min(bw / float(FW), SIZE_CAP) / SIZE_CAP
        sc += SCORE_W["square"] * max(0.0, 1.0 - abs(np.log(aspect / expect)) / np.log(1.6))
        sc += SCORE_W["content"] * min(max(dark, rd) / CONTENT_TARGET, 1.0)
        sc += SCORE_W["continuity"] * iou(b, prev_box)
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        best = 0.0
        for z in zones:
            dx = abs(cx - (z[0] + z[2]) / 2) / max((z[2] - z[0]) / 2, 1)
            dy = abs(cy - (z[1] + z[3]) / 2) / max((z[3] - z[1]) / 2, 1)
            best = max(best, 1.0 - min(1.0, max(dx, dy)))
        return sc + ZONE_CENTER_BONUS * best + SOURCE_BONUS[src]

    mx, my = int(ZONE_MARGIN * FW), int(ZONE_MARGIN * FH)
    regions = [(max(0, z[0] - mx), max(0, z[1] - my), min(FW, z[2] + mx), min(FH, z[3] + my)) for z in zones]
    if prev_box is not None:
        regions.append(_grow(prev_box, TRACK_GROW, FW, FH))

    good, bad = [], []
    gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    hsv_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    red_full = red_mask(hsv_full)
    if masks is not None:
        masks["red"] = red_full

    for (zx0, zy0, zx1, zy1) in regions:
        if zx1 - zx0 < 20 or zy1 - zy0 < 20:
            continue
        hsv, gray = hsv_full[zy0:zy1, zx0:zx1], gray_full[zy0:zy1, zx0:zx1]
        red = red_full[zy0:zy1, zx0:zx1]
        white = white_mask(hsv)
        if masks is not None:
            masks["white"][zy0:zy1, zx0:zx1] = np.maximum(masks["white"][zy0:zy1, zx0:zx1], white)
        zbox = (zx0, zy0, zx1, zy1)

        # --- ring candidates
        rings = find_rings(gray, red, (zx0, zy0), FW, ring_mask)
        if not any(r[1] for r in rings):
            bad.append(Candidate(zbox, 0.0, "no ring in region", False, "ring", False))
        for box, ok, reason, dark, rd in rings:
            if ok:
                good.append(Candidate(box, score(box, "ring", dark, rd), reason, True, "ring", in_zone(box)))
            else:
                bad.append(Candidate(box, 0.0, reason, False, "ring", in_zone(box)))

        # --- face candidates
        if not np.count_nonzero(white):
            bad.append(Candidate(zbox, 0.0, "white mask empty", False, "face", False))
        cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tiny = []
        for c in cnts:
            area = cv2.contourArea(c)
            x, y, bw, bh = cv2.boundingRect(c)
            box = (x + zx0, y + zy0, x + bw + zx0, y + bh + zy0)
            if area < TINY_AREA * FA:
                tiny.append((area, box))
                continue
            (_, (rw, rh), _) = cv2.minAreaRect(c)
            fill = area / max(rw * rh, 1.0)
            aspect = bw / float(bh)
            reason = None
            if area < BOARD_AREA_MIN * FA:
                reason = "face: too small"
            elif area > BOARD_AREA_MAX * FA:
                reason = "face: too big"
            elif bw < BOARD_WIDTH_MIN * FW:
                reason = "face: too narrow"
            elif fill < BOARD_FILL_MIN:
                reason = f"face: fill {fill:.2f}"
            elif not (BOARD_ASPECT_MIN <= aspect <= BOARD_ASPECT_MAX):
                reason = f"face: aspect {aspect:.2f}"
            if reason is None:
                dark, rd = content(gray[y:y + bh, x:x + bw], red[y:y + bh, x:x + bw])
                if content_ok(dark, rd):
                    good.append(Candidate(box, score(box, "face", dark, rd), f"face d{dark:.2f} r{rd:.2f}",
                                          True, "face", in_zone(box)))
                    continue
                reason = f"face: no content d{dark:.2f} r{rd:.2f}"
            bad.append(Candidate(box, 0.0, reason, False, "face", in_zone(box)))
        for area, box in sorted(tiny, reverse=True)[:TINY_LOG_MAX]:
            bad.append(Candidate(box, 0.0, f"face: tiny {area / FA * 100:.2f}%", False, "face", in_zone(box)))

        # --- red hexagon fallback
        cnts, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < STOP_FALLBACK_AREA_MIN * FA:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1.0)
            aspect = bw / float(bh)
            verts = len(cv2.approxPolyDP(c, STOP_POLY_EPS * cv2.arcLength(c, True), True))
            box = _grow((x + zx0, y + zy0, x + bw + zx0, y + bh + zy0), STOP_FALLBACK_GROW, FW, FH)
            if (solidity >= STOP_SOLIDITY_MIN and STOP_ASPECT[0] <= aspect <= STOP_ASPECT[1]
                    and STOP_VERTS[0] <= verts <= STOP_VERTS[1]):
                good.append(Candidate(box, score(box, "red", 0.0, 0.3), "red hexagon", True, "red", in_zone(box)))
            else:
                bad.append(Candidate(box, 0.0, f"red: sol {solidity:.2f} asp {aspect:.2f} v{verts}",
                                     False, "red", in_zone(box)))

    # --- refinement: search a ring inside each coarse candidate
    for c in [c for c in good if c.source != "ring"]:
        if any(r.source == "ring" and _inter(r.box, c.box) >= MERGE_COVER * _area(c.box) for r in good):
            continue                              # already covered by a ring, no need to refine
        rb = _grow(c.box, REFINE_GROW, FW, FH)
        rings = find_rings(gray_full[rb[1]:rb[3], rb[0]:rb[2]], red_full[rb[1]:rb[3], rb[0]:rb[2]],
                           (rb[0], rb[1]), FW, ring_mask)
        rings = [r for r in rings if r[1] and _inter(r[0], c.box) >= REFINE_COVER * _area(c.box)]
        if rings:
            box, _, reason, dark, rd = max(rings, key=lambda r: _area(r[0]))
            good.append(Candidate(box, score(box, "ring", dark, rd), reason + " refined", True, "ring", in_zone(box)))

    # --- dedup rings, drop outer rings that contain an inner valid ring (dark halo around the board)
    rings = sorted([c for c in good if c.source == "ring"], key=lambda c: c.score, reverse=True)
    kept = []
    for c in rings:
        if any(iou(c.box, k.box) > 0.7 for k in kept):
            continue
        kept.append(c)
    final_rings = []
    for c in kept:
        inner = [k for k in kept if k is not c and _inter(k.box, c.box) >= 0.9 * _area(k.box)
                 and _area(k.box) >= RING_NEST_MIN * _area(c.box)]
        if inner:
            bad.append(c._replace(ok=False, score=0.0, reason="ring: contains inner ring"))
        else:
            final_rings.append(c)

    # --- merge: drop coarse candidates covered by a ring
    final = list(final_rings)
    for c in good:
        if c.source == "ring":
            continue
        if any(_inter(r.box, c.box) >= MERGE_COVER * _area(c.box) for r in final_rings):
            bad.append(c._replace(ok=False, score=0.0, reason=f"{c.source}: merged into ring"))
            continue
        if any(iou(c.box, k.box) > 0.7 for k in final if k.source == c.source):
            continue
        final.append(c)
    final.sort(key=lambda c: c.score, reverse=True)
    return final + bad


def crop_for_classifier(frame_bgr, box, exact):
    """Pure. Ring box padded CROP_PAD_RING, coarse box CROP_PAD_COARSE; long side -> CROP_LONG_SIDE."""
    if box is None:
        return None
    FH, FW = frame_bgr.shape[:2]
    x0, y0, x1, y1 = _grow(box, CROP_PAD_RING if exact else CROP_PAD_COARSE, FW, FH)
    if x1 - x0 < CROP_MIN_SIDE or y1 - y0 < CROP_MIN_SIDE:
        return None
    crop = frame_bgr[y0:y1, x0:x1]
    s = CROP_LONG_SIDE / float(max(crop.shape[:2]))
    return cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


# ---------------------------- classifier ----------------------------
def classify_sign(roi_bgr):
    """Pure. v1 classifier with v2.1 changes: relative white test, dark-red mask, CLAHE before
    Otsu, arrow area up to 40%."""
    if roi_bgr is None or roi_bgr.ndim != 3 or roi_bgr.shape[0] < 10 or roi_bgr.shape[1] < 10:
        return Result("NONE", 0.0, {})
    h, w = roi_bgr.shape[:2]
    roi_area = float(h * w)
    z = np.zeros((h, w), np.uint8)
    dbg = {"red": z, "dark": z, "arrow": z}

    # Step 0: presence gate (relative white)
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    _, S, V = cv2.split(hsv)
    spec = (V > SPEC_V_MIN) & (S < SPEC_S_MAX)
    white = (V > WHITE_REL * v_percentile(V, ~spec)) & (S < WHITE_S_MAX)
    red = red_mask(hsv)
    dbg["red"] = red
    board_frac = (np.count_nonzero(white) + np.count_nonzero(red)) / roi_area
    if np.count_nonzero(white) / roi_area < CLS_WHITE_FRAC_MIN and board_frac < CLS_WHITE_FRAC_MIN + 0.1:
        return Result("NONE", 0.0, dbg)

    # Step 1: STOP
    cnts, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area >= CLS_STOP_AREA_MIN * roi_area:
            solidity = area / (cv2.contourArea(cv2.convexHull(c)) or 1.0)
            _, _, bw, bh = cv2.boundingRect(c)
            aspect = bw / float(bh)
            verts = len(cv2.approxPolyDP(c, STOP_POLY_EPS * cv2.arcLength(c, True), True))
            if (solidity >= STOP_SOLIDITY_MIN and STOP_ASPECT[0] <= aspect <= STOP_ASPECT[1]
                    and STOP_VERTS[0] <= verts <= STOP_VERTS[1]):
                conf = min(1.0, (area / roi_area) / 0.20) * 0.5 + min(1.0, (solidity - 0.85) / 0.13) * 0.5
                return Result("STOP", float(np.clip(conf, 0, 1)), dbg)

    # Step 2: arrow extraction (CLAHE before Otsu)
    clahe = cv2.createCLAHE(CLAHE_CLIP, (CLAHE_TILE, CLAHE_TILE))
    gray = cv2.GaussianBlur(clahe.apply(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)), (5, 5), 0)
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dbg["dark"] = dark
    dark_frac = np.count_nonzero(dark) / roi_area
    if not (CLS_DARK_FRAC[0] <= dark_frac <= CLS_DARK_FRAC[1]):
        return Result("NONE", 0.0, dbg)
    cnts, hier = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return Result("NONE", 0.0, dbg)
    hier = hier[0]
    outer = [i for i in range(len(cnts)) if hier[i][3] == -1]
    rects = {i: cv2.boundingRect(cnts[i]) for i in outer}

    def touches_edge(i):
        x, y, bw, bh = rects[i]
        return x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1

    frame_i = None
    by_area = sorted(outer, key=lambda i: cv2.contourArea(cnts[i]), reverse=True)
    for want_edge in (False, True):
        for i in by_area:
            x, y, bw, bh = rects[i]
            if (touches_edge(i) == want_edge and hier[i][2] != -1
                    and bw >= CLS_FRAME_SPAN_MIN * w and bh >= CLS_FRAME_SPAN_MIN * h):
                frame_i = i
                break
        if frame_i is not None:
            break

    def area_ok(i):
        return CLS_ARROW_AREA[0] * roi_area <= cv2.contourArea(cnts[i]) <= CLS_ARROW_AREA[1] * roi_area

    cands = []
    if frame_i is not None:
        fx, fy, fw, fh = rects[frame_i]
        for i in outer:
            if i == frame_i or not area_ok(i):
                continue
            x, y, bw, bh = rects[i]
            if x > fx and y > fy and x + bw < fx + fw and y + bh < fy + fh:
                cands.append(i)
    if not cands:
        cands = [i for i in outer if not touches_edge(i) and area_ok(i)]
    if not cands:
        return Result("NONE", 0.0, dbg)
    ai = max(cands, key=lambda i: cv2.contourArea(cnts[i]))
    arrow_full = np.zeros((h, w), np.uint8)
    cv2.drawContours(arrow_full, cnts, ai, 255, -1)
    dbg["arrow"] = arrow_full
    x, y, bw, bh = rects[ai]
    m = arrow_full[y:y + bh, x:x + bw] > 0

    # Step 3: axis
    aspect = bw / float(bh)
    if aspect > CLS_AXIS_H_MIN:
        prof, horizontal = m.sum(axis=0).astype(float), True
    elif aspect < CLS_AXIS_V_MAX:
        prof, horizontal = m.sum(axis=1).astype(float), False
    else:
        return Result("UNKNOWN", 0.0, dbg)

    # Step 4: tip
    n = max(1, int(round(len(prof) * CLS_END_FRAC)))
    start, end = prof[:n].mean(), prof[-n:].mean()
    ratio = max(start, end) / max(min(start, end), 1.0)
    if ratio < CLS_TIP_RATIO_MIN:
        return Result("UNKNOWN", 0.0, dbg)
    tip_at_start = start < end
    if horizontal:
        label = "LEFT" if tip_at_start else "RIGHT"
    elif tip_at_start:
        label = "STRAIGHT"
    else:
        return Result("UNKNOWN", 0.0, dbg)
    conf = float(np.clip((ratio - 1.0) / 2.0, 0.0, 1.0)) * 0.6 + 0.4
    mo = cv2.moments(m.astype(np.uint8), binaryImage=True)
    if mo["m00"] > 0:
        cpos = (mo["m10"] if horizontal else mo["m01"]) / mo["m00"]
        offset = cpos - ((bw if horizontal else bh) - 1) / 2.0
        if offset != 0 and (offset < 0) != tip_at_start:
            conf *= 0.5
    return Result(label, conf, dbg)


# ---------------------------- tracker ----------------------------
class BoxTracker:
    SEARCHING, CANDIDATE, LOCKED = "SEARCHING", "CANDIDATE", "LOCKED"

    def __init__(self):
        self.reset()

    def reset(self):
        self.state, self.box, self.count, self.exact = self.SEARCHING, None, 0, False
        self.jump_box, self.jump_count, self.last_seen = None, 0, 0.0

    @property
    def int_box(self):
        return None if self.box is None else tuple(int(round(v)) for v in self.box)

    def update(self, cands, now):
        """cands: accepted candidates, best first. New locks need the center in the zone.
        Returns True if the vote buffer should be reset."""
        reset_votes = False
        if self.state != self.LOCKED:
            cands = [c for c in cands if c.in_zone]
        if self.state == self.SEARCHING:
            if cands:
                self.state, self.box, self.count, self.exact = self.CANDIDATE, cands[0].box, 1, cands[0].source == "ring"
        elif self.state == self.CANDIDATE:
            if not cands:
                self.reset()
            else:
                m = next((c for c in cands if iou(c.box, self.box) >= CAND_IOU), None) or cands[0]
                self.count = self.count + 1 if iou(m.box, self.box) >= CAND_IOU else 1
                self.box, self.exact = m.box, m.source == "ring"
                if self.count >= CAND_CONFIRM_FRAMES:
                    self.state, self.last_seen = self.LOCKED, now
                    self.box = tuple(float(v) for v in self.box)
                    reset_votes = True
        else:
            m = next((c for c in cands if iou(c.box, self.box) >= LOCK_IOU), None)
            if m:
                a = EMA_ALPHA
                if (m.source == "ring") != self.exact:   # switching ring <-> coarse: snap, don't blend
                    self.box = tuple(float(v) for v in m.box)
                else:
                    self.box = tuple(a * n + (1 - a) * o for n, o in zip(m.box, self.box))
                self.exact = m.source == "ring"
                self.last_seen, self.jump_box, self.jump_count = now, None, 0
            elif cands:
                top = cands[0]
                self.jump_count = self.jump_count + 1 if (self.jump_box is not None and
                                                          iou(top.box, self.jump_box) >= CAND_IOU) else 1
                self.jump_box = top.box
                if self.jump_count >= JUMP_CONFIRM_FRAMES:
                    reset_votes = iou(top.box, self.box) < NEW_BOARD_IOU
                    self.box, self.exact = tuple(float(v) for v in top.box), top.source == "ring"
                    self.last_seen, self.jump_box, self.jump_count = now, None, 0
            if now - self.last_seen > COAST_SEC:
                self.reset()
        return reset_votes


def process(frame, tracker, zones, now, masks=None):
    """One pipeline step. Returns (cands, crop, result, triggered)."""
    cands = find_sign_box(frame, zones, tracker.int_box if tracker.state == "LOCKED" else None, masks)
    reset = tracker.update([c for c in cands if c.ok], now)
    crop, result, triggered = None, Result("NONE", 0.0, {}), False
    if tracker.state == BoxTracker.LOCKED:
        b = tracker.int_box
        triggered = (b[2] - b[0]) >= TRIGGER_WIDTH * frame.shape[1]
        crop = crop_for_classifier(frame, b, tracker.exact)
        if crop is not None:
            result = classify_sign(crop)
        if not triggered:
            result = Result("NONE", 0.0, result.debug)
    return cands, crop, result, triggered, reset


# ---------------------------- display ----------------------------
def _dashed_rect(img, b, col, t=1, dash=8):
    x0, y0, x1, y1 = b
    for (a, bb) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        n = max(1, int(np.hypot(bb[0] - a[0], bb[1] - a[1]) // dash))
        for k in range(0, n, 2):
            p = (int(a[0] + (bb[0] - a[0]) * k / n), int(a[1] + (bb[1] - a[1]) * k / n))
            q = (int(a[0] + (bb[0] - a[0]) * min(k + 1, n) / n), int(a[1] + (bb[1] - a[1]) * min(k + 1, n) / n))
            cv2.line(img, p, q, col, t)


def draw_overlay(frame, tracker, zones, result, stable, fps, debug, votes, speaker, cands, masks,
                 triggered, paused):
    BAR = 80
    canvas = np.zeros((WIN_H, WIN_W, 3), np.uint8)
    cv2.putText(canvas, stable, (15, 62), cv2.FONT_HERSHEY_SIMPLEX, 2.2, COLORS.get(stable, (255,) * 3), 5, cv2.LINE_AA)
    s1 = f"{fps:4.1f} fps | {tracker.state} | raw {result.label} {result.confidence:.2f} | votes {votes}/{VOTE_N}"
    s2 = f"audio: {speaker.backend}" + (" | muted" if speaker.muted else "") + \
         ("" if triggered or tracker.state != "LOCKED" else " | too far") + (" | PAUSED" if paused else "")
    cv2.putText(canvas, s1, (370, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230,) * 3, 1, cv2.LINE_AA)
    cv2.putText(canvas, s2, (370, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230,) * 3, 1, cv2.LINE_AA)
    cv2.putText(canvas, "q d s p m t r  arrows [ ] w: zone", (370, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130,) * 3, 1)
    cv2.putText(canvas, "sign detection", (650, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230,) * 3, 1, cv2.LINE_AA)

    view = frame.copy()
    for z in zones:
        _dashed_rect(view, z, (255, 255, 0), 1)
    if debug:
        for c in cands:
            col = {"ring": (255, 0, 255), "face": (255, 160, 0), "red": (0, 128, 255)}[c.source] if c.ok else (0, 0, 200)
            cv2.rectangle(view, c.box[:2], c.box[2:], col, 1)
            txt = f"{c.source} {c.score:.2f}" if c.ok else c.reason
            cv2.putText(view, txt, (c.box[0] + 2, max(12, c.box[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
    b = tracker.int_box
    if b is not None:
        if tracker.state == BoxTracker.LOCKED:
            col, name = ((0, 255, 0) if stable in SIGNS else (0, 255, 255)), stable
        else:
            col, name = (0, 255, 255), "?"
        if tracker.exact:
            cv2.rectangle(view, b[:2], b[2:], col, 2)
        else:
            _dashed_rect(view, b, (0, 165, 255), 2)
        cv2.putText(view, name, (b[0] + 4, max(24, b[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)

    area_h = WIN_H - BAR
    if debug:
        cam_w = WIN_W - 200
        canvas[BAR:, :cam_w] = _fit(view, cam_w, area_h)
        tiles = [("white", masks.get("white")), ("ring", masks.get("ring")), ("red", masks.get("red")),
                 ("arrow", result.debug.get("arrow"))]
        ph = area_h // len(tiles)
        for k, (name, img) in enumerate(tiles):
            tile = _fit(img if img is not None else np.zeros((10, 10), np.uint8), 200, ph)
            cv2.putText(tile, name, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            canvas[BAR + k * ph:BAR + (k + 1) * ph, cam_w:] = tile
    else:
        canvas[BAR:] = _fit(view, WIN_W, area_h)
    return canvas


def save_snap(frame, crop, tracker, result, stable, snap_dir=SNAP_DIR):
    os.makedirs(snap_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    base = os.path.join(snap_dir, f"{ts}_{result.label}")
    cv2.imwrite(base + "_frame.png", frame)
    if crop is not None:
        cv2.imwrite(base + "_crop.png", crop)
    with open(base + ".txt", "w") as fh:
        fh.write(f"box {tracker.int_box}\nexact {tracker.exact}\nstate {tracker.state}\n"
                 f"raw {result.label} {result.confidence:.2f}\nstable {stable}\n")
    return base


# ---------------------------- camera ----------------------------
class Camera:
    def __init__(self, args):
        self.kind = "webcam" if args.webcam is not None else "picam"
        if self.kind == "webcam":
            self.cam = cv2.VideoCapture(args.webcam)
            self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            return
        from picamera2 import Picamera2
        from libcamera import controls
        modes = {"centre": controls.AeMeteringModeEnum.CentreWeighted,
                 "spot": controls.AeMeteringModeEnum.Spot, "matrix": controls.AeMeteringModeEnum.Matrix}
        self.cam = Picamera2()
        self.cam.configure(self.cam.create_preview_configuration(main={"size": (CAM_W, CAM_H), "format": "RGB888"}))
        self.cam.set_controls({"ExposureValue": args.ev, "AeMeteringMode": modes[args.ae_metering]})
        self.cam.start()
        print(f"camera: 640x480 RGB888, ExposureValue {args.ev:+.1f}, AeMeteringMode {args.ae_metering}, AE/AWB auto")

    def read(self):
        if self.kind == "webcam":
            ok, f = self.cam.read()
            return f if ok else None
        return self.cam.capture_array()

    def close(self):
        try:
            if self.kind == "webcam":
                self.cam.release()
            else:
                self.cam.stop()
                self.cam.close()
        except Exception:
            pass


def explain(frame, side, verbose=True):
    zones = zones_px(SEARCH_ZONE, side, frame.shape[1], frame.shape[0])
    cands = find_sign_box(frame, zones)
    if verbose:
        print(f"zones {zones}")
        for c in cands:
            print(f"  {'OK  ' if c.ok else 'drop'} {c.source:4} {c.box} score {c.score:.2f} | {c.reason}"
                  f"{'' if c.in_zone else ' | center outside zone'}")
    ok = [c for c in cands if c.ok and c.in_zone]
    if not ok:
        print("final: box none | NONE 0.00")
        return None, "NONE"
    c = ok[0]
    crop = crop_for_classifier(frame, c.box, c.source == "ring")
    r = classify_sign(crop) if crop is not None else Result("NONE", 0.0, {})
    trig = (c.box[2] - c.box[0]) >= TRIGGER_WIDTH * frame.shape[1]
    label = r.label if trig else "NONE"
    print(f"final: box {c.box} ({c.source}) | {label} {r.confidence:.2f}" + ("" if trig else " (below trigger width)"))
    return c, label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--webcam", type=int, default=None)
    ap.add_argument("--image", default=None)
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--sign-side", default=SIGN_SIDE, choices=["left", "right", "both"])
    ap.add_argument("--ev", type=float, default=EV)
    ap.add_argument("--ae-metering", default=AE_METERING, choices=["centre", "spot", "matrix"])
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--audio-device", default=None)
    ap.add_argument("--audio-backend", default="auto", choices=["auto", "professor", "wav", "pygame"])
    ap.add_argument("--allow-espeak", action="store_true")
    args = ap.parse_args()

    if args.image:
        f = cv2.imread(args.image)
        if f is None:
            raise SystemExit(f"cannot read {args.image}")
        explain(f, args.sign_side, args.explain)
        return

    zone = list(SEARCH_ZONE)
    src = Camera(args)
    speaker = Speaker(args.audio_backend, args.audio_device, args.allow_espeak, not args.no_audio)
    tracker, sm = BoxTracker(), Smoother()
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    if args.windowed:
        cv2.resizeWindow(WIN_NAME, WIN_W, WIN_H)
    else:
        cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    debug = paused = False
    frame, crop, cands, masks, triggered = None, None, [], {}, False
    result = Result("NONE", 0.0, {})
    last_stable, last_state, fps, t_prev = None, None, 0.0, time.monotonic()
    try:
        while True:
            zones = zones_px(zone, args.sign_side, CAM_W, CAM_H)
            if not paused or frame is None:
                f = src.read()
                if f is None:
                    time.sleep(0.01)
                    continue
                frame = f[:, :, :3] if f.shape[2] == 4 else f
                now = time.monotonic()
                masks = {} if debug else None
                cands, crop, result, triggered, reset = process(frame, tracker, zones, now, masks)
                masks = masks or {}
                if reset:
                    sm.votes.clear()
                if tracker.state != last_state:
                    print(f"[{time.strftime('%H:%M:%S')}] tracker {tracker.state}", flush=True)
                    last_state = tracker.state
                stable = sm.update(result.label, now)
                if stable != last_stable:
                    print(f"[{time.strftime('%H:%M:%S')}] {stable}", flush=True)
                    last_stable = stable
                speaker.on_stable(stable, now)
                fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
                t_prev = now

            cv2.imshow(WIN_NAME, draw_overlay(frame, tracker, zones, result, sm.stable, fps, debug,
                                              sm.top_count, speaker, cands, masks, triggered, paused))
            key = cv2.waitKeyEx(1)
            k = key & 0xFF if 0 <= key < 256 else -1
            if k in (ord("q"), 27):
                break
            elif k == ord("d"):
                debug = not debug
            elif k == ord("p"):
                paused = not paused
            elif k == ord("m"):
                speaker.muted = not speaker.muted
                if speaker.muted:
                    speaker.stop()
                print("audio muted" if speaker.muted else "audio unmuted")
            elif k == ord("t"):
                speaker.test()
            elif k == ord("r"):
                tracker.reset()
                sm.votes.clear()
            elif k == ord("s"):
                print(f"saved {save_snap(frame, crop, tracker, result, sm.stable)}_*")
            elif k == ord("w"):
                print(f"SEARCH_ZONE = ({zone[0]:.2f}, {zone[1]:.2f}, {zone[2]:.2f}, {zone[3]:.2f})")
            elif k in (ord("["), ord("]")):
                d = -0.01 if k == ord("[") else 0.01
                zone = [zone[0] - d, zone[1] - d, zone[2] + d, zone[3] + d]
            elif key in (65361, 2424832):
                zone[0] -= 0.01; zone[2] -= 0.01
            elif key in (65363, 2555904):
                zone[0] += 0.01; zone[2] += 0.01
            elif key in (65362, 2490368):
                zone[1] -= 0.01; zone[3] -= 0.01
            elif key in (65364, 2621440):
                zone[1] += 0.01; zone[3] += 0.01
            zone = [min(max(v, 0.0), 1.0) for v in zone]
            if zone[2] - zone[0] < 0.05 or zone[3] - zone[1] < 0.05:
                zone = list(SEARCH_ZONE)
    except KeyboardInterrupt:
        pass
    finally:
        speaker.close()
        src.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
