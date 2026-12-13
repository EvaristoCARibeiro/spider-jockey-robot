"""
location_detect.py

Pure detection + zone state machine for the intersection location service.
No hardware imports: everything takes images (640x480 BGR) and returns
evidence, so location_replay.py can run the exact same code offline.

    tracker = SignTracker(); machine = ZoneMachine()
    result = analyze_pair(front, side, tracker, machine, front_id, side_id, front_ts, side_ts, now)
"""

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

import dash_shapes
import location_config as C

ZONES = ["CONTINUE_TRAVEL", "READ_SIGN", "PAUSE_ZONE",
         "ENTERING_INTERSECTION", "TURN_ZONE", "EXITING_INTERSECTION"]

GRAY = (150, 150, 150)
GREEN = (0, 220, 0)
AMBER = (0, 170, 255)
ORANGE = (0, 120, 255)
CYAN = (255, 220, 0)
MAGENTA = (255, 0, 255)
WHITE = (255, 255, 255)
RED = (0, 0, 255)
YELLOW = (0, 230, 255)


@dataclass
class LocationResult:
    front_frame_id: int = 0
    side_frame_id: int = 0
    front_ts: float = 0.0
    side_ts: float = 0.0
    processing_ms: float = 0.0
    zone: str = "CONTINUE_TRAVEL"
    zone_entered_ts: float = 0.0
    cues: dict = field(default_factory=dict)
    sign: object = None
    front: dict = field(default_factory=dict)
    side: dict = field(default_factory=dict)
    est_d_in: object = None
    est_d_source: object = None
    annotations: list = field(default_factory=list)
    events: list = field(default_factory=list)
    event_log: list = field(default_factory=list)
    session_id: object = None
    zone_trigger: str = ""      # why the current zone started
    corner: dict = field(default_factory=dict)
    odo: dict = field(default_factory=dict)     # d_odo (inches), travel_in, anchor source   # corner_row_left/right, corner_row (smoothed), corner_d_est   # location session (one per AUTO run); stale sessions are ignored   # last few (seq, monotonic ts, text): survives dropped results


def ann(camera, kind, pts, color, thickness=1, label=None):
    """One drawing instruction; pts are raw (x, y) in that camera's 640x480 image."""
    return {"camera": camera, "kind": kind, "pts": [(float(x), float(y)) for x, y in pts],
            "color": color, "thickness": thickness, "label": label}


# --- Color classes ---

def color_masks(hsv):
    """Return (road, grass, yellow, floor) uint8 masks for an HSV image."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    grass = ((h >= C.GRASS_H_MIN) & (h <= C.GRASS_H_MAX) & (s >= C.GRASS_S_MIN) & (v >= C.GRASS_V_MIN))
    yellow = cv2.inRange(hsv, np.array(C.YELLOW_LOW), np.array(C.YELLOW_HIGH)) > 0
    floor = (v >= C.FLOOR_V_MIN) & (s <= C.FLOOR_S_MAX) & ~grass
    road = ((v <= C.ROAD_V_MAX) & (s <= C.ROAD_S_MAX) & ~grass & ~floor).astype(np.uint8)
    kc = np.ones((C.ROAD_CLOSE_PX, C.ROAD_CLOSE_PX), np.uint8)
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, kc)          # fill speckle inside the road
    k = np.ones((C.SEAM_OPEN_PX, C.SEAM_OPEN_PX), np.uint8)
    road = cv2.morphologyEx(road, cv2.MORPH_OPEN, k)            # drop thin tile seams
    grass = cv2.morphologyEx(grass.astype(np.uint8), cv2.MORPH_CLOSE, kc) & (1 - road)
    return road, grass, yellow.astype(np.uint8), floor.astype(np.uint8)


# --- Front camera: dashes and crossroad ---

def _front_road_mask(front_bgr):
    """Half-resolution road mask of the front image (yellow counts as road)."""
    sm = cv2.resize(front_bgr, (C.FRAME_W // 2, C.FRAME_H // 2), interpolation=cv2.INTER_AREA)
    road, _, yellow, _ = color_masks(cv2.cvtColor(sm, cv2.COLOR_BGR2HSV))
    return road, yellow


def _on_road(masks, box):
    """True when the ring around a blob's box (raw coords) is mostly road."""
    road, yellow = masks
    x, y, w, h = (v // 2 for v in box)
    H, W = road.shape
    pad = max(2, int(0.5 * max(w, h)))
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad + 1), min(H, y + h + pad + 1)
    ring = np.ones((y1 - y0, x1 - x0), bool)
    ring[max(0, y - y0):y - y0 + h + 1, max(0, x - x0):x - x0 + w + 1] = False
    rr = road[y0:y1, x0:x1][ring]
    yy = yellow[y0:y1, x0:x1][ring]
    n = rr.size - int(yy.sum())                       # other dashes nearby don't count against it
    return n > 0 and float(rr.sum()) / n >= C.FRONT_DASH_ROAD_MIN


def front_dashes(front_bgr):
    """Classify yellow blobs into center-line and crossroad dashes.

    Returns dict with center_dashes, crossroad_dashes (centroids), crossroad
    blobs (rects for drawing), crossroad_visible, crossroad_row, center_line (m, b).
    """
    top = C.FRONT_YELLOW_TOP
    hsv = cv2.cvtColor(front_bgr[top:], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(C.YELLOW_LOW), np.array(C.YELLOW_HIGH))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Same shape classification as the lane detector (dash_shapes.py)
    # Only blobs lying on the road count (drops yellow clutter in the room around the mat)
    road = _front_road_mask(front_bgr)
    blobs = [(d["cx"], d["cy"], d["kind"] == "crossroad", d["box"])
             for d in dash_shapes.classify_contours(contours, C.FRONT_DASH_MIN_AREA, top)
             if _on_road(road, d["box"])]

    # Center line from the non-crossroad-shaped blobs (one outlier-rejection pass)
    cand = [(x, y) for x, y, cs, _ in blobs if not cs]
    line = None
    if len(cand) >= 2:
        ys = np.array([p[1] for p in cand]); xs = np.array([p[0] for p in cand])
        # drop the worst point while it is off the line (stray yellow blobs), keep at least 3
        keep = np.ones(len(xs), bool)
        m, b = np.polyfit(ys, xs, 1)
        for _ in range(C.CENTER_MAX_DROPS):
            if keep.sum() <= C.CENTER_MIN_DASHES:
                break
            res = np.where(keep, np.abs(xs - (m * ys + b)), -1.0)
            i = int(np.argmax(res))
            if res[i] <= C.CENTER_FIT_PX:
                break
            keep[i] = False
            m, b = np.polyfit(ys[keep], xs[keep], 1)
        line = (float(m), float(b))
        inl = np.abs(xs - (m * ys + b)) <= C.CENTER_FIT_PX
        if (np.ptp(ys) < C.CENTER_MIN_SPAN_PX or abs(m) > C.CENTER_MAX_SLOPE
                or inl.sum() < C.CENTER_MIN_DASHES or inl.mean() < C.CENTER_MIN_INLIERS):
            line = None     # not a road center line (e.g. blobs along one row)

    def line_x(y):
        if line is not None:
            return line[0] * y + line[1]
        return cand[0][0] if cand else C.FRAME_W / 2

    center, cross = [], []
    for x, y, cs, box in blobs:
        # a crossroad needs the center line in view (rejects tape/edges seen off the course)
        if cs and line is not None and x > line_x(y) + C.CROSS_RIGHT_OF_CENTER:
            cross.append((x, y, box))
        else:
            center.append((x, y))

    # Biggest group of crossroad dashes at a similar row
    best = []
    for x, y, box in cross:
        grp = [d for d in cross if abs(d[1] - y) <= C.CROSS_ROW_TOL]
        if len(grp) > len(best):
            best = grp
    visible = len(best) >= C.CROSS_MIN_DASHES
    return {
        "crossroad_visible": visible,
        "crossroad_row": float(np.median([d[1] for d in best])) if visible else None,
        "crossroad_dash_count": len(best) if visible else 0,
        "center_dashes": [(round(x, 1), round(y, 1)) for x, y in center],
        "crossroad_dashes": [(round(x, 1), round(y, 1)) for x, y, _ in (best if visible else cross)],
        "_cross_boxes": [b for _, _, b in (best if visible else cross)],
        "_road_masks": road,
        "_center_line": line,
    }


# --- Front camera: sign localization ---

def _poly_mask(shape, pts):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m


def find_sign(front_bgr, debug=None):
    """Find the sign board in SIGN_SEARCH. Returns a raw (unsmoothed) detection dict or None."""
    x0, y0, x1, y1 = C.SIGN_SEARCH
    roi = front_bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    bright = ((v >= C.SIGN_WHITE_V_MIN) & (s <= C.SIGN_WHITE_S_MAX)).astype(np.uint8)
    dark = (v <= C.SIGN_DARK_V_MAX).astype(np.uint8)
    road, grass, _, _ = color_masks(hsv)
    support = np.maximum(grass, dark)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # RETR_LIST: the interior inside the dark border line is nested in the bright margin/floor blob
    contours, _ = cv2.findContours(bright, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    H, W = bright.shape
    best = None
    for c in contours:
        area = cv2.contourArea(c)
        if area < C.SIGN_MIN_AREA or area > C.SIGN_MAX_AREA:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if not (C.SIGN_MIN_ASPECT <= bw / bh <= C.SIGN_MAX_ASPECT):
            if debug is not None: debug.append(("aspect", (bx, by, bw, bh), bw / bh))
            continue
        hull = cv2.convexHull(c)
        if area < 0.75 * cv2.contourArea(hull):      # board is convex
            if debug is not None: debug.append(("convex", (bx, by, bw, bh), area / cv2.contourArea(hull)))
            continue
        approx = cv2.approxPolyDP(hull, 0.04 * cv2.arcLength(hull, True), True)
        quad = approx.reshape(-1, 2).astype(np.float32) if len(approx) == 4 else \
            cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
        corners_found = len(approx) == 4
        quad[:, 0] = np.clip(quad[:, 0], 0, W - 1)
        quad[:, 1] = np.clip(quad[:, 1], 0, H - 1)
        inner = _poly_mask((H, W), quad)
        n_in = max(1, int(inner.sum()))
        frac_bright = float((bright & inner).sum()) / n_in
        # interior dark content (the arrow): fill holes of the bright blob
        filled = np.zeros((H, W), np.uint8)
        cv2.drawContours(filled, [c], -1, 1, -1)
        frac_dark = float((dark & inner).sum()) / n_in   # arrow, also when it notches a clipped board's edge
        touches_left = bx + x0 <= C.SIGN_CLIP_X
        dark_min = C.SIGN_INTERIOR_DARK_MIN_CLIPPED if touches_left else C.SIGN_INTERIOR_DARK_MIN
        if frac_bright < C.SIGN_INTERIOR_BRIGHT_MIN or not (dark_min <= frac_dark <= C.SIGN_INTERIOR_DARK_MAX):
            if debug is not None: debug.append(("interior", (bx, by, bw, bh), frac_bright, frac_dark))
            continue
        # dark border line: thin ring just outside the interior (pixels inside the image only)
        t = max(2, int(round(C.SIGN_RING_FRAC * bh)))
        k = np.ones((2 * t + 1, 2 * t + 1), np.uint8)
        ring = cv2.dilate(filled, k) & (1 - filled)
        n_ring = int(ring.sum())
        if n_ring == 0:
            continue
        white_v = float(np.median(v[(filled & bright) > 0]))
        ring_dark = ((v < C.SIGN_BORDER_REL * white_v) & (grass == 0)).astype(np.uint8)   # black line, not grass
        frac_border = float((ring_dark & ring).sum()) / n_ring
        # every visible side of the board needs its dark line (floor patches fail on the grass side)
        side_fracs = []
        for sl in ((slice(None), slice(None, by + max(2, bh // 5))),            # top
                   (slice(None), slice(by + bh - max(2, bh // 5), None)),       # bottom
                   (slice(bx + bw - max(2, bw // 5), None), slice(None)),       # right
                   (slice(None, bx + max(2, bw // 5)), slice(None))):           # left
            rs = ring[sl[1], sl[0]]
            if rs.sum() >= 4:
                side_fracs.append(float((ring_dark[sl[1], sl[0]] & rs).sum()) / float(rs.sum()))
            else:
                side_fracs.append(None)
        if touches_left:
            side_fracs[3] = None
        worst_side = min([f for f in side_fracs if f is not None] or [0.0])
        if worst_side < C.SIGN_SIDE_DARK_MIN:
            if debug is not None: debug.append(("side", (bx, by, bw, bh), *[-1 if f is None else f for f in side_fracs]))
            continue
        if frac_border < C.SIGN_BORDER_DARK_MIN:
            if debug is not None: debug.append(("border", (bx, by, bw, bh), frac_border))
            continue
        # sits above grass or the stand
        sy0, sy1 = min(H, by + int(1.2 * bh)), min(H, by + int(1.7 * bh))
        strip = support[sy0:sy1, bx:bx + bw]
        frac_support = float(strip.mean()) if strip.size else 1.0   # below the search region: don't reject
        if frac_support < C.SIGN_BELOW_SUPPORT_MIN:
            if debug is not None: debug.append(("support", (bx, by, bw, bh), frac_support))
            continue
        score = area * frac_border
        if debug is not None: debug.append(("accept", (bx, by, bw, bh), frac_bright, frac_dark, frac_border, frac_support, corners_found))
        if best is None or score > best[0]:
            q = quad + np.array([x0, y0], np.float32)
            best = (score, q, corners_found, frac_border, frac_dark)
    if best is None:
        return None
    _, q, corners_found, frac_border, frac_dark = best
    x, y, w, h = cv2.boundingRect(np.round(q).astype(np.int32))
    clipped = x <= C.SIGN_CLIP_X
    q = _order_corners(q)
    left_h = float(np.linalg.norm(q[3] - q[0])); right_h = float(np.linalg.norm(q[2] - q[1]))
    height = right_h if clipped else 0.5 * (left_h + right_h)
    conf = float(min(1.0, 0.5 * frac_border + 0.5 * min(1.0, frac_dark / 0.15)))
    return {"bbox": (x, y, w, h), "corners": [tuple(map(float, p)) for p in q],
            "clipped_left": bool(clipped), "fully_visible": bool(corners_found and not clipped),
            "height_px": height, "confidence": conf}


def _order_corners(q):
    """Order 4 points TL, TR, BR, BL."""
    q = np.asarray(q, np.float32)
    s = q.sum(1); d = np.diff(q, axis=1).ravel()
    return np.array([q[np.argmin(s)], q[np.argmin(d)], q[np.argmax(s)], q[np.argmax(d)]], np.float32)


class SignTracker:
    """Confirm (N in a row), keep through short misses, smooth the box."""

    def __init__(self):
        self.hits = 0
        self.misses = 0
        self.state = None   # smoothed detection dict

    def reset(self):
        self.__init__()

    def update(self, det):
        if det is None:
            self.misses += 1
            if self.misses > C.SIGN_KEEP_FRAMES:
                self.hits = 0
                self.state = None
            return self.report()
        self.misses = 0
        self.hits += 1
        if self.state is None:
            self.state = dict(det)
        else:
            a = C.SIGN_SMOOTH
            old = self.state
            st = dict(det)
            st["corners"] = [tuple(a * np.array(n) + (1 - a) * np.array(o)) for n, o in zip(det["corners"], old["corners"])]
            st["bbox"] = tuple(int(round(a * n + (1 - a) * o)) for n, o in zip(det["bbox"], old["bbox"]))
            st["height_px"] = a * det["height_px"] + (1 - a) * old["height_px"]
            self.state = st
        return self.report()

    def report(self):
        if self.state is None or self.hits < C.SIGN_CONFIRM_FRAMES:
            return None
        st = dict(self.state)
        st["corners"] = [(round(float(x), 1), round(float(y), 1)) for x, y in st["corners"]]
        st["height_px"] = round(float(st["height_px"]), 1)
        st["est_distance_in"] = round(C.SIGN_FOCAL_PX * C.SIGN_BOARD_IN / st["height_px"], 1) if st["height_px"] > 0 else None
        st["stable_frames"] = self.hits
        return st


# --- Side camera ---

def side_evidence(side_bgr):
    """Side camera: cleaned road fraction of the near band (hue-based road class, no grass test).

    side_road_clean = fraction of the band covered by road components that touch the bottom of
    the band (the side road next to the robot), after an opening that removes mat seams.
    The crossroad dash line is display-only.
    """
    W, H = C.SIDE_SMALL
    small = cv2.resize(side_bgr, (W, H), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    road = ((h >= C.SIDE_ROAD_H[0]) & (h <= C.SIDE_ROAD_H[1]) & (s >= C.SIDE_ROAD_S_MIN)
            & (v >= C.SIDE_ROAD_V[0]) & (v <= C.SIDE_ROAD_V[1]))
    green = (h >= C.SIDE_GREEN_H[0]) & (h <= C.SIDE_GREEN_H[1]) & (s >= C.SIDE_GREEN_S_MIN)
    road |= (v <= C.SIDE_ROAD_DARK_V_MAX) & (s <= C.SIDE_ROAD_DARK_S_MAX) & ~green   # grey road, not shaded grass
    road = road.astype(np.uint8)
    y0 = int(round(C.SIDE_NEAR_TOP * H / C.FRAME_H))
    band = road[y0:]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (C.SIDE_OPEN_K, C.SIDE_OPEN_K))
    band = cv2.morphologyEx(band, cv2.MORPH_OPEN, k)            # removes seams and borders
    n, lab, st, _ = cv2.connectedComponentsWithStats(band)
    clean = np.zeros_like(band)
    rejected = np.zeros_like(band)
    rejected_info = []          # (x, y, w, h, thickness) at 160x120, band coordinates
    touches_left = False
    for i in range(1, n):
        x, y, w, hh, area = st[i]
        if y + hh < band.shape[0] or area < C.SIDE_MIN_COMPONENT:
            continue
        comp = (lab == i).astype(np.uint8)
        # thickness: largest distance from inside the component to its edge (thin strips =
        # seams, mat borders, shadows, at any angle)
        thick = float(cv2.distanceTransform(np.pad(comp, 1), cv2.DIST_L2, 3).max())
        if thick < C.SIDE_MIN_THICKNESS_PX:
            rejected |= comp
            rejected_info.append((int(x), int(y), int(w), int(hh), round(thick, 1)))
            continue
        clean |= comp
        if x <= C.SIDE_LEFT_TOUCH_PX:
            touches_left = True
    frac = float(clean.mean())

    # Crossroad dash line: yellow blobs in the band, inside the cleaned road, elongated,
    # not touching the border; >= 2 roughly collinear (similar spacing when >= 3)
    yellow = ((h >= C.SIDE_YELLOW_H[0]) & (h <= C.SIDE_YELLOW_H[1]) & (s >= C.SIDE_YELLOW_S_MIN)
              & (v >= C.SIDE_YELLOW_V_MIN)).astype(np.uint8)
    yellow[:y0] = 0
    clean_full = np.zeros_like(road)
    clean_full[y0:] = clean
    # close the road mask so the holes the dashes leave in it count as "inside the road"
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (C.SIDE_DASH_ROAD_CLOSE, C.SIDE_DASH_ROAD_CLOSE))
    near_road = cv2.morphologyEx(clean_full, cv2.MORPH_CLOSE, kd)
    contours, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sx, sy = C.FRAME_W / W, C.FRAME_H / H
    dashes, rejected_dashes = [], []        # (cx, cy raw), box raw
    for c in contours:
        x, y, w, hh = cv2.boundingRect(c)
        box = (x * sx, y * sy, w * sx, hh * sy)
        area = cv2.contourArea(c)
        if area < 1:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        aspect = max(rw, rh) / max(1.0, min(rw, rh))
        blob = np.zeros_like(yellow)
        cv2.drawContours(blob, [c], -1, 1, -1)
        inside = float((blob & near_road).sum()) / max(1, int(blob.sum()))
        ok = (C.SIDE_DASH_AREA[0] <= area <= C.SIDE_DASH_AREA[1] and aspect >= C.SIDE_DASH_MIN_ASPECT
              and x > 0 and y > 0 and x + w < W and y + hh < H and inside >= C.SIDE_DASH_INSIDE_MIN)
        m = cv2.moments(c)
        cxy = (m["m10"] / max(m["m00"], 1e-6) * sx, m["m01"] / max(m["m00"], 1e-6) * sy)
        (dashes if ok else rejected_dashes).append((cxy, box))
    line_x = line_angle = line_seg = None
    used = list(dashes)

    def fit(ds):
        P = np.array([d[0] for d in ds], np.float32)
        vx, vy, px, py = cv2.fitLine(P, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        res = np.abs((P[:, 0] - px) * vy - (P[:, 1] - py) * vx)       # perpendicular distance (raw px)
        return (vx, vy, px, py), res

    while len(used) >= 2:
        (vx, vy, px, py), res = fit(used)
        if res.max() <= C.SIDE_DASH_FIT_PX:
            break
        if len(used) <= 2:
            used = []
            break
        rejected_dashes.append(used.pop(int(np.argmax(res))))           # drop the worst, refit
    if len(used) >= 2:
        (vx, vy, px, py), res = fit(used)
        ok = abs(vy) > 1e-3
        if ok and len(used) >= 3:                                        # similar spacing
            t = sorted(float((d[0][0] - px) * vx + (d[0][1] - py) * vy) for d in used)
            gaps = np.diff(t)
            ok = gaps.min() > 1e-3 and gaps.max() / gaps.min() <= C.SIDE_DASH_SPACING_RATIO
        if ok:
            mid = 0.5 * (C.SIDE_NEAR_TOP + C.FRAME_H)
            xr = float(px + vx * (mid - py) / vy) / C.FRAME_W
            if C.SIDE_LINE_X_RANGE[0] <= xr <= C.SIDE_LINE_X_RANGE[1]:
                line_x, line_angle = xr, float(math.degrees(math.atan2(vy, vx)))
                ys = [d[0][1] for d in used] + [mid]
                line_seg = [(px + vx * (yy - py) / vy, yy) for yy in (min(ys), max(ys))]
    if line_x is None:
        rejected_dashes += used
        used = []
    pts = [d[0] for d in used]
    return {
        "valid": True, "road_fraction": round(frac, 3), "side_road_clean": round(frac, 3),
        "near_edge_x": None, "far_edge_x": None,
        "crossroad_line_x": None if line_x is None else round(line_x, 3),
        "crossroad_line_angle": None if line_angle is None else round(line_angle, 1),
        "crossroad_dash_count": len(pts), "road_left": False,
        "side_road_left": bool(touches_left),
        "_mask": (np.packbits(clean).tobytes(), clean.shape, y0 * C.FRAME_H // H),
        "_rejected": (np.packbits(rejected).tobytes(), rejected.shape, y0 * C.FRAME_H // H, rejected_info, y0),
        "_dash_boxes": [d[1] for d in used], "_dash_rejected": [d[1] for d in rejected_dashes],
        "_line_seg": line_seg,
    }


# --- Front camera: corner opening (precise pause) ---

def _span(row, c, gap):
    """Road span containing column c in a 1-D bool row, bridging non-road gaps <= gap px."""
    n = len(row)
    l = c
    k = l - 1
    while k >= 0:
        if row[k]:
            l = k
            k -= 1
        else:
            j = k
            while j >= 0 and not row[j] and k - j < gap:
                j -= 1
            if j >= 0 and row[j] and k - j <= gap:
                k = j
            else:
                break
    r = c
    k = r + 1
    while k < n:
        if row[k]:
            r = k
            k += 1
        else:
            j = k
            while j < n and not row[j] and j - k < gap:
                j += 1
            if j < n and row[j] and j - k <= gap:
                k = j
            else:
                break
    return l, r


def corner_evidence(front_bgr, center_line, masks=None):
    """Road edges per scanned row relative to the lane line, compared with the straight-road
    model. Returns corner_row_left/right (highest opening row per side), corner_row (mean)."""
    out = {"corner_row_left": None, "corner_row_right": None, "corner_row": None,
           "corner_measurable": False, "_edges": [], "_model": []}
    if center_line is None:
        return out
    m, b = center_line
    road, yellow = masks if masks is not None else _front_road_mask(front_bgr)   # shared with front_dashes
    road = (np.maximum(road, cv2.dilate(yellow, np.ones((3, 3), np.uint8))) > 0)
    W = road.shape[1]
    gap = max(1, C.CORNER_GAP_PX // 2)
    aL, bL = C.CORNER_MODEL_LEFT
    aR, bR = C.CORNER_MODEL_RIGHT
    rows, openL, openR = [], [], []
    for y in range(C.CORNER_SCAN_TOP, C.FRAME_H, C.CORNER_ROW_STEP):
        lane = m * y + b
        line = road[y // 2]
        c = int(np.clip(round(lane / 2), 0, W - 1))
        if not line[c]:
            idx = np.flatnonzero(line[max(0, c - gap):c + gap + 1])
            if len(idx) == 0:
                rows.append(y); openL.append(False); openR.append(False)
                continue
            c = max(0, c - gap) + int(idx[np.argmin(np.abs(idx - min(c, gap)))])
        l, r = _span(line, c, gap)
        xl, xr = 2.0 * l, 2.0 * r + 2.0
        ml, mr = lane - (aL * y + bL), lane + (aR * y + bR)          # model edges (raw x)
        out["_model"].append((y, ml, mr))
        # an edge at the image border is "outward" when the model edge is inside the image
        left_open = (lane - xl) - (aL * y + bL) > C.CORNER_DEV_PX if l > 0 else ml - C.CORNER_DEV_PX > 0
        right_open = (xr - lane) - (aR * y + bR) > C.CORNER_DEV_PX if r < W - 1 else mr + C.CORNER_DEV_PX < C.FRAME_W
        out["_edges"].append((y, xl if l > 0 else None, xr if r < W - 1 else None, left_open, right_open))
        rows.append(y); openL.append(left_open); openR.append(right_open)

    def highest(flags):
        run = 0
        for i, f in enumerate(flags):
            run = run + 1 if f else 0
            if run >= C.CORNER_MIN_RUN:
                return rows[i - run + 1]
        return None

    out["corner_measurable"] = len(out["_edges"]) >= C.CORNER_MIN_RUN
    out["corner_row_left"] = highest(openL)
    out["corner_row_right"] = highest(openR)
    sides = [v for v in (out["corner_row_left"], out["corner_row_right"]) if v is not None]
    out["corner_row"] = float(np.mean(sides)) if sides else None
    return out


# --- est_d ---

def interp_table(table, x):
    """Piecewise-linear lookup; extrapolates at most 10% of the table span, else None."""
    if x is None or len(table) < 2:
        return None
    xs = np.array([p[0] for p in table], float); ds = np.array([p[1] for p in table], float)
    span = xs[-1] - xs[0]
    if x < xs[0] - 0.1 * span or x > xs[-1] + 0.1 * span:
        return None
    if x < xs[0]:
        i = 0
    elif x > xs[-1]:
        i = len(xs) - 2
    else:
        return float(np.interp(x, xs, ds))
    return float(ds[i] + (ds[i + 1] - ds[i]) * (x - xs[i]) / (xs[i + 1] - xs[i]))


def estimate_d(front, side, corner_d=None):
    vals = {
        "corner": corner_d,
        "far_x": interp_table(C.EST_D_FAR_X, side.get("far_edge_x")),
        "line_x": interp_table(C.EST_D_LINE_X, side.get("crossroad_line_x")),
        "near_x": interp_table(C.EST_D_NEAR_X, side.get("near_edge_x")),
        "front_row": interp_table(C.EST_D_FRONT_ROW, front.get("crossroad_row")),
    }
    for src in C.EST_D_SOURCES:
        if vals.get(src) is not None:
            return round(vals[src], 1), src
    return None, None


# --- Zone state machine ---

class ZoneMachine:
    """Forward-only zones; each step needs its condition several results in a row."""

    def __init__(self, now=None):
        self.robot_stopped = False      # set by the controller (judging/pause stops)
        self.reset(now)

    def reset(self, now=None):
        now = time.monotonic() if now is None else now
        self.zone = "CONTINUE_TRAVEL"
        self.entered = now
        self.zone_trigger = "start"
        self.count = 0
        self.ccount = 0                 # corner-based counter
        self.missed_count = 0
        self.lost_count = 0
        self.last_cross_row = None
        self._new_approach()
        self.last_now = now

    def _new_approach(self):
        self.approach_seen = False      # sign or crossroad dashes seen in this approach
        self.cross_tracked = False
        self.corner_hist = []
        self.corner_d = None
        self.corner_row = None
        self.corner_min_d = None
        self.corner_fired = False
        self.pause_blocked = False
        self.lost_pending = False       # crossroad lost while the corner had no reading
        self.side_road_seen = False
        self.exit_drive_s = 0.0
        self.side_peak = 0.0            # highest side_road_clean in this approach
        self.scount = 0                 # side-camera counter
        self.side_ignored_logged = False
        self.side_far_logged = False
        self.cross_lost_seen = False    # front crossroad was tracked and then lost
        # odometry: d_odo = odo_anchor_d - travel_in (inches); None until anchored
        self.travel_in = None
        self.odo_anchor_d = None
        self.odo_source = ""            # "pause", "side_enter", "corner_enter"
        self.paused_in_zone = False     # the robot stopped while in PAUSE_ZONE (the pause stop)
        self.was_stopped = False
        self.lag_left_s = 0.0
        self.peak_t = None              # time / travel at the side peak
        self.peak_travel = None
        self.reanchored = False
        self.line_hist = []             # last valid side dash-line x values (smoothing)
        self.line_x = None              # smoothed
        self.lcount = 0
        self.last_clean = None
        self.passlog = {}               # per-pass timeline for the log

    def _set(self, zone, now, events, why):
        dd = self.d_odo() if hasattr(self, "odo_anchor_d") else None
        lc = getattr(self, "last_clean", None)
        events.append(f"zone {self.zone}->{zone} ({why}) | d_odo {'--' if dd is None else f'{dd:.1f}'}"
                      f" | side {'--' if lc is None else f'{lc:.2f}'} peak {getattr(self, 'side_peak', 0.0):.2f}")
        self.zone = zone
        self.entered = now
        self.zone_trigger = why
        self.count = 0
        self.ccount = 0
        self.scount = 0
        self.lcount = 0
        self.gcount = 0
        self.missed_count = 0
        if zone == "CONTINUE_TRAVEL":
            self._new_approach()

    def crossroad_lost(self, front):
        """Track the front crossroad; True on the frame front_crossroad_lost fires."""
        if front["crossroad_visible"]:
            self.last_cross_row = front["crossroad_row"]
            self.lost_count = 0
            return False
        if front["crossroad_dashes"] and self.last_cross_row is not None:
            # a single crossroad dash still in view (e.g. at the bottom edge): not lost yet
            self.last_cross_row = max(self.last_cross_row, max(y for _, y in front["crossroad_dashes"]))
            self.lost_count = 0
            return False
        if self.last_cross_row is not None and self.last_cross_row >= C.FRONT_CROSSROAD_NEAR_ROW:
            self.lost_count += 1
            if self.lost_count >= C.FRONT_CROSSROAD_LOST_FRAMES:
                self.last_cross_row = None
                self.lost_count = 0
                return True
        elif self.last_cross_row is not None:
            self.lost_count += 1
            if self.lost_count > 10 * C.FRONT_CROSSROAD_LOST_FRAMES:
                self.last_cross_row = None      # lost far away: forget it
        return False

    def update_corner(self, corner):
        """Median-of-3 corner row -> corner_d (inches), with the plausibility checks."""
        self.corner_hist = (self.corner_hist + [corner["corner_row"]])[-3:]
        vals = [v for v in self.corner_hist if v is not None]
        self.corner_row = float(np.median(vals)) if len(vals) >= 2 and corner["corner_row"] is not None else None
        self.corner_d = interp_table(C.CORNER_D_TABLE, self.corner_row)
        ok = False
        if self.corner_d is not None and self.approach_seen:
            # only while decreasing (small noise allowed)
            if self.corner_min_d is None or self.corner_d <= self.corner_min_d + C.CORNER_NOISE_IN:
                ok = True
                self.corner_min_d = self.corner_d if self.corner_min_d is None else min(self.corner_min_d, self.corner_d)
        self.corner_ok = ok

    def _enter_log(self, now, clean, events, by_corner):
        self.passlog["enter"] = (now, clean)
        if self.travel_in is None:
            # pause missed (no anchor): anchor at the ENTERING moment
            if by_corner:
                self._anchor(C.ENTERING_D, "corner_enter", events, now)
            else:
                self._anchor(C.SIDE_ENTER_D, "side_enter", events, now)

    def _pass_summary(self, now, events, how):
        pl = self.passlog
        t0 = pl.get("enter", (now, None))[0]
        f = lambda k, i=0: "--" if k not in pl else (f"{pl[k][0] - t0:+.2f}s")
        enter_frac = pl.get("enter", (0, None))[1]
        peak = pl.get("peak")
        turn = pl.get("turn")
        events.append(
            f"pass_log ENTER t=0 frac={'--' if enter_frac is None else f'{enter_frac:.2f}'} | "
            f"peak {'--' if peak is None else f'{peak[1]:.2f} at {peak[0] - t0:+.2f}s'} | "
            f"TURN {'--' if turn is None else f'{turn[0] - t0:+.2f}s by {turn[1]}'} | "
            f"EXIT {now - t0:+.2f}s ({how}) | odo anchor {self.odo_source or '--'}")

    def _anchor(self, d, source, events, now):
        self.travel_in = 0.0
        self.odo_anchor_d = d
        self.odo_source = source
        events.append(f"odo_anchor d={d:.1f} ({source})")

    def d_odo(self):
        if self.travel_in is None:
            return None
        return self.odo_anchor_d - self.travel_in

    def _travel(self, dt):
        """Moving time x slow speed; the first RESTART_LAG_S after every stop does not count
        (Sabertooth ramping). dt is capped so replay gaps don't count as driving."""
        dt = min(dt, C.TRAVEL_DT_MAX_S)
        if self.robot_stopped:
            self.was_stopped = True
            return
        if self.was_stopped:
            self.was_stopped = False
            self.lag_left_s = C.RESTART_LAG_S
        lag = min(dt, self.lag_left_s)
        self.lag_left_s -= lag
        if self.travel_in is not None:
            self.travel_in += (dt - lag) * C.SLOW_SPEED_IN_S

    def update(self, sign, front, side, lost, now, events):
        N = C.ZONE_CONFIRM_N
        NC = C.CORNER_CONFIRM_N
        NS = C.SIDE_CONFIRM_N
        z = self.zone
        dt = max(0.0, now - self.last_now)
        self.last_now = now
        if z in ("CONTINUE_TRAVEL", "READ_SIGN") and (sign is not None or front["crossroad_visible"]):
            self.approach_seen = True
        if front["crossroad_visible"]:
            self.cross_tracked = True
        if lost:
            self.cross_lost_seen = True
        cd = self.corner_d if self.corner_ok else None
        corner_enter = cd is not None and cd <= C.ENTERING_D

        # Side camera, gated by the front camera: only after the sign or the crossroad dashes
        # were seen in this approach, and only from READ_SIGN (pause-missed path) onwards
        clean = side["side_road_clean"] if side["valid"] else None
        gate = self.approach_seen and z != "CONTINUE_TRAVEL"
        self.side_gate = gate
        if clean is not None and not gate:
            if clean >= C.SIDE_ENTER_FRAC and not self.side_ignored_logged:
                events.append("side_ignored_no_front")
                self.side_ignored_logged = True
            clean = None
        if clean is not None:
            self.side_peak = max(self.side_peak, clean)
        # entering: enough road AND a kept road component touching the LEFT edge of the band
        side_enter = clean is not None and clean >= C.SIDE_ENTER_FRAC and side.get("side_road_left", False)
        self.last_clean = clean
        # side dash line: median of the last 3 valid values (gated like the rest of the side camera)
        lx = side.get("crossroad_line_x") if clean is not None else None
        if lx is not None:
            self.line_hist = (self.line_hist + [lx])[-3:]
            self.line_x = float(np.median(self.line_hist))
        else:
            self.line_x = None

        # Odometry: anchored at the end of the pause stop (robot at PAUSE_TARGET_D)
        if z == "PAUSE_ZONE" and self.robot_stopped:
            self.paused_in_zone = True
        if (z == "PAUSE_ZONE" and self.paused_in_zone and not self.robot_stopped
                and self.odo_source != "pause"):
            self._anchor(C.PAUSE_TARGET_D, "pause", events, now)
        self._travel(dt)

        if z == "CONTINUE_TRAVEL":
            big = (sign is not None and sign["fully_visible"] and sign["height_px"] >= C.READ_SIGN_START_SIGN_PX)
            row = front["crossroad_row"]
            near = row is not None and row >= C.READ_SIGN_START_ROW
            cond, nxt = big or near, "READ_SIGN"
            why = (f"sign size h={sign['height_px']:.0f}" if big
                   else f"crossroad row={row:.0f} (fallback)" if near else "")
        elif z == "READ_SIGN":
            # entering condition already met: pause zone missed
            # side camera may only skip the pause when the front camera agrees we are close
            if side_enter and not corner_enter:
                fd = self.corner_d if self.corner_d is not None else interp_table(C.EST_D_FRONT_ROW, front["crossroad_row"])
                near = (fd is not None and fd <= C.PAUSE_MISSED_MAX_D) or (self.cross_tracked and self.cross_lost_seen)
                if not near:
                    side_enter = False
                    if not self.side_far_logged:
                        events.append(f"side_rejected_far (front d={'--' if fd is None else f'{fd:.1f}'})")
                        self.side_far_logged = True
            self.missed_count = self.missed_count + 1 if (side_enter or corner_enter) else 0
            if self.missed_count >= (NC if corner_enter else NS):
                events.append("pause_zone_missed")
                self._set("PAUSE_ZONE", now, events, "missed")
                self._set("ENTERING_INTERSECTION", now, events,
                          f"corner d={cd:.1f}" if corner_enter else f"side road {clean:.2f}")
                self._enter_log(now, clean, events, corner_enter)
                return
            pause = cd is not None and cd <= C.PAUSE_TARGET_D + C.PAUSE_LEAD_IN
            # crossroad dashes still in the front image = the robot is not there yet
            if pause and C.PAUSE_BLOCK_ON_CROSS_DASHES and front["crossroad_dashes"]:
                pause = False
                if self.ccount == 0 and not self.pause_blocked:
                    events.append("pause_blocked_cross_dashes")
                self.pause_blocked = True
            self.ccount = self.ccount + 1 if pause else 0
            if self.ccount >= NC:
                self.corner_fired = True
                self._set("PAUSE_ZONE", now, events, f"corner d={cd:.1f}")
                return
            # fallback only when the corner detector has no reading (it is the precise trigger)
            if lost and self.corner_d is None:
                self.lost_pending = True
            if (self.lost_pending and self.cross_tracked and not self.corner_fired
                    and not front["crossroad_dashes"] and self.corner_d is None):
                events.append("pause_fallback")
                self._set("PAUSE_ZONE", now, events, "crossroad lost (fallback)")
                return
            cond, nxt, why = False, None, ""
        elif z == "PAUSE_ZONE":
            self.ccount = self.ccount + 1 if corner_enter else 0
            if self.ccount >= NC:
                self._set("ENTERING_INTERSECTION", now, events, f"corner d={cd:.1f}")
                self._enter_log(now, clean, events, True)
                return
            self.scount = self.scount + 1 if side_enter else 0
            if self.scount >= NS:
                self._set("ENTERING_INTERSECTION", now, events, f"side road {clean:.2f}")
                self._enter_log(now, clean, events, False)
                return
            cond, nxt, why = False, None, ""
        elif z == "ENTERING_INTERSECTION":
            # side peak: remember when/where; once the fall confirms it, re-anchor odometry
            if clean is not None and clean >= self.side_peak - 1e-9 and clean > 0:
                self.peak_t, self.peak_travel = now, self.travel_in
            if (not self.reanchored and self.peak_t is not None and self.side_peak >= C.TURN_MIN_PEAK
                    and clean is not None and clean <= C.PEAK_CONFIRM_RATIO * self.side_peak):
                self.reanchored = True
                self.passlog["peak"] = (self.peak_t, self.side_peak)
                if self.peak_travel is not None:
                    d_at_peak = self.odo_anchor_d - self.peak_travel
                    corr = C.SIDE_PEAK_D - d_at_peak
                    if abs(corr) < C.REANCHOR_MAX_IN:
                        self.odo_anchor_d += corr
                        events.append(f"odo_reanchor at side peak {self.side_peak:.2f}: correction {corr:+.1f} in")
                    else:
                        events.append(f"odo_reanchor skipped: correction {corr:+.1f} in too large")
            # 1) odometry (primary)
            dd = self.d_odo()
            if dd is not None and dd <= C.TURN_START_D:
                events.append("turn_by_odometry")
                self._set("TURN_ZONE", now, events, f"odometry d={dd:.1f}")
                self.passlog["turn"] = (now, f"odometry d={dd:.1f}")
                return
            # 2) crossroad dash line in the side camera
            far_enough = self.travel_in is None or self.travel_in >= C.DASHLINE_MIN_TRAVEL_IN
            line_ok = self.line_x is not None and self.line_x >= C.TURN_LINE_X and far_enough
            self.lcount = self.lcount + 1 if line_ok else 0
            if self.lcount >= C.DASHLINE_CONFIRM_N:
                events.append("turn_by_dashline")
                if self.travel_in is not None:
                    corr = C.DASHLINE_TURN_D - self.d_odo()
                    if abs(corr) < C.REANCHOR_MAX_IN:
                        self.odo_anchor_d += corr
                        events.append(f"odo_reanchor at dash line x={self.line_x:.2f}: correction {corr:+.1f} in")
                    else:
                        events.append(f"odo_reanchor skipped: correction {corr:+.1f} in too large")
                self._set("TURN_ZONE", now, events, f"dash line x={self.line_x:.2f}")
                self.passlog["turn"] = (now, f"dash line x={self.line_x:.2f}")
                return
            # TURN can't be skipped: the side road is already gone -> TURN first, EXITING next
            if (clean is not None and self.side_peak >= C.SIDE_ENTER_FRAC and clean <= C.SIDE_GONE_FRAC):
                self.gcount = getattr(self, "gcount", 0) + 1
                if self.gcount >= NS:
                    events.append("turn_forced_before_exit")
                    self._set("TURN_ZONE", now, events, "side road already gone (forced before exit)")
                    self.passlog["turn"] = (now, "forced before exit")
                    return
            else:
                self.gcount = 0
            # 3) side camera fall after the peak, only once well into the crossing
            fall = (clean is not None and self.side_peak >= C.TURN_MIN_PEAK
                    and clean <= C.TURN_FALL_RATIO * self.side_peak
                    and (self.travel_in is None or self.travel_in >= C.TURN_SIDE_MIN_TRAVEL_IN))
            self.scount = self.scount + 1 if fall else 0
            if self.scount >= NS:
                events.append("turn_by_side")
                self._set("TURN_ZONE", now, events, f"side road {clean:.2f} <= {C.TURN_FALL_RATIO} x peak {self.side_peak:.2f}")
                self.passlog["turn"] = (now, f"side {clean:.2f}")
                return
            cond, nxt, why = False, None, ""
        elif z == "TURN_ZONE":
            gone = clean is not None and clean <= C.SIDE_GONE_FRAC
            self.scount = self.scount + 1 if gone else 0
            if self.scount >= NS:
                self._set("EXITING_INTERSECTION", now, events, f"side road gone {clean:.2f}")
                self._pass_summary(now, events, "side road gone")
                return
            cond, nxt, why = False, None, ""
        else:  # EXITING: time spent driving (judging stops excluded)
            if not self.robot_stopped:
                self.exit_drive_s += dt
            if self.exit_drive_s >= C.EXIT_TO_CT_DELAY_S:
                self._set("CONTINUE_TRAVEL", now, events, f"{C.EXIT_TO_CT_DELAY_S:.1f} s driving")
                return
            cond, nxt, why = False, None, ""

        self.count = self.count + 1 if cond else 0
        if self.count >= N:
            self._set(nxt, now, events, why)
            return

        # Never get stuck (odometry): PAUSE -> ENTERING and TURN -> EXITING
        dd = self.d_odo()
        if dd is not None:
            if z == "PAUSE_ZONE" and dd <= C.ENTERING_D - C.ZONE_FORCE_MARGIN_IN:
                events.append(f"zone_forced_by_distance PAUSE_ZONE (d_odo {dd:.1f})")
                self._set("ENTERING_INTERSECTION", now, events, f"forced by distance d={dd:.1f}")
                self._enter_log(now, clean, events, False)
                return
            if z == "TURN_ZONE" and dd <= C.EXIT_FORCE_D:
                events.append(f"zone_forced_by_distance TURN_ZONE (d_odo {dd:.1f})")
                self._set("EXITING_INTERSECTION", now, events, f"forced by distance d={dd:.1f}")
                self._pass_summary(now, events, "forced")
                return
        # Timeout: READ_SIGN gives up (back to CONTINUE_TRAVEL); from ENTERING on, advance
        if z not in ("PAUSE_ZONE", "CONTINUE_TRAVEL") and now - self.entered > C.ZONE_TIMEOUT_S:
            events.append(f"zone_timeout {z}")
            adv = {"ENTERING_INTERSECTION": "TURN_ZONE", "TURN_ZONE": "EXITING_INTERSECTION",
                   "EXITING_INTERSECTION": "CONTINUE_TRAVEL"}.get(z, "CONTINUE_TRAVEL")
            self._set(adv, now, events, "timeout")


# --- Whole frame pair ---

def analyze_pair(front_bgr, side_bgr, tracker, machine, front_id=0, side_id=0,
                 front_ts=0.0, side_ts=0.0, now=None):
    """Run every detector and the zone machine on one frame pair; returns LocationResult."""
    t0 = time.perf_counter()
    now = time.monotonic() if now is None else now
    events = []
    annotations = []

    if front_bgr is not None:
        front = front_dashes(front_bgr)
        sign = tracker.update(find_sign(front_bgr))
    else:
        front = {"crossroad_visible": False, "crossroad_row": None, "crossroad_dash_count": 0,
                 "center_dashes": [], "crossroad_dashes": [], "_cross_boxes": [], "_center_line": None}
        sign = tracker.update(None)
    if side_bgr is not None:
        side = side_evidence(side_bgr)
    else:
        side = {"valid": False, "road_fraction": 0.0, "side_road_clean": 0.0, "near_edge_x": None,
                "far_edge_x": None, "crossroad_line_x": None, "crossroad_line_angle": None,
                "crossroad_dash_count": 0, "road_left": False, "side_road_left": False, "_mask": None,
                "_rejected": None, "_dash_boxes": [], "_dash_rejected": [], "_line_seg": None}

    corner = corner_evidence(front_bgr, front["_center_line"], front.get("_road_masks")) if front_bgr is not None else \
        corner_evidence(None, None)
    machine.update_corner(corner)
    lost = machine.crossroad_lost(front)
    if lost:
        events.append("front_crossroad_lost")
    machine.update(sign, front, side, lost, now, events)
    zone = machine.zone

    sign_ready = (zone == "READ_SIGN" and sign is not None and sign["fully_visible"]
                  and sign["height_px"] >= C.READ_SIGN_START_SIGN_PX)
    cues = {"sign_read_ready": bool(sign_ready), "pause_point_ready": zone == "PAUSE_ZONE",
            "turn_point_ready": zone == "TURN_ZONE"}
    est_d, est_src = estimate_d(front, side, machine.corner_d)

    # --- annotations ---
    x0, y0, x1, y1 = C.SIGN_SEARCH
    annotations.append(ann("front", "rect", [(x0, y0), (x1, y1)], GRAY, 1))
    if sign is not None:
        d_txt = f"{sign['est_distance_in']:.0f}" if sign.get("est_distance_in") else "?"
        if zone == "CONTINUE_TRAVEL":       # seen, but not yet big enough to start READ_SIGN
            annotations.append(ann("front", "polyline", sign["corners"], GRAY, 1, f"SIGN far h={sign['height_px']:.0f}"))
        else:
            col = GREEN if sign["fully_visible"] else AMBER
            annotations.append(ann("front", "polyline", sign["corners"], col, 2,
                                   f"SIGN h={sign['height_px']:.0f} ~{d_txt}in"))
    # corner detector: straight-road model (gray), detected edges (green / red = opening), corner row
    if corner["_model"]:
        annotations.append(ann("front", "polyline_open", [(ml, y) for y, ml, mr in corner["_model"]], GRAY, 1))
        annotations.append(ann("front", "polyline_open", [(mr, y) for y, ml, mr in corner["_model"]], GRAY, 1))
    for y, xl, xr, lo, ro in corner["_edges"]:
        if xl is not None:
            annotations.append(ann("front", "point", [(xl, y)], RED if lo else GREEN, 1))
        if xr is not None:
            annotations.append(ann("front", "point", [(xr, y)], RED if ro else GREEN, 1))
    if machine.corner_row is not None:
        cdt = "?" if machine.corner_d is None else f"{machine.corner_d:.1f}"
        annotations.append(ann("front", "line", [(0, machine.corner_row), (C.FRAME_W - 1, machine.corner_row)],
                               MAGENTA, 2, f"corner d~{cdt}"))
    for (bx, by, bw, bh) in front["_cross_boxes"]:
        annotations.append(ann("front", "rect", [(bx, by), (bx + bw, by + bh)], ORANGE, 2))
    if front["crossroad_visible"]:
        r = front["crossroad_row"]
        annotations.append(ann("front", "line", [(0, r), (C.FRAME_W - 1, r)], ORANGE, 1, f"cross row {r:.0f}"))

    # side: cleaned road mask (semi-transparent), near band, fraction / peak / gate
    if side["_mask"] is not None:
        bits, shape, top = side["_mask"]
        a_ = ann("side", "mask", [(0, top), (C.FRAME_W, C.FRAME_H)], CYAN, 1)
        a_["data"], a_["shape"] = bits, shape
        annotations.append(a_)
    if side["_rejected"] is not None and side["_rejected"][3]:
        bits, shape, top, info, y0s = side["_rejected"]
        a_ = ann("side", "mask", [(0, top), (C.FRAME_W, C.FRAME_H)], RED, 1)
        a_["data"], a_["shape"] = bits, shape
        annotations.append(a_)
        sx, sy = C.FRAME_W / C.SIDE_SMALL[0], C.FRAME_H / C.SIDE_SMALL[1]
        for x, y, w, hh, t in info:
            annotations.append(ann("side", "text", [(x * sx + 4, (y + y0s) * sy + 18)], RED, 1, f"thin {t:.1f}"))
    annotations.append(ann("side", "line", [(0, C.SIDE_NEAR_TOP), (C.FRAME_W - 1, C.SIDE_NEAR_TOP)], GRAY, 1))
    for (bx, by, bw, bh) in side["_dash_boxes"]:
        annotations.append(ann("side", "rect", [(bx, by), (bx + bw, by + bh)], YELLOW, 1))
    for (bx, by, bw, bh) in side.get("_dash_rejected", []):
        if bw * bh < 0.25 * C.FRAME_W * C.FRAME_H:                     # skip huge grass blobs
            annotations.append(ann("side", "rect", [(bx, by), (bx + bw, by + bh)], RED, 1))
    xt = C.TURN_LINE_X * C.FRAME_W
    annotations.append(ann("side", "line", [(xt, C.SIDE_NEAR_TOP), (xt, C.FRAME_H - 1)], YELLOW, 1, f"turn x={C.TURN_LINE_X:.2f}"))
    if side["_line_seg"] is not None:
        sm_txt = "" if machine.line_x is None else f" (avg {machine.line_x:.2f})"
        annotations.append(ann("side", "line", side["_line_seg"], YELLOW, 2, f"line x={side['crossroad_line_x']:.2f}{sm_txt}"))
    gate = getattr(machine, "side_gate", False)
    annotations.append(ann("side", "text", [(10, C.SIDE_NEAR_TOP + 26)], WHITE, 2,
                           f"road {side['side_road_clean']:.2f}{' L' if side.get('side_road_left') else ''} peak {machine.side_peak:.2f} gate {'ON' if gate else 'OFF'}"))

    front_out = {k: v for k, v in front.items() if not k.startswith("_")}
    side_out = {k: v for k, v in side.items() if not k.startswith("_")}
    side_out["side_road_peak"] = round(machine.side_peak, 3)
    side_out["side_gate"] = bool(getattr(machine, "side_gate", False))
    return LocationResult(
        front_frame_id=front_id, side_frame_id=side_id, front_ts=front_ts, side_ts=side_ts,
        processing_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        zone=zone, zone_entered_ts=machine.entered, cues=cues,
        sign=None if sign is None else {k: sign[k] for k in (
            "bbox", "corners", "fully_visible", "clipped_left", "height_px",
            "est_distance_in", "confidence", "stable_frames")},
        front=front_out, side=side_out, est_d_in=est_d, est_d_source=est_src,
        annotations=annotations, events=events, zone_trigger=machine.zone_trigger,
        odo={"d_odo": None if machine.d_odo() is None else round(machine.d_odo(), 1),
             "travel_in": None if machine.travel_in is None else round(machine.travel_in, 1),
             "anchor": machine.odo_source},
        corner={"corner_row_left": corner["corner_row_left"], "corner_row_right": corner["corner_row_right"],
                "corner_row": machine.corner_row,
                "corner_d_est": None if machine.corner_d is None else round(machine.corner_d, 1)})


# --- Drawing (controller and replay; never called by the worker) ---

def draw_annotations(img, annotations, camera, scale=1.0, offset=(0, 0)):
    """Draw one camera's annotations onto img (in place), scaling raw coords."""
    ox, oy = offset
    fs = 0.45 if scale < 1 else 0.6
    for a in annotations:
        if a["camera"] != camera:
            continue
        pts = [(int(round(x * scale + ox)), int(round(y * scale + oy))) for x, y in a["pts"]]
        col, th = tuple(int(c) for c in a["color"]), a["thickness"]
        k = a["kind"]
        if k == "rect":
            cv2.rectangle(img, pts[0], pts[1], col, th)
        elif k == "line":
            cv2.line(img, pts[0], pts[1], col, th, cv2.LINE_AA)
        elif k == "polyline":
            cv2.polylines(img, [np.array(pts, np.int32)], True, col, th, cv2.LINE_AA)
        elif k == "polyline_open":
            cv2.polylines(img, [np.array(pts, np.int32)], False, col, th, cv2.LINE_AA)
        elif k == "mask":
            (x0m, y0m), (x1m, y1m) = pts
            m = np.unpackbits(np.frombuffer(a["data"], np.uint8))[:a["shape"][0] * a["shape"][1]]
            m = m.reshape(a["shape"]).astype(np.uint8)
            y0c, y1c, x0c, x1c = max(0, y0m), min(img.shape[0], y1m), max(0, x0m), min(img.shape[1], x1m)
            if y1c > y0c and x1c > x0c:
                mm = cv2.resize(m, (x1m - x0m, y1m - y0m), interpolation=cv2.INTER_NEAREST)
                mm = mm[y0c - y0m:y1c - y0m, x0c - x0m:x1c - x0m].astype(bool)
                roi = img[y0c:y1c, x0c:x1c]
                roi[mm] = (0.55 * roi[mm] + 0.45 * np.array(col)).astype(np.uint8)
        elif k == "point":
            cv2.circle(img, pts[0], max(1, th * 2), col, -1)
        if a.get("label"):
            px, py = pts[0]
            if k == "text":
                py = py
            elif k == "polyline":
                py = min(p[1] for p in pts) - 4
            else:
                py = py - 4 if py > 15 + oy else py + 14
            px = max(ox + 2, min(px, ox + int(C.FRAME_W * scale) - 90))
            cv2.putText(img, a["label"], (px, py), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, a["label"], (px, py), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1, cv2.LINE_AA)
