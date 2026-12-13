"""
hud_canvas.py

Blocky layout, camera part (main process, OpenCV): full-screen front camera through a
display_view.ViewTransform, geometry overlays mapped into screen space, off-screen chevrons and the
side-camera "webcam" inset. The HUD chrome (hotbar, hearts, text, title, chat) is drawn by ui_hud.py.

Display-only: the input frames are never modified (render() and the inset read them, then draw on
new images). Perception keeps using the raw frames.

    canvas = compose_blocky_canvas(front_raw, side_raw, overlays, view, side_view, state)
"""

import cv2
import numpy as np

from display_view import ViewTransform

SCREEN_W, SCREEN_H = 800, 480
INSET_W_FRAC = 0.24
INSET_MARGIN = 8
WHITE, DARK = (255, 255, 255), (55, 55, 55)          # BGR (#373737)
RED, GREEN, BLUE = (0, 0, 255), (0, 255, 0), (255, 120, 0)
ORANGE, MAGENTA, YELLOW = (0, 140, 255), (255, 0, 255), (0, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _p(view, x, y):
    sx, sy = view.src_to_dst(x, y)
    return int(round(sx)), int(round(sy))


def _label(img, txt, org, color, scale=0.45):
    x = max(2, min(int(org[0]), SCREEN_W - 8 * len(txt) - 2))
    y = max(14, min(int(org[1]), SCREEN_H - 4))
    cv2.putText(img, txt, (x, y), FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, (x, y), FONT, scale, color, 1, cv2.LINE_AA)


def _x_marker(img, c, color, r=6):
    cv2.line(img, (c[0] - r, c[1] - r), (c[0] + r, c[1] + r), color, 2, cv2.LINE_AA)
    cv2.line(img, (c[0] - r, c[1] + r), (c[0] + r, c[1] - r), color, 2, cv2.LINE_AA)


def chevron(img, view, x, y, label, color=YELLOW):
    """Small chevron at the screen edge pointing at an off-screen source point (x, y)."""
    sx, sy = view.src_to_dst(x, y)
    cx = min(max(sx, 14), SCREEN_W - 14)
    cy = min(max(sy, 14), SCREEN_H - 14)
    dx, dy = sx - cx, sy - cy
    n = max(1e-6, (dx * dx + dy * dy) ** 0.5)
    ux, uy = dx / n, dy / n
    tip = (int(cx + ux * 10), int(cy + uy * 10))
    base = (cx - ux * 4, cy - uy * 4)
    left = (int(base[0] - uy * 9), int(base[1] + ux * 9))
    right = (int(base[0] + uy * 9), int(base[1] - ux * 9))
    pts = np.array([tip, left, right], np.int32)
    cv2.fillPoly(img, [pts], color)
    cv2.polylines(img, [pts], True, (0, 0, 0), 1, cv2.LINE_AA)
    if label:
        _label(img, label, (cx - ux * 30 - 20, cy - uy * 30 + 4), color)


def _box_overlay(img, view, box, color, label=None, thick=2):
    """Source-space box (x0, y0, x1, y1): drawn mapped, or a chevron if fully outside the crop."""
    x0, y0, x1, y1 = box
    corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
    if not any(view.is_visible(x, y) for x, y in corners):
        chevron(img, view, (x0 + x1) / 2, (y0 + y1) / 2, label, color)
        return
    cv2.rectangle(img, _p(view, x0, y0), _p(view, x1, y1), color, thick)
    if label:
        a = _p(view, x0, y0)
        _label(img, label, (a[0], a[1] - 4), color)


def draw_lane(img, view, ov, debug):
    line = ov.get("line")
    h = ov.get("frame_h", 480)
    cx = ov.get("center_x")
    if cx is not None:              # centre guide (always)
        cv2.line(img, _p(view, cx, 0), _p(view, cx, h), WHITE, 1)
    if line is not None:            # fitted lane line (always)
        m, b = line
        y0 = ov.get("roi_top", int(0.4 * h))
        cv2.line(img, _p(view, m * y0 + b, y0), _p(view, m * (h - 1) + b, h - 1), RED, 3, cv2.LINE_AA)
    if not debug:
        return
    ly = ov.get("lookahead_y")
    if cx is not None and ly is not None:
        cv2.line(img, _p(view, cx - 20, ly), _p(view, cx + 20, ly), WHITE, 2)
    sa = ov.get("search_area")
    if sa is not None:
        cv2.polylines(img, [np.array([_p(view, x, y) for x, y in sa], np.int32)], True, BLUE, 2)
    for x, y in ov.get("centers") or []:
        cv2.circle(img, _p(view, x, y), 5, GREEN, -1)
    rej = ov.get("rejected") or {}
    for b in rej.get("crossroad", []):
        bx, by, bw, bh = b["box"]
        cv2.rectangle(img, _p(view, bx, by), _p(view, bx + bw, by + bh), ORANGE, 2)
    for x, y in rej.get("outliers", []):
        _x_marker(img, _p(view, x, y), RED)
    for x, y in rej.get("offroad", []):
        _x_marker(img, _p(view, x, y), MAGENTA)


def draw_location(img, view, annotations, debug):
    """Location annotations (front camera), mapped. Normal mode: only the sign outline once READ_SIGN."""
    for a in annotations or []:
        if a.get("camera") != "front":
            continue
        k, lab = a["kind"], a.get("label")
        far_sign = k == "polyline" and lab and lab.startswith("SIGN far")
        is_sign = k == "polyline" and lab and lab.startswith("SIGN")
        if not debug and not (is_sign and not far_sign):
            continue
        col = tuple(int(c) for c in a["color"])
        pts_src = a["pts"]
        if k in ("polyline", "rect") and not any(view.is_visible(x, y) for x, y in pts_src):
            xs, ys = [p[0] for p in pts_src], [p[1] for p in pts_src]
            chevron(img, view, sum(xs) / len(xs), sum(ys) / len(ys), lab, col)
            continue
        pts = [_p(view, x, y) for x, y in pts_src]
        th = max(1, int(a.get("thickness", 1)))
        if k == "rect":
            cv2.rectangle(img, pts[0], pts[1], col, th)
        elif k == "line":
            cv2.line(img, pts[0], pts[1], col, th, cv2.LINE_AA)
        elif k in ("polyline", "polyline_open"):
            cv2.polylines(img, [np.array(pts, np.int32)], k == "polyline", col, th, cv2.LINE_AA)
        elif k == "point":
            cv2.circle(img, pts[0], 3, col, -1)
        if lab and k != "text":
            x, y = pts[0]
            if k == "polyline":
                y = min(p[1] for p in pts) - 4
            _label(img, lab, (x, y - 4 if y > 20 else y + 14), col)


def draw_side_inset(img, side_raw, side_view_cache, side_text, live):
    """Top-right webcam-style inset; the side frame is fitted inside (never cropped)."""
    w = int(SCREEN_W * INSET_W_FRAC)
    h = int(round(w * 3 / 4)) if side_raw is None else int(round(w * side_raw.shape[0] / side_raw.shape[1]))
    x0, y0 = SCREEN_W - INSET_MARGIN - w, INSET_MARGIN
    if side_raw is None:
        inset = np.full((h, w, 3), 40, np.uint8)
        cv2.putText(inset, "SIDE: NO SIGNAL", (10, h // 2 + 5), FONT, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    else:
        v = side_view_cache.get(side_raw.shape) if side_view_cache else ViewTransform(
            side_raw.shape[1], side_raw.shape[0], w, h, "fit")
        inset = v.render(side_raw)
    img[y0:y0 + h, x0:x0 + w] = inset
    cv2.rectangle(img, (x0 - 3, y0 - 3), (x0 + w + 2, y0 + h + 2), WHITE, 3)        # 3 px white
    cv2.rectangle(img, (x0 - 5, y0 - 5), (x0 + w + 4, y0 + h + 4), DARK, 2)         # 2 px dark outside
    if side_text:
        _label(img, side_text, (x0 + 4, y0 + 14), WHITE, 0.42)
    if live and side_raw is not None:
        cv2.circle(img, (x0 + w - 40, y0 + h - 10), 4, RED, -1)
        cv2.putText(img, "SIDE", (x0 + w - 32, y0 + h - 5), FONT, 0.4, WHITE, 1, cv2.LINE_AA)
    return (x0 - 5, y0 - 5, w + 10, h + 10)


def compose_blocky_canvas(front_raw, side_raw, ov, view, side_view_cache=None, state=None):
    """(480, 800, 3) canvas: front through `view`, overlays in screen space, side inset."""
    state = state or {}
    debug = bool(state.get("debug"))
    canvas = view.render(front_raw)
    if front_raw is None:
        cv2.putText(canvas, "FRONT CAMERA: NO SIGNAL", (230, 250), FONT, 0.8, RED, 2, cv2.LINE_AA)
    else:
        draw_lane(canvas, view, ov, debug)
        draw_location(canvas, view, ov.get("loc_annotations"), debug)
        sb = ov.get("sign_box")                    # reader box while reading (always)
        if sb is not None:
            _box_overlay(canvas, view, sb, YELLOW, ov.get("sign_label"))
    draw_side_inset(canvas, side_raw, side_view_cache, ov.get("side_text"), state.get("side_live", True))
    return canvas
