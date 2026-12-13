"""
sign_box_fit.py

Snap a sign box to the sign's printed BLACK FRAME, for drawing only (the reader's own box still feeds
the classifier, so reading is unchanged).

The reader's box comes from one of three sources: the frame itself ("ring", already tight), the white
face ("face") or the red STOP shape ("red"). Face/red boxes and boxes smoothed while the sign moves
can sit inside, outside or across the frame. Here each side is moved onto the outer edge of the
nearest dark line that has the white face directly inside it (a dark road band behind the board has
no face right inside it, so it is not taken). A side with no such line keeps its position.

    box = fit_frame_box(frame_bgr, (x0, y0, x1, y1))
"""

import cv2
import numpy as np

SEARCH_FRAC = 0.22        # look this far (of box w/h) inside and outside each side
SPAN_FRAC = 0.40          # use the central 40 % of the side (hands / clamps sit at corners)
DARK_FRAC_MIN = 0.55      # row/column counts as frame line when this much of the span is dark
FACE_FRAC_MIN = 0.50      # ... and this much of the span just inside it is white
FACE_GAP = (2, 6)         # px inside the line where the face is checked (after the line ends)


def _levels(gray, box):
    x0, y0, x1, y1 = box
    roi = gray[max(0, y0):y1, max(0, x0):x1]
    if roi.size < 100:
        return None
    lo, hi = np.percentile(roi, 5), np.percentile(roi, 85)
    if hi - lo < 40:                       # no contrast: nothing to snap to
        return None
    return lo + 0.40 * (hi - lo), lo + 0.75 * (hi - lo)


def _snap_side(prof_dark, prof_white_fn, coords, inward):
    """coords: candidate positions ordered from outside to inside. Returns the outer edge of the
    first dark run (from outside) with white face just inside it, or None."""
    run_start = None
    for k, c in enumerate(coords):
        d = prof_dark(c)
        if d >= DARK_FRAC_MIN:
            if run_start is None:
                run_start = c
        elif run_start is not None:
            end = coords[k - 1]
            if all(prof_white_fn(end + inward * g) >= FACE_FRAC_MIN for g in range(FACE_GAP[0], FACE_GAP[1] + 1, 2)):
                return run_start
            run_start = None
    return None


def fit_frame_box(frame_bgr, box):
    if box is None or frame_bgr is None:
        return box
    H, W = frame_bgr.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in box)
    w, h = x1 - x0, y1 - y0
    if w < 20 or h < 20:
        return box
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    lv = _levels(gray, (x0, y0, x1, y1))
    if lv is None:
        return box
    dark_thr, white_thr = lv
    sx, sy = int(SEARCH_FRAC * w), int(SEARCH_FRAC * h)
    cx0, cx1 = x0 + int((1 - SPAN_FRAC) / 2 * w), x1 - int((1 - SPAN_FRAC) / 2 * w)
    cy0, cy1 = y0 + int((1 - SPAN_FRAC) / 2 * h), y1 - int((1 - SPAN_FRAC) / 2 * h)

    def row_frac(y, thr, dark):
        if not 0 <= y < H:
            return 0.0
        r = gray[y, max(0, cx0):min(W, cx1)]
        return float(np.mean(r < thr if dark else r > thr)) if r.size else 0.0

    def col_frac(x, thr, dark):
        if not 0 <= x < W:
            return 0.0
        c = gray[max(0, cy0):min(H, cy1), x]
        return float(np.mean(c < thr if dark else c > thr)) if c.size else 0.0

    out = [x0, y0, x1, y1]
    top = _snap_side(lambda y: row_frac(y, dark_thr, True), lambda y: row_frac(y, white_thr, False),
                     list(range(y0 - sy, y0 + sy + 1)), +1)
    bot = _snap_side(lambda y: row_frac(y, dark_thr, True), lambda y: row_frac(y, white_thr, False),
                     list(range(y1 + sy, y1 - sy - 1, -1)), -1)
    lef = _snap_side(lambda x: col_frac(x, dark_thr, True), lambda x: col_frac(x, white_thr, False),
                     list(range(x0 - sx, x0 + sx + 1)), +1)
    rig = _snap_side(lambda x: col_frac(x, dark_thr, True), lambda x: col_frac(x, white_thr, False),
                     list(range(x1 + sx, x1 - sx - 1, -1)), -1)
    if top is not None:
        out[1] = top
    if bot is not None:
        out[3] = bot
    if lef is not None:
        out[0] = lef
    if rig is not None:
        out[2] = rig
    # sanity: never collapse or blow up the box
    nw, nh = out[2] - out[0], out[3] - out[1]
    if not (0.6 * w <= nw <= 1.5 * w and 0.6 * h <= nh <= 1.5 * h):
        return box
    return tuple(out)
