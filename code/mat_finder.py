"""
mat_finder.py

Find the black finish mat in a front frame without fixed colours (rooms differ: bright floor
behind the mat in the lab, dark patterned blue carpet in the exam room).

The mat is a large, flat (low-texture), low-saturation block straight ahead. Its FAR edge is the
first strong horizontal change (colour or texture) above that flat block. Method, on a 160x120
copy blurred a little:
  1. seed colour = median Lab of a patch in the centre column that is flat and not yellow,
     searched from the middle of the image downward (the mat is the first flat dark block
     below the background);
  2. mat mask = pixels within MAT_DIST of the seed colour AND locally flat; keep the connected
     component that holds the seed;
  3. far edge = top of that component in the centre columns; near edge = its bottom if it
     ends above the image bottom (road still in view); side edges per row for the outline.

    m = find_mat(frame_bgr)      # None or dict(far_row, near_row, rows, left, right, seed_row)
    draw_mat(frame_bgr, m, stop_row)   # outline, bold far edge, X at stop_row
"""

import cv2
import numpy as np

SW, SH = 160, 120               # work size (4x smaller than 640x480)
S = 4
MAT_DIST = 16.0                 # Lab distance to the seed colour that still counts as mat
FLAT_MAX = 9.0                  # local std (L) for "flat"
SEED_HALF = 6                   # seed patch half size (work px)
MIN_W_FRAC = 0.30               # mat must span this much of the width at its widest
MIN_ROWS = 6                    # ... and this many work rows
HORIZON_ROW = 14                # ignore anything above this work row (walls, furniture)

# rear-axle distance (in) for a raw image row: location_config.CORNER_D_TABLE fitted as
# d = A / (row - R0) + B  (fitted on rows 266-422; extrapolated above; used only to place the stop X)
_A, _R0, _B = 39487.3, -226.0, -40.44     # max error 0.6 in on the table


def row_to_d(row):
    return _A / max(1.0, row - _R0) + _B


def d_to_row(d):
    return _R0 + _A / max(0.5, d - _B)


def _yellow(hsv):
    return (hsv[..., 0] >= 15) & (hsv[..., 0] <= 40) & (hsv[..., 1] >= 90) & (hsv[..., 2] > 110)


def find_mat(frame):
    if frame is None:
        return None
    small = cv2.resize(frame, (SW, SH), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    L = lab[..., 0]
    mu = cv2.blur(L, (5, 5))
    sd = np.sqrt(np.maximum(0, cv2.blur(L * L, (5, 5)) - mu * mu))
    flat = sd < FLAT_MAX
    yel = cv2.dilate(_yellow(hsv).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    sat = hsv[..., 1]

    # 1. seed: first flat, dark-ish, unsaturated, non-yellow patch from the horizon down, centre column
    cx = SW // 2
    seed = None
    for y in range(HORIZON_ROW + SEED_HALF, SH - SEED_HALF, 2):
        p = (slice(y - SEED_HALF, y + SEED_HALF), slice(cx - 2 * SEED_HALF, cx + 2 * SEED_HALF))
        if flat[p].mean() > 0.9 and not yel[p].any() and np.median(sat[p]) < 90 and np.median(L[p]) < 150:
            seed = (y, np.median(lab[p].reshape(-1, 3), axis=0))
            break
    if seed is None:
        return None
    sy, ref = seed
    dist = np.sqrt(((lab - ref) ** 2).sum(axis=2))
    mask = ((dist < MAT_DIST) & (sd < FLAT_MAX * 1.6) & ~yel).astype(np.uint8)
    mask[:HORIZON_ROW] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lbl = cv2.connectedComponents(mask)
    k = lbl[sy, cx]
    if k == 0:
        return None
    comp = lbl == k
    cols = comp[:, cx - 20:cx + 20]
    rows_any = np.nonzero(cols.mean(axis=1) > 0.5)[0]
    if rows_any.size < MIN_ROWS:
        return None
    far, near = int(rows_any.min()), int(rows_any.max())
    widths = comp.sum(axis=1)
    if widths.max() < MIN_W_FRAC * SW:
        return None
    # the road is also dark and flat: a mat block must be wider than tall-ish and not the road
    # (the road narrows toward the top; the mat keeps a wide top edge)
    if widths[far:far + 3].mean() < 0.25 * SW:
        return None
    rows, left, right = [], [], []
    for y in range(far, near + 1, 2):
        xs = np.nonzero(comp[y])[0]
        if xs.size:
            rows.append(y * S + S // 2)
            left.append(int(xs.min()) * S)
            right.append(int(xs.max()) * S + S)
    return {"far_row": far * S, "near_row": None if near >= SH - 2 else near * S + S,
            "rows": rows, "left": left, "right": right, "seed_row": sy * S}


def draw_mat(img, m, stop_row=None, color=(255, 0, 255), far_color=(0, 255, 255)):
    """Outline (thin), far edge (bold, other colour), X at stop_row (raw image rows)."""
    if m is None or not m["rows"]:
        return img
    pts_l = list(zip(m["left"], m["rows"]))
    pts_r = list(zip(m["right"], m["rows"]))
    poly = np.array(pts_l + pts_r[::-1], np.int32)
    cv2.polylines(img, [poly], True, color, 2)
    y = m["far_row"]
    cv2.line(img, (m["left"][0], y), (m["right"][0], y), far_color, 5)
    if stop_row is not None and m["rows"][0] <= stop_row:
        i = min(range(len(m["rows"])), key=lambda j: abs(m["rows"][j] - stop_row))
        x = (m["left"][i] + m["right"][i]) // 2
        r = 14
        cv2.line(img, (x - r, int(stop_row) - r), (x + r, int(stop_row) + r), (0, 0, 255), 4)
        cv2.line(img, (x - r, int(stop_row) + r), (x + r, int(stop_row) - r), (0, 0, 255), 4)
    return img


ROBOT_CENTER_IN = 4.0           # robot centre is about this far ahead of the rear axle


def stop_row(m, stop_edge_row):
    """Image row of the ground point where the robot centre will be when it stops
    (the far edge has come down to stop_edge_row). None when that point is out of view."""
    if m is None:
        return None
    d = row_to_d(m["far_row"]) - row_to_d(stop_edge_row) + ROBOT_CENTER_IN
    r = d_to_row(d)
    return r if m["far_row"] < r < 475 else None
