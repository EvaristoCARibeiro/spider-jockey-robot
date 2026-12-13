"""
finish_detect.py

End of the course: the finish mat is a mat flipped upside down (grey rubber backing). On the front
camera it is about as bright as the road, but grey / blue-grey with low saturation, with no yellow
dashes and no navy road.

mat_score(frame) = share of the bottom-centre of the image that looks like mat (0..1).
Tuned on capture 20261210_172938 (mat 0.6-1.0) against every older capture, both rooms
(road, grass, carpet, floor: max 0.41).

    fd = FinishDetector()
    if fd.update(front_frame): ...   # True once MAT_STREAK frames in a row look like the mat
"""

import cv2
import numpy as np

ROI = (336, 480, 120, 520)     # y0, y1, x0, x1 of a 640x480 frame: bottom 30%, centre
MAT_MIN = 0.60                 # mat share needed
YELLOW_MAX = 0.002             # any centre-line dash in view -> not the mat
NAVY_MAX = 0.35                # mostly road in view -> not the mat
MAT_STREAK = 3                 # frames in a row


def mat_stats(frame):
    y0, y1, x0, x1 = ROI
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mid = (V > 40) & (V < 175)
    blue_grey = (H >= 95) & (H <= 150)
    mat = ((S < 60) & mid & (blue_grey | (S < 20))).mean()
    yellow = ((H >= 15) & (H <= 40) & (S >= 90) & (V > 120)).mean()
    navy = ((H >= 100) & (H <= 135) & (S >= 60)).mean()
    return float(mat), float(yellow), float(navy)


def looks_like_mat(frame):
    mat, yellow, navy = mat_stats(frame)
    return mat > MAT_MIN and yellow < YELLOW_MAX and navy < NAVY_MAX


class FinishDetector:
    def __init__(self):
        self.streak = 0
        self.last = (0.0, 0.0, 0.0)

    def reset(self):
        self.streak = 0

    def update(self, frame):
        if frame is None:
            return False
        self.last = mat_stats(frame)
        mat, yellow, navy = self.last
        self.streak = self.streak + 1 if (mat > MAT_MIN and yellow < YELLOW_MAX and navy < NAVY_MAX) else 0
        return self.streak >= MAT_STREAK


if __name__ == "__main__":
    import glob
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("/home/ndrobotics/captures/2026*"))[-1]
    fd = FinishDetector()
    for f in sorted(glob.glob(f"{d}/*_front_raw.png")):
        hit = fd.update(cv2.imread(f))
        m, y, n = fd.last
        print(f"{f.split('/')[-1][:4]} mat {m:.2f} yel {y:.3f} navy {n:.2f} streak {fd.streak}{'  FINISH' if hit else ''}")


# --- approach (added after run 20261210_174607) -----------------------------------------------
# The centre line ends where the finish mat starts, so the road-end logic used to fire first.
# The middle band of the image (rows 240-336) sees the mat ~1 s before the bottom band does.
AHEAD_ROI = (240, 336, 120, 520)
AHEAD_STREAK = 2
FINISH_EDGE_ROW = 300         # stop when the mat's far edge is this low in the image (manual stops: 283 / 311)
EDGE_BOTTOM_ROWS = 10         # bottom rows that must be mat before the far edge is measured


def _stats_in(frame, roi):
    y0, y1, x0, x1 = roi
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mat = ((S < 60) & (V > 40) & (V < 175) & (((H >= 95) & (H <= 150)) | (S < 20))).mean()
    yellow = ((H >= 15) & (H <= 40) & (S >= 90) & (V > 120)).mean()
    navy = ((H >= 100) & (H <= 135) & (S >= 60)).mean()
    return float(mat), float(yellow), float(navy)


def mat_ahead_loose(frame):
    """Single-frame check used only when the centre line has just ended. Same strict rule as the
    approach trigger: a looser one matched the greyish road in the 4 pm light (exam conditions)."""
    mat, yellow, navy = _stats_in(frame, AHEAD_ROI)
    return mat > MAT_MIN and yellow < YELLOW_MAX and navy < NAVY_MAX


def far_edge_row(frame):
    """Row of the mat's far edge (mat block touching the bottom of the image), or None."""
    hsv = cv2.cvtColor(frame[:, 120:520], cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    rows = ((S < 60) & (V > 40) & (V < 175) & (((H >= 95) & (H <= 150)) | (S < 20))).mean(axis=1)
    h = rows.shape[0]
    if rows[h - EDGE_BOTTOM_ROWS:].mean() < 0.5:
        return None
    y = h - 1
    while y > 4 and rows[y - 4:y].mean() > 0.5:
        y -= 4
    return y


class AheadDetector(FinishDetector):
    """Mat in the middle band for AHEAD_STREAK frames: start the finish approach."""

    def update(self, frame):
        if frame is None:
            return False
        self.last = _stats_in(frame, AHEAD_ROI)
        mat, yellow, navy = self.last
        self.streak = self.streak + 1 if (mat > MAT_MIN and yellow < YELLOW_MAX and navy < NAVY_MAX) else 0
        return self.streak >= AHEAD_STREAK
