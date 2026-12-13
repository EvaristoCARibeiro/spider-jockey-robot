#!/usr/bin/env python3
"""Sign Reader: standalone classifier for LEFT / RIGHT / STRAIGHT / STOP signs.

Watches a fixed rectangle (ROI) on the camera image and shows the label on the LCD.
Does not touch motors, the controller or robot_controller.py.

Usage:
    python3 sign_reader.py               # Pi Camera 3 (picamera2)
    python3 sign_reader.py --webcam 0    # laptop webcam
    python3 sign_reader.py --image a.png # classify one still image, print label
    python3 sign_reader.py --windowed    # do not go fullscreen

Keys: q/Esc quit, d debug, s save snap, p pause,
      arrows move ROI, [ ] shrink/grow ROI, w print ROI constants.
"""
import argparse
import os
import time
from collections import Counter, deque, namedtuple

import cv2
import numpy as np

# ============================== CONFIG ==============================
# ROI in normalized frame coordinates (fractions of width / height)
ROI_X0, ROI_X1 = 0.28, 0.75
ROI_Y0, ROI_Y1 = 0.42, 0.98

CAM_W, CAM_H = 640, 480
WIN_W, WIN_H = 800, 480          # LCD size
WIN_NAME = "Sign Reader"

# Step 0: presence gate
WHITE_V_MIN = 150                # "white-ish" = V above this...
WHITE_S_MAX = 80                 # ...and S below this
WHITE_FRAC_MIN = 0.25            # below this fraction of ROI -> NONE

# Step 1: STOP (red hexagon)
RED_H_LO, RED_H_HI = 10, 170     # H <= LO or H >= HI
RED_S_MIN, RED_V_MIN = 120, 70
STOP_AREA_MIN = 0.08             # fraction of ROI
STOP_SOLIDITY_MIN = 0.90
STOP_ASPECT = (1.0, 1.8)         # bbox w/h
STOP_POLY_EPS = 0.025            # approxPolyDP epsilon, fraction of perimeter
STOP_VERTS = (5, 8)

# Step 2: arrow extraction
DARK_FRAC = (0.03, 0.45)         # Otsu dark fraction must be inside this
FRAME_SPAN_MIN = 0.5             # border frame bbox must span this much of ROI w and h
ARROW_AREA = (0.04, 0.30)        # arrow area, fraction of ROI

# Step 3 / 4: axis and tip
AXIS_H_MIN = 1.3                 # aspect > this -> horizontal
AXIS_V_MAX = 0.95                # aspect < this -> vertical
END_FRAC = 0.10                  # outer 10% of columns/rows used for end thickness
TIP_RATIO_MIN = 1.5              # thick end / thin end must be at least this

# Step 5: smoothing
VOTE_N = 7
VOTE_K = 5
HOLD_SEC = 1.0

SNAP_DIR = "./snaps"

COLORS = {"STOP": (0, 0, 255), "LEFT": (0, 220, 0), "RIGHT": (0, 220, 0),
          "STRAIGHT": (0, 220, 0), "NONE": (150, 150, 150), "UNKNOWN": (0, 200, 255)}
SIGNS = ("LEFT", "RIGHT", "STRAIGHT", "STOP")
# ====================================================================

Result = namedtuple("Result", "label confidence debug")


def _empty_debug(shape):
    z = np.zeros(shape[:2], np.uint8)
    return {"red": z, "dark": z, "arrow": z}


def classify_sign(roi_bgr):
    """Pure classifier. roi_bgr: BGR crop. Returns Result(label, confidence, debug dict)."""
    if roi_bgr is None or roi_bgr.ndim != 3 or roi_bgr.shape[0] < 10 or roi_bgr.shape[1] < 10:
        return Result("NONE", 0.0, {})
    h, w = roi_bgr.shape[:2]
    roi_area = float(h * w)
    dbg = _empty_debug(roi_bgr.shape)

    # ---- Step 0: presence gate
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    white = (V > WHITE_V_MIN) & (S < WHITE_S_MAX)
    red = (((H <= RED_H_LO) | (H >= RED_H_HI)) & (S >= RED_S_MIN) & (V >= RED_V_MIN))
    red = red.astype(np.uint8) * 255
    k5 = np.ones((5, 5), np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, k5)
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, k5)
    dbg["red"] = red
    # The stop board's white area is partly covered by red, so count red as board too.
    board_frac = (np.count_nonzero(white) + np.count_nonzero(red)) / roi_area
    if np.count_nonzero(white) / roi_area < WHITE_FRAC_MIN and board_frac < WHITE_FRAC_MIN + 0.1:
        return Result("NONE", 0.0, dbg)

    # ---- Step 1: STOP
    cnts, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area >= STOP_AREA_MIN * roi_area:
            hull_area = cv2.contourArea(cv2.convexHull(c)) or 1.0
            solidity = area / hull_area
            _, _, bw, bh = cv2.boundingRect(c)
            aspect = bw / float(bh)
            verts = len(cv2.approxPolyDP(c, STOP_POLY_EPS * cv2.arcLength(c, True), True))
            if (solidity >= STOP_SOLIDITY_MIN and STOP_ASPECT[0] <= aspect <= STOP_ASPECT[1]
                    and STOP_VERTS[0] <= verts <= STOP_VERTS[1]):
                conf = min(1.0, (area / roi_area) / 0.20) * 0.5 + min(1.0, (solidity - 0.85) / 0.13) * 0.5
                return Result("STOP", float(np.clip(conf, 0, 1)), dbg)

    # ---- Step 2: arrow extraction
    gray = cv2.GaussianBlur(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dbg["dark"] = dark
    dark_frac = np.count_nonzero(dark) / roi_area
    if not (DARK_FRAC[0] <= dark_frac <= DARK_FRAC[1]):
        return Result("NONE", 0.0, dbg)

    cnts, hier = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return Result("NONE", 0.0, dbg)
    hier = hier[0]
    outer = [i for i in range(len(cnts)) if hier[i][3] == -1]
    rects = {i: cv2.boundingRect(cnts[i]) for i in outer}

    # Border frame: largest outer contour spanning most of the ROI and having a hole.
    # Prefer one that does not touch the ROI edge (dark road/grass around the board does).
    def touches_edge(i):
        x, y, bw, bh = rects[i]
        return x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1

    frame_i = None
    by_area = sorted(outer, key=lambda i: cv2.contourArea(cnts[i]), reverse=True)
    for want_edge in (False, True):
        for i in by_area:
            x, y, bw, bh = rects[i]
            if (touches_edge(i) == want_edge and hier[i][2] != -1
                    and bw >= FRAME_SPAN_MIN * w and bh >= FRAME_SPAN_MIN * h):
                frame_i = i
                break
        if frame_i is not None:
            break

    def area_ok(i):
        return ARROW_AREA[0] * roi_area <= cv2.contourArea(cnts[i]) <= ARROW_AREA[1] * roi_area

    cands = []
    if frame_i is not None:
        fx, fy, fw, fh = rects[frame_i]
        for i in outer:
            if i == frame_i or not area_ok(i):
                continue
            x, y, bw, bh = rects[i]
            if x > fx and y > fy and x + bw < fx + fw and y + bh < fy + fh:
                cands.append(i)
    if not cands:  # fallback: ignore anything touching the ROI edge
        for i in outer:
            x, y, bw, bh = rects[i]
            if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
                continue
            if area_ok(i):
                cands.append(i)
    if not cands:
        return Result("NONE", 0.0, dbg)
    ai = max(cands, key=lambda i: cv2.contourArea(cnts[i]))

    arrow_full = np.zeros((h, w), np.uint8)
    cv2.drawContours(arrow_full, cnts, ai, 255, -1)
    dbg["arrow"] = arrow_full
    x, y, bw, bh = rects[ai]
    m = arrow_full[y:y + bh, x:x + bw] > 0

    # ---- Step 3: axis
    aspect = bw / float(bh)
    if aspect > AXIS_H_MIN:
        prof = m.sum(axis=0).astype(float)          # thickness per column
        horizontal = True
    elif aspect < AXIS_V_MAX:
        prof = m.sum(axis=1).astype(float)          # thickness per row
        horizontal = False
    else:
        return Result("UNKNOWN", 0.0, dbg)

    # ---- Step 4: tip
    n = max(1, int(round(len(prof) * END_FRAC)))
    start, end = prof[:n].mean(), prof[-n:].mean()
    thin, thick = min(start, end), max(start, end)
    ratio = thick / max(thin, 1.0)
    if ratio < TIP_RATIO_MIN:
        return Result("UNKNOWN", 0.0, dbg)
    tip_at_start = start < end                     # left (horizontal) or top (vertical)

    if horizontal:
        label = "LEFT" if tip_at_start else "RIGHT"
    else:
        if not tip_at_start:
            return Result("UNKNOWN", 0.0, dbg)     # down arrow is not a sign
        label = "STRAIGHT"

    conf = float(np.clip((ratio - 1.0) / 2.0, 0.0, 1.0)) * 0.6 + 0.4
    mo = cv2.moments(m.astype(np.uint8), binaryImage=True)
    if mo["m00"] > 0:
        cpos = (mo["m10"] if horizontal else mo["m01"]) / mo["m00"]
        offset = cpos - ((bw if horizontal else bh) - 1) / 2.0
        if offset != 0 and (offset < 0) != tip_at_start:
            conf *= 0.5
    return Result(label, conf, dbg)


class Smoother:
    """5-of-7 vote; holds last stable label for HOLD_SEC, then NONE."""

    def __init__(self, n=VOTE_N, k=VOTE_K, hold=HOLD_SEC):
        self.votes = deque(maxlen=n)
        self.k, self.hold = k, hold
        self.stable = "NONE"
        self.last_ok = time.monotonic()
        self.top_count = 0

    def update(self, label, now=None):
        now = time.monotonic() if now is None else now
        self.votes.append(label)
        top, cnt = Counter(self.votes).most_common(1)[0]
        self.top_count = cnt
        if cnt >= self.k:
            self.stable = "NONE" if top == "UNKNOWN" else top
            self.last_ok = now
        elif now - self.last_ok > self.hold:
            self.stable = "NONE"
        return self.stable


# ---------------------------- I/O ----------------------------
class FrameSource:
    def __init__(self, args):
        self.kind, self.cam, self.img = None, None, None
        if args.image:
            self.kind = "image"
            self.img = cv2.imread(args.image)
            if self.img is None:
                raise SystemExit(f"cannot read {args.image}")
        elif args.webcam is not None:
            self.kind = "webcam"
            self.cam = cv2.VideoCapture(args.webcam)
            self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        else:
            from picamera2 import Picamera2
            self.kind = "picam"
            self.cam = Picamera2()
            # RGB888 in picamera2 is BGR in memory -> what OpenCV expects.
            cfg = self.cam.create_preview_configuration(main={"size": (CAM_W, CAM_H), "format": "RGB888"})
            self.cam.configure(cfg)
            self.cam.start()

    def read(self):
        if self.kind == "image":
            return self.img.copy()
        if self.kind == "webcam":
            ok, f = self.cam.read()
            return f if ok else None
        return self.cam.capture_array()

    def close(self):
        try:
            if self.kind == "webcam":
                self.cam.release()
            elif self.kind == "picam":
                self.cam.stop()
                self.cam.close()
        except Exception:
            pass


def open_camera(args):
    return FrameSource(args)


def roi_pixels(shape, roi):
    h, w = shape[:2]
    x0, x1, y0, y1 = roi
    return (int(round(x0 * w)), int(round(y0 * h)), int(round(x1 * w)), int(round(y1 * h)))


def _fit(img, W, H):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = min(W / img.shape[1], H / img.shape[0])
    r = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
    out = np.zeros((H, W, 3), np.uint8)
    oy, ox = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    out[oy:oy + r.shape[0], ox:ox + r.shape[1]] = r
    return out


def draw_overlay(frame, result, stable_label, fps, debug, roi_px, votes, paused=False):
    BAR = 80
    canvas = np.zeros((WIN_H, WIN_W, 3), np.uint8)
    cv2.putText(canvas, stable_label, (15, 62), cv2.FONT_HERSHEY_SIMPLEX, 2.2,
                COLORS.get(stable_label, (255, 255, 255)), 5, cv2.LINE_AA)
    status = f"{fps:4.1f} fps | raw {result.label} {result.confidence:.2f} | votes {votes}/{VOTE_N}"
    if paused:
        status += " | PAUSED"
    cv2.putText(canvas, status, (380, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, "q quit  d debug  s snap  p pause", (380, 60), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (140, 140, 140), 1, cv2.LINE_AA)

    view = frame.copy()
    x0, y0, x1, y1 = roi_px
    col = (0, 255, 0) if stable_label in SIGNS else (0, 255, 255)
    cv2.rectangle(view, (x0, y0), (x1, y1), col, 3)

    area_h = WIN_H - BAR
    if debug and result.debug:
        cam_w = 2 * WIN_W // 3
        canvas[BAR:, :cam_w] = _fit(view, cam_w, area_h)
        pw, ph = WIN_W - cam_w, area_h // 3
        for k, name in enumerate(("red", "dark", "arrow")):
            tile = _fit(result.debug.get(name, np.zeros((10, 10), np.uint8)), pw, ph)
            cv2.putText(tile, name, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            canvas[BAR + k * ph:BAR + (k + 1) * ph, cam_w:] = tile
    else:
        canvas[BAR:] = _fit(view, WIN_W, area_h)
    return canvas


def main():
    global ROI_X0, ROI_X1, ROI_Y0, ROI_Y1
    ap = argparse.ArgumentParser()
    ap.add_argument("--webcam", type=int, default=None)
    ap.add_argument("--image", default=None)
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--show", action="store_true", help="with --image, also show the window")
    args = ap.parse_args()

    src = open_camera(args)
    roi = [ROI_X0, ROI_X1, ROI_Y0, ROI_Y1]

    if args.image and not args.show:
        f = src.read()
        x0, y0, x1, y1 = roi_pixels(f.shape, roi)
        r = classify_sign(f[y0:y1, x0:x1])
        print(f"{r.label} {r.confidence:.2f}")
        return

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    if not args.windowed:
        cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.resizeWindow(WIN_NAME, WIN_W, WIN_H)

    sm = Smoother()
    debug = paused = False
    frame = None
    result = Result("NONE", 0.0, {})
    last_stable, fps, t_prev = None, 0.0, time.monotonic()
    try:
        while True:
            if not paused or frame is None:
                f = src.read()
                if f is None:
                    time.sleep(0.01)
                    continue
                if f.ndim == 3 and f.shape[2] == 4:
                    f = f[:, :, :3]
                frame = f
                roi_px = roi_pixels(frame.shape, roi)
                x0, y0, x1, y1 = roi_px
                result = classify_sign(frame[y0:y1, x0:x1])
                stable = sm.update(result.label)
                if stable != last_stable:
                    print(f"[{time.strftime('%H:%M:%S')}] {stable}", flush=True)
                    last_stable = stable
                now = time.monotonic()
                fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
                t_prev = now

            roi_px = roi_pixels(frame.shape, roi)
            cv2.imshow(WIN_NAME, draw_overlay(frame, result, sm.stable, fps, debug,
                                              roi_px, sm.top_count, paused))
            key = cv2.waitKeyEx(1)
            k8 = key & 0xFF if key != -1 else -1
            if k8 in (ord("q"), 27):
                break
            elif k8 == ord("d"):
                debug = not debug
            elif k8 == ord("p"):
                paused = not paused
            elif k8 == ord("s"):
                os.makedirs(SNAP_DIR, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
                x0, y0, x1, y1 = roi_px
                cv2.imwrite(f"{SNAP_DIR}/{ts}_{result.label}_frame.png", frame)
                cv2.imwrite(f"{SNAP_DIR}/{ts}_{result.label}_roi.png", frame[y0:y1, x0:x1])
                print(f"saved {SNAP_DIR}/{ts}_{result.label}_*.png")
            elif k8 == ord("w"):
                print(f"ROI_X0, ROI_X1 = {roi[0]:.2f}, {roi[1]:.2f}\nROI_Y0, ROI_Y1 = {roi[2]:.2f}, {roi[3]:.2f}")
            elif k8 in (ord("["), ord("]")):
                d = -0.01 if k8 == ord("[") else 0.01
                roi = [roi[0] - d, roi[1] + d, roi[2] - d, roi[3] + d]
            elif key in (65361, 2424832, 81):   # left
                roi[0] -= 0.01; roi[1] -= 0.01
            elif key in (65363, 2555904, 83):   # right
                roi[0] += 0.01; roi[1] += 0.01
            elif key in (65362, 2490368, 82):   # up
                roi[2] -= 0.01; roi[3] -= 0.01
            elif key in (65364, 2621440, 84):   # down
                roi[2] += 0.01; roi[3] += 0.01
            roi = [min(max(v, 0.0), 1.0) for v in roi]
            if roi[1] - roi[0] < 0.05 or roi[3] - roi[2] < 0.05:
                roi = [ROI_X0, ROI_X1, ROI_Y0, ROI_Y1]
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
