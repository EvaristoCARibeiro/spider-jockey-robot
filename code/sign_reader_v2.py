#!/usr/bin/env python3
"""Sign Reader v2: finds and tracks the sign board anywhere in the frame,
classifies it with the unchanged v1 classify_sign(), and says it out loud.

No motor / controller code. Classical OpenCV + NumPy only.

Usage:
    python3 sign_reader_v2.py                  # Pi Camera 3
    python3 sign_reader_v2.py --webcam 0
    python3 sign_reader_v2.py --image snap.png # finder + classifier on a still, prints box + label
    python3 sign_reader_v2.py --no-audio --windowed

Keys: q/Esc quit, d debug, s snap, p pause, m mute, t speaker test, r reset tracker.
"""
import argparse
import os
import shutil
import subprocess
import time
from collections import namedtuple

import cv2
import numpy as np

# v1 classifier and helpers, used unchanged.
from sign_reader import (COLORS, SIGNS, VOTE_N, RED_H_LO, RED_H_HI, RED_S_MIN, RED_V_MIN,
                         WHITE_V_MIN, WHITE_S_MAX, STOP_SOLIDITY_MIN, STOP_ASPECT,
                         STOP_POLY_EPS, STOP_VERTS, FrameSource, Result, Smoother,
                         classify_sign, _fit)

# ============================== CONFIG ==============================
WIN_W, WIN_H = 800, 480
WIN_NAME = "Sign Reader v2"

# ---- Finder
FIND_SCALE = 0.5            # detect at 320x240
BOARD_AREA_MIN, BOARD_AREA_MAX = 0.03, 0.60
BOARD_FILL_MIN = 0.75
BOARD_ASPECT_MIN, BOARD_ASPECT_MAX = 0.6, 1.6
BOARD_WIDTH_MIN = 0.12      # of frame width
CONTENT_DARK_MIN, CONTENT_DARK_MAX = 0.03, 0.45
CONTENT_DARK_GRAY_MAX = 110 # a "dark" content pixel must also be darker than this
                            # (stops Otsu splitting a blank white patch in half)
CONTENT_RED_MIN = 0.10
STOP_FALLBACK_AREA_MIN = 0.01
STOP_FALLBACK_GROW = 0.25
SCORE_W = dict(size=1.0, square=0.5, content=1.0, continuity=1.5, bottom=0.2)
SIZE_CAP = 0.40             # size score saturates at 40% of frame width
CONTENT_TARGET = 0.10       # content score saturates at 10% dark/red

# ---- Crop
CROP_PAD = 0.05
CROP_LONG_SIDE = 300
CROP_MIN_SIDE = 40          # smaller crop (full res) -> NONE

# ---- Tracker
CAND_CONFIRM_FRAMES = 3
CAND_IOU = 0.5
LOCK_IOU = 0.3
JUMP_CONFIRM_FRAMES = 3
NEW_BOARD_IOU = 0.1         # jump below this resets the vote buffer
EMA_ALPHA = 0.4
COAST_SEC = 0.5

# ---- Audio
SOUNDS_DIR = "./sounds"
WAV_FILES = {w: os.path.join(SOUNDS_DIR, f"{w}.wav") for w in ("left", "right", "straight", "stop")}
TTS_CACHE_DIR = os.path.join(SOUNDS_DIR, "sign_tts")
ANNOUNCE_GAP = 1.0          # min seconds between announcements (STOP ignores it)
REARM_NONE_SEC = 1.5        # NONE this long before the same sign is spoken again

# Professor's TTS hook: usb_sound_controller.USB_SoundController.play_text_to_speech
# renders with Festival:  text2wave -scale 2.0 -o out.wav  <<< "word".
# Running text2wave on every announcement takes ~1 s, which misses the 0.6 s target,
# so the professor backend renders each word once at startup with the exact same
# command and plays the cached WAVs (interruptible).
PROFESSOR_TTS = ["text2wave", "-scale", "2.0", "-o"]

SNAP_DIR = "./snaps"
# ====================================================================

Candidate = namedtuple("Candidate", "box score reason ok")   # box = (x0, y0, x1, y1) full-res


def iou(a, b):
    if a is None or b is None:
        return 0.0
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _red_mask(hsv):
    H, S, V = cv2.split(hsv)
    m = (((H <= RED_H_LO) | (H >= RED_H_HI)) & (S >= RED_S_MIN) & (V >= RED_V_MIN)).astype(np.uint8) * 255
    k = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def _white_mask(hsv):
    H, S, V = cv2.split(hsv)
    m = ((V > WHITE_V_MIN) & (S < WHITE_S_MAX)).astype(np.uint8) * 255
    k = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def find_sign_box(frame_bgr, prev_box=None, masks=None):
    """Pure. Returns candidates (accepted ones first, best score first, then rejected ones).
    prev_box (full-res) adds the continuity bonus. If masks is a dict, debug masks are put in it."""
    if frame_bgr is None or frame_bgr.ndim != 3 or min(frame_bgr.shape[:2]) < 20:
        return []
    FH, FW = frame_bgr.shape[:2]
    small = cv2.resize(frame_bgr, None, fx=FIND_SCALE, fy=FIND_SCALE, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    fa = float(h * w)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    white, red = _white_mask(hsv), _red_mask(hsv)
    if masks is not None:
        masks["white"], masks["red_full"] = white, red

    def content(x, y, bw, bh):
        g = gray[y:y + bh, x:x + bw]
        if g.size < 25:
            return 0.0, 0.0
        t, _ = cv2.threshold(cv2.GaussianBlur(g, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark = np.count_nonzero(g < min(t, CONTENT_DARK_GRAY_MAX)) / float(g.size)
        rd = np.count_nonzero(red[y:y + bh, x:x + bw]) / float(g.size)
        return dark, rd

    def to_full(x0, y0, x1, y1):
        s = 1.0 / FIND_SCALE
        return (int(max(0, x0 * s)), int(max(0, y0 * s)), int(min(FW, x1 * s)), int(min(FH, y1 * s)))

    def score(x, y, bw, bh, dark, rd, box_full):
        aspect = bw / float(bh)
        sc = SCORE_W["size"] * min(bw / float(w), SIZE_CAP) / SIZE_CAP
        sc += SCORE_W["square"] * max(0.0, 1.0 - abs(np.log(aspect)) / np.log(1.6))
        sc += SCORE_W["content"] * min(max(dark, rd) / CONTENT_TARGET, 1.0)
        sc += SCORE_W["continuity"] * iou(box_full, prev_box)
        if y + bh > h / 2:
            sc += SCORE_W["bottom"]
        return sc

    good, bad = [], []
    cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 0.005 * fa:
            continue                                   # noise, not even worth listing
        x, y, bw, bh = cv2.boundingRect(c)
        box_full = to_full(x, y, x + bw, y + bh)
        (_, (rw, rh), _) = cv2.minAreaRect(c)
        fill = area / max(rw * rh, 1.0)
        aspect = bw / float(bh)
        reason = None
        if area < BOARD_AREA_MIN * fa:
            reason = "too small"
        elif area > BOARD_AREA_MAX * fa:
            reason = "too big"
        elif bw < BOARD_WIDTH_MIN * w:
            reason = "too narrow"
        elif fill < BOARD_FILL_MIN:
            reason = f"fill {fill:.2f}"
        elif not (BOARD_ASPECT_MIN <= aspect <= BOARD_ASPECT_MAX):
            reason = f"aspect {aspect:.2f}"
        if reason:
            bad.append(Candidate(box_full, 0.0, reason, False))
            continue
        dark, rd = content(x, y, bw, bh)
        if not (CONTENT_DARK_MIN <= dark <= CONTENT_DARK_MAX or rd >= CONTENT_RED_MIN):
            bad.append(Candidate(box_full, 0.0, f"no content d{dark:.2f} r{rd:.2f}", False))
            continue
        good.append(Candidate(box_full, score(x, y, bw, bh, dark, rd, box_full),
                              f"white d{dark:.2f} r{rd:.2f}", True))

    # Stop fallback: red hexagon anywhere in the frame.
    cnts, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        area = cv2.contourArea(c)
        if area < STOP_FALLBACK_AREA_MIN * fa:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1.0)
        aspect = bw / float(bh)
        verts = len(cv2.approxPolyDP(c, STOP_POLY_EPS * cv2.arcLength(c, True), True))
        gx, gy = int(bw * STOP_FALLBACK_GROW), int(bh * STOP_FALLBACK_GROW)
        x0, y0, x1, y1 = max(0, x - gx), max(0, y - gy), min(w, x + bw + gx), min(h, y + bh + gy)
        box_full = to_full(x0, y0, x1, y1)
        if not (solidity >= STOP_SOLIDITY_MIN and STOP_ASPECT[0] <= aspect <= STOP_ASPECT[1]
                and STOP_VERTS[0] <= verts <= STOP_VERTS[1]):
            bad.append(Candidate(box_full, 0.0, f"red: sol {solidity:.2f} asp {aspect:.2f} v{verts}", False))
            continue
        # Skip if a white-face candidate already contains this red blob.
        if any(iou(box_full, g.box) > 0.3 for g in good):
            continue
        rd = area / float((x1 - x0) * (y1 - y0))
        good.append(Candidate(box_full, score(x0, y0, x1 - x0, y1 - y0, 0.0, rd, box_full),
                              "red fallback", True))

    good.sort(key=lambda c: c.score, reverse=True)
    return good + bad


def crop_for_classifier(frame_bgr, box):
    """Pure. Pad by CROP_PAD, clip, resize so the long side is CROP_LONG_SIDE. None if degenerate."""
    if box is None:
        return None
    FH, FW = frame_bgr.shape[:2]
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * CROP_PAD, (y1 - y0) * CROP_PAD
    x0, y0 = int(max(0, x0 - px)), int(max(0, y0 - py))
    x1, y1 = int(min(FW, x1 + px)), int(min(FH, y1 + py))
    if x1 - x0 < CROP_MIN_SIDE or y1 - y0 < CROP_MIN_SIDE:
        return None
    crop = frame_bgr[y0:y1, x0:x1]
    s = CROP_LONG_SIDE / float(max(crop.shape[:2]))
    return cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


class BoxTracker:
    SEARCHING, CANDIDATE, LOCKED = "SEARCHING", "CANDIDATE", "LOCKED"

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = self.SEARCHING
        self.box = None             # smoothed float box while LOCKED, raw box while CANDIDATE
        self.count = 0
        self.jump_box, self.jump_count = None, 0
        self.last_seen = 0.0

    @property
    def int_box(self):
        return None if self.box is None else tuple(int(round(v)) for v in self.box)

    def update(self, cands, now):
        """cands: accepted candidates, best first. Returns True if the vote buffer should be reset."""
        reset_votes = False
        if self.state == self.SEARCHING:
            if cands:
                self.state, self.box, self.count = self.CANDIDATE, cands[0].box, 1
        elif self.state == self.CANDIDATE:
            if not cands:
                self.reset()
            else:
                m = next((c for c in cands if iou(c.box, self.box) >= CAND_IOU), None)
                if m:
                    self.box, self.count = m.box, self.count + 1
                else:
                    self.box, self.count = cands[0].box, 1
                if self.count >= CAND_CONFIRM_FRAMES:
                    self.state, self.last_seen = self.LOCKED, now
                    self.box = tuple(float(v) for v in self.box)
                    reset_votes = True
        else:  # LOCKED
            m = next((c for c in cands if iou(c.box, self.box) >= LOCK_IOU), None)
            if m:
                a = EMA_ALPHA
                self.box = tuple(a * n + (1 - a) * o for n, o in zip(m.box, self.box))
                self.last_seen, self.jump_box, self.jump_count = now, None, 0
            elif cands:
                top = cands[0].box
                if self.jump_box is not None and iou(top, self.jump_box) >= CAND_IOU:
                    self.jump_count += 1
                else:
                    self.jump_count = 1
                self.jump_box = top
                if self.jump_count >= JUMP_CONFIRM_FRAMES:
                    reset_votes = iou(top, self.box) < NEW_BOARD_IOU
                    self.box = tuple(float(v) for v in top)
                    self.last_seen, self.jump_box, self.jump_count = now, None, 0
            if self.state == self.LOCKED and now - self.last_seen > COAST_SEC:
                self.reset()
        return reset_votes


class Speaker:
    """Non-blocking speech. say(word) never blocks; on_stable(label) applies the announce rules."""

    def __init__(self, backend="auto", device=None, allow_espeak=False, enabled=True):
        self.device, self.proc, self.backend, self.files = device, None, "none", {}
        self.muted = False
        self.last_spoken, self.last_time, self.rearmed, self.none_since = None, -1e9, True, None
        self._pg = None
        if not enabled:
            print("audio: disabled (--no-audio)")
            return
        order = {"auto": ["professor", "wav"], "professor": ["professor"],
                 "wav": ["wav"], "pygame": ["pygame"]}[backend]
        if allow_espeak:
            order.append("espeak")
        for b in order:
            ok, why = getattr(self, "_init_" + b)()
            if ok:
                self.backend = b
                print(f"audio: using {b}" + (f" ({why})" if why else ""))
                return
            print(f"audio: {b} unavailable: {why}")
        print("audio: none (program continues without sound)")

    # ---- backends
    def _init_professor(self):
        if not shutil.which(PROFESSOR_TTS[0]):
            return False, f"{PROFESSOR_TTS[0]} not found"
        if not shutil.which("aplay"):
            return False, "aplay not found"
        os.makedirs(TTS_CACHE_DIR, exist_ok=True)
        files = {}
        for word in WAV_FILES:
            path = os.path.join(TTS_CACHE_DIR, f"{word}.wav")
            if not os.path.exists(path):
                r = subprocess.run(PROFESSOR_TTS + [path], input=word + "\n", text=True,
                                   capture_output=True, timeout=20)
                if r.returncode != 0 or not os.path.exists(path):
                    return False, f"text2wave failed for '{word}'"
            files[word] = path
        self.files = files
        return True, f"cached in {TTS_CACHE_DIR}"

    def _init_wav(self):
        missing = [p for p in WAV_FILES.values() if not os.path.exists(p)]
        if missing:
            return False, "missing " + ", ".join(missing)
        if not shutil.which("aplay"):
            return False, "aplay not found"
        self.files = dict(WAV_FILES)
        return True, ""

    def _init_pygame(self):
        missing = [p for p in WAV_FILES.values() if not os.path.exists(p)]
        if missing:
            return False, "missing " + ", ".join(missing)
        try:
            import pygame
            pygame.mixer.init()
            self._pg = {w: pygame.mixer.Sound(p) for w, p in WAV_FILES.items()}
            self._pgmod = pygame
            return True, ""
        except Exception as e:
            return False, str(e)

    def _init_espeak(self):
        if shutil.which("espeak-ng"):
            return True, ""
        return False, "espeak-ng not installed"

    # ---- playback
    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = None
        if self._pg:
            self._pgmod.mixer.stop()

    def say(self, word):
        if self.muted:
            print(f"[muted] would say: {word}")
            return
        if self.backend == "none":
            return
        self.stop()                    # newer word always cuts off the older one
        try:
            if self.backend in ("professor", "wav"):
                cmd = ["aplay", "-q"] + (["-D", self.device] if self.device else []) + [self.files[word]]
                self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif self.backend == "pygame":
                self._pg[word].play()
            elif self.backend == "espeak":
                self.proc = subprocess.Popen(["espeak-ng", word], stdout=subprocess.DEVNULL,
                                             stderr=subprocess.DEVNULL)
        except Exception as e:
            print(f"audio: {self.backend} failed ({e}); switching to none")
            self.backend = "none"

    def on_stable(self, label, now):
        """Apply announce rules to the stable label. Returns the word spoken (or None)."""
        if label not in SIGNS:
            if self.none_since is None:
                self.none_since = now
            if now - self.none_since >= REARM_NONE_SEC:
                self.rearmed = True
            return None
        self.none_since = None
        if label == self.last_spoken and not self.rearmed:
            return None
        if label != "STOP" and now - self.last_time < ANNOUNCE_GAP:
            return None                # retried next frame while the label stays stable
        word = label.lower()
        self.say(word)
        self.last_spoken, self.last_time, self.rearmed = label, now, False
        return word

    def test(self):
        for w in ("left", "right", "straight", "stop"):
            self.say(w)
            if self.proc is not None:
                try:
                    self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.stop()
            else:
                time.sleep(0.8)

    def close(self):
        self.stop()


# ---------------------------- display ----------------------------
def draw_overlay(frame, box, state, result, stable_label, fps, debug, votes, audio, muted,
                 cands=(), masks=None, paused=False):
    BAR = 80
    canvas = np.zeros((WIN_H, WIN_W, 3), np.uint8)
    cv2.putText(canvas, stable_label, (15, 62), cv2.FONT_HERSHEY_SIMPLEX, 2.2,
                COLORS.get(stable_label, (255, 255, 255)), 5, cv2.LINE_AA)
    status = (f"{fps:4.1f} fps | {state} | raw {result.label} {result.confidence:.2f} | "
              f"votes {votes}/{VOTE_N}")
    status2 = f"audio: {audio}" + (" | muted" if muted else "") + (" | PAUSED" if paused else "")
    cv2.putText(canvas, status, (370, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, status2, (370, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, "q d s p m t r", (370, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 130, 130), 1)

    view = frame.copy()
    if debug:
        for c in cands:
            x0, y0, x1, y1 = c.box
            col = (255, 160, 0) if c.ok else (0, 0, 200)
            cv2.rectangle(view, (x0, y0), (x1, y1), col, 1)
            txt = f"{c.score:.2f} {c.reason}" if c.ok else c.reason
            cv2.putText(view, txt, (x0 + 2, max(12, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
    if box is not None:
        x0, y0, x1, y1 = box
        if state == BoxTracker.LOCKED:
            col = (0, 255, 0) if stable_label in SIGNS else (0, 255, 255)
            name = stable_label
        else:
            col, name = (0, 255, 255), "?"
        cv2.rectangle(view, (x0, y0), (x1, y1), col, 3)
        cv2.putText(view, name, (x0 + 4, max(24, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)

    area_h = WIN_H - BAR
    if debug:
        cam_w = WIN_W - 200
        canvas[BAR:, :cam_w] = _fit(view, cam_w, area_h)
        tiles = [("red", result.debug.get("red")), ("dark", result.debug.get("dark")),
                 ("white", (masks or {}).get("white")), ("arrow", result.debug.get("arrow"))]
        ph = area_h // len(tiles)
        for k, (name, img) in enumerate(tiles):
            tile = _fit(img if img is not None else np.zeros((10, 10), np.uint8), 200, ph)
            cv2.putText(tile, name, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            canvas[BAR + k * ph:BAR + (k + 1) * ph, cam_w:] = tile
    else:
        canvas[BAR:] = _fit(view, WIN_W, area_h)
    return canvas


def run_image(frame):
    cands = [c for c in find_sign_box(frame) if c.ok]
    if not cands:
        print("box none | NONE 0.00")
        return
    crop = crop_for_classifier(frame, cands[0].box)
    r = classify_sign(crop) if crop is not None else Result("NONE", 0.0, {})
    print(f"box {cands[0].box} score {cands[0].score:.2f} | {r.label} {r.confidence:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--webcam", type=int, default=None)
    ap.add_argument("--image", default=None)
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--audio-device", default=None, help="passed to aplay -D")
    ap.add_argument("--audio-backend", default="auto", choices=["auto", "professor", "wav", "pygame"])
    ap.add_argument("--allow-espeak", action="store_true")
    args = ap.parse_args()

    src = FrameSource(args)
    if args.image:
        run_image(src.read())
        return

    speaker = Speaker(args.audio_backend, args.audio_device, args.allow_espeak, not args.no_audio)
    tracker, sm = BoxTracker(), Smoother()
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    if args.windowed:
        cv2.resizeWindow(WIN_NAME, WIN_W, WIN_H)
    else:
        cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    debug = paused = False
    frame, crop, cands, masks = None, None, [], {}
    result = Result("NONE", 0.0, {})
    last_stable, last_state, fps, t_prev = None, None, 0.0, time.monotonic()
    try:
        while True:
            if not paused or frame is None:
                f = src.read()
                if f is None:
                    time.sleep(0.01)
                    continue
                frame = f[:, :, :3] if f.shape[2] == 4 else f
                now = time.monotonic()
                masks = {}
                cands = find_sign_box(frame, tracker.int_box if tracker.state == "LOCKED" else None,
                                      masks if debug else None)
                if tracker.update([c for c in cands if c.ok], now):
                    sm.votes.clear()
                if tracker.state != last_state:
                    print(f"[{time.strftime('%H:%M:%S')}] tracker {tracker.state}", flush=True)
                    last_state = tracker.state
                crop = None
                if tracker.state == BoxTracker.LOCKED:
                    crop = crop_for_classifier(frame, tracker.int_box)
                result = classify_sign(crop) if crop is not None else Result("NONE", 0.0, {})
                stable = sm.update(result.label, now)
                if stable != last_stable:
                    print(f"[{time.strftime('%H:%M:%S')}] {stable}", flush=True)
                    last_stable = stable
                speaker.on_stable(stable, now)
                fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
                t_prev = now

            cv2.imshow(WIN_NAME, draw_overlay(frame, tracker.int_box, tracker.state, result, sm.stable,
                                              fps, debug, sm.top_count, speaker.backend,
                                              speaker.muted, cands, masks, paused))
            k = cv2.waitKey(1) & 0xFF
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
                os.makedirs(SNAP_DIR, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
                base = f"{SNAP_DIR}/{ts}_{result.label}"
                cv2.imwrite(base + "_frame.png", frame)
                if crop is not None:
                    cv2.imwrite(base + "_crop.png", crop)
                with open(base + ".txt", "w") as fh:
                    fh.write(f"box {tracker.int_box}\nstate {tracker.state}\nraw {result.label} "
                             f"{result.confidence:.2f}\nstable {sm.stable}\n")
                print(f"saved {base}_*")
    except KeyboardInterrupt:
        pass
    finally:
        speaker.close()
        src.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
