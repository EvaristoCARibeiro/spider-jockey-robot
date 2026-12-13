"""
dual_camera.py

Helpers for robot_controller_dualcam.py: threaded front/side capture, the
side-by-side panel layout, and background saving of snapshots and bursts.
Camera selection and color conversion are reused from test_display.py.
"""

import collections
import csv
import datetime
import os
import queue
import threading
import time

import cv2
import numpy as np

import dash_detector_roi_0 as dash_detector
from test_display import (
    FRONT_CAMERA_ID,
    SIDE_CAMERA_ID,
    camera_array_to_bgr,
    fit_frame_to_panel,
    select_picamera_numbers,
)

FRAME_W = 640
FRAME_H = 480
SCREEN_W = 800
SCREEN_H = 480
STATUS_BAR_H = 60               # display.STATUS_BAR_HEIGHT_PX
ACTIVE_H = SCREEN_H - STATUS_BAR_H
PANEL_W = 400
PANEL_H = 300
PANEL_Y = (ACTIVE_H - PANEL_H) // 2

NO_SIGNAL_AFTER = 0.5           # s without a new frame -> camera shows NO SIGNAL
FPS_WINDOW = 2.0                # s of frame times used for the FPS figure
FRONT_OPEN_WAIT = 5.0           # s the side camera waits for the front one to open
CLOSE_TIMEOUT = 1.5             # s allowed for each stop step (an unplugged camera can hang)

CAPTURES_ROOT = "/home/ndrobotics/captures"  # outside code/, which is synced to Google Drive
SAVE_QUEUE_SIZE = 8             # captures waiting to be saved; further ones are dropped
PNG_COMPRESSION = 1             # fast: saving must keep up with bursts
CSV_COLUMNS = ["index", "timestamp", "mode", "imu_heading",
               "dash_count", "offset_px", "angle_deg", "confident"]


# --- Camera opening ---

def open_front_camera():
    """Open the front camera exactly as robot_controller.py does."""
    return dash_detector.open_csi_camera()


def open_side_camera():
    """Open the side camera chosen by test_display's selection logic, at 640x480."""
    from picamera2 import Picamera2

    camera_num = select_picamera_numbers()[SIDE_CAMERA_ID]
    if camera_num is None:
        raise RuntimeError("not detected")
    camera = Picamera2(camera_num)
    try:
        camera.configure(camera.create_video_configuration(
            main={"size": (FRAME_W, FRAME_H), "format": "XRGB8888"}
        ))
        camera.start()
    except BaseException:
        camera.close()
        raise
    return camera


class CameraStream(threading.Thread):
    """Owns one camera in a thread and keeps only its newest BGR frame."""

    def __init__(self, camera_id, opener, wait_for=None):
        super().__init__(daemon=True, name=f"camera-{camera_id}")
        self.camera_id = camera_id
        self.opened = threading.Event()   # set once the open attempt has finished
        self.status = "opening"
        self._opener = opener
        self._wait_for = wait_for         # open cameras one at a time
        self._camera = None
        self._stop_flag = threading.Event()
        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._frame_time = 0.0
        self._times = collections.deque()

    def run(self):
        if self._wait_for is not None:
            self._wait_for.opened.wait(FRONT_OPEN_WAIT)
        try:
            self._camera = self._opener()
        except Exception as e:
            self.status = f"open failed: {e}"
            print(f"{self.camera_id} camera: {self.status}")
            return
        finally:
            self.opened.set()

        self.status = "live"
        while not self._stop_flag.is_set():
            try:
                frame = camera_array_to_bgr(self.camera_id, self._camera.capture_array())
                if self.camera_id == SIDE_CAMERA_ID:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)  # side camera image is upside down
                if frame.shape[1] != FRAME_W or frame.shape[0] != FRAME_H:
                    frame = cv2.resize(frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_LINEAR)
            except Exception as e:
                self.status = f"capture failed: {e}"
                time.sleep(0.2)           # the panel shows NO SIGNAL until frames return
                continue
            now = time.monotonic()
            with self._lock:
                self._frame = frame
                self._frame_id += 1
                self._frame_time = now
                self._times.append(now)
                while self._times and now - self._times[0] > FPS_WINDOW:
                    self._times.popleft()
            self.status = "live"

    def latest(self):
        """Return (frame, frame_id), or (None, frame_id) when there is no recent frame.

        Never waits for the camera. Treat returned frames as read-only.
        """
        with self._lock:
            if self._frame is None or time.monotonic() - self._frame_time > NO_SIGNAL_AFTER:
                return None, self._frame_id
            return self._frame, self._frame_id

    def fps(self):
        now = time.monotonic()
        with self._lock:
            times = [t for t in self._times if now - t <= FPS_WINDOW]
        if len(times) < 2 or now - times[-1] > NO_SIGNAL_AFTER:
            return 0.0
        return (len(times) - 1) / (times[-1] - times[0])

    def close(self):
        """Stop the thread and camera; never hangs the shutdown on a dead camera."""
        self._stop_flag.set()
        self.join(CLOSE_TIMEOUT)
        camera = self._camera
        if camera is None:
            return

        def stop_camera():
            try:
                camera.stop()
                camera.close()
            except Exception as e:
                print(f"{self.camera_id} camera close error: {e}")

        closer = threading.Thread(target=stop_camera, daemon=True)
        closer.start()
        closer.join(CLOSE_TIMEOUT)
        if closer.is_alive():
            print(f"{self.camera_id} camera did not close in time")


def start_cameras():
    """Start both capture threads and return (front, side)."""
    front = CameraStream(FRONT_CAMERA_ID, open_front_camera)
    side = CameraStream(SIDE_CAMERA_ID, open_side_camera, wait_for=front)
    front.start()
    side.start()
    return front, side


# --- Display layout ---

def _build_panel(frame, label):
    if frame is None:
        panel = np.full((PANEL_H, PANEL_W, 3), 18, dtype=np.uint8)
        text = f"{label} CAMERA: NO SIGNAL"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.putText(panel, text, ((PANEL_W - w) // 2, (PANEL_H + h) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        panel = fit_frame_to_panel(frame, PANEL_W, PANEL_H)
    (w, h), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    x = PANEL_W - w - 12                # top right: the lane overlay text starts at the top left
    cv2.rectangle(panel, (x, 0), (PANEL_W, h + base + 8), (0, 0, 0), -1)
    cv2.putText(panel, label, (x + 6, h + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return panel


def compose_panels(front_frame, side_frame):
    """Build the 800x420 active-area image: front on the left, side on the right."""
    canvas = np.zeros((ACTIVE_H, SCREEN_W, 3), dtype=np.uint8)
    canvas[PANEL_Y:PANEL_Y + PANEL_H, 0:PANEL_W] = _build_panel(front_frame, "FRONT")
    canvas[PANEL_Y:PANEL_Y + PANEL_H, PANEL_W:SCREEN_W] = _build_panel(side_frame, "SIDE")
    return canvas


def compose_screen(canvas, status_text):
    """Full 800x480 picture for display.png. The UI process draws the real status bar itself."""
    screen = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)
    screen[:STATUS_BAR_H] = (20, 20, 20)
    cv2.putText(screen, status_text, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    screen[STATUS_BAR_H:] = canvas
    return screen


def draw_snapshot_flash(canvas, number):
    """Draw the on-screen snapshot feedback directly on canvas."""
    cv2.rectangle(canvas, (0, 0), (SCREEN_W - 1, ACTIVE_H - 1), (255, 255, 255), 10)
    cv2.putText(canvas, f"SNAPSHOT {number}", (280, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)


# --- Saving ---

class CaptureWriter(threading.Thread):
    """Saves captures in the background; a full queue drops captures, it never blocks."""

    def __init__(self, root=CAPTURES_ROOT):
        super().__init__(daemon=True, name="capture-writer")
        self.session_dir = os.path.join(root, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        self.next_index = 1
        self.saved = 0
        self.dropped = 0
        self.bytes_written = 0
        self._queue = queue.Queue(maxsize=SAVE_QUEUE_SIZE)
        self._csv_file = None
        self._csv = None
        self.start()

    def submit(self, images, row):
        """Queue {suffix: image} and a CSV row (no index or timestamp). Returns the index, or None if dropped."""
        now = datetime.datetime.now()
        item = (self.next_index, now, images, row)
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self.dropped += 1
            print(f"Capture dropped (save queue full), {self.dropped} so far")
            return None
        self.next_index += 1
        return item[0]

    def run(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                self._save(*item)
                self.saved += 1
            except Exception as e:
                print(f"Capture save error: {e}")

    def _save(self, index, when, images, row):
        if self._csv is None:
            os.makedirs(self.session_dir, exist_ok=True)
            self._csv_file = open(os.path.join(self.session_dir, "captures.csv"), "w", newline="")
            self._csv = csv.DictWriter(self._csv_file, CSV_COLUMNS)
            self._csv.writeheader()

        stamp = when.strftime("%Y%m%d_%H%M%S_") + f"{when.microsecond // 1000:03d}"
        for suffix, image in images.items():
            path = os.path.join(self.session_dir, f"{index:04d}_{stamp}_{suffix}.png")
            if not cv2.imwrite(path, image, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION]):
                raise RuntimeError(f"could not write {path}")
            self.bytes_written += os.path.getsize(path)
        self._csv.writerow({"index": index, "timestamp": stamp, **row})
        self._csv_file.flush()

    def close(self):
        """Finish what is queued (bounded wait) and close the CSV."""
        try:
            self._queue.put(None, timeout=5.0)
            self.join(10.0)
        except queue.Full:
            print("Capture writer stuck; queued captures not saved")
        if self._csv_file is not None and not self.is_alive():
            self._csv_file.close()
