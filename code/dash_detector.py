"""
dash_detector.py

Library used by robot_controller.py in AUTO mode: find the yellow center
dashes in a frame from the Raspberry Pi camera (flex cable / CSI, not the
USB webcam) and fit one line through their centers. Vision only.

    cam = open_csi_camera()
    centers, line, offset_px, angle_deg = read_dash_line(cam)
    close_camera(cam)
"""

import math

import cv2
import numpy as np

# --- Tuning constants ---
YELLOW_LOW = (18, 35, 170)     # HSV; S>=35 drops the pale beige floor (S~25-35)
YELLOW_HIGH = (35, 255, 255)   # HSV; H<=35: dashes are H~29-33, beige floor H~35-39
MIN_DASH_AREA = 40             # px; far dashes are small
ROI_TOP = 0.4                  # ignore the top 40% of the image
LOOKAHEAD_Y = 400              # row where offset is measured

FRAME_W = 640
FRAME_H = 480
CENTER_X = FRAME_W // 2


def find_dash_line(frame_bgr):
    """Return (centers, line, offset_px, angle_deg) for the yellow dashes.

    line is (m, b) with x = m*y + b. offset_px > 0 means the line is right of
    image center at LOOKAHEAD_Y. angle_deg = 0 means straight up the image.
    """
    roi_top = int(ROI_TOP * FRAME_H)
    frame = frame_bgr.copy()
    frame[:roi_top, :] = 0

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(YELLOW_LOW), np.array(YELLOW_HIGH))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centers = []
    for c in contours:
        if cv2.contourArea(c) < MIN_DASH_AREA:
            continue
        mom = cv2.moments(c)
        if mom["m00"] == 0:
            continue
        centers.append((int(mom["m10"] / mom["m00"]), int(mom["m01"] / mom["m00"])))

    if len(centers) >= 2:
        xs = [p[0] for p in centers]
        ys = [p[1] for p in centers]
        m, b = np.polyfit(ys, xs, 1)
        m, b = float(m), float(b)
        offset_px = (m * LOOKAHEAD_Y + b) - CENTER_X
        angle_deg = math.degrees(math.atan(m))
        return centers, (m, b), offset_px, angle_deg
    if len(centers) == 1:
        return centers, None, centers[0][0] - CENTER_X, None
    return [], None, None, None


def draw_dash_line(frame, centers, line, offset_px, angle_deg):
    """Draw the detection on a copy of frame and return it."""
    out = frame.copy()
    h = out.shape[0]
    roi_top = int(ROI_TOP * h)

    cv2.line(out, (CENTER_X, 0), (CENTER_X, h), (255, 255, 255), 1)

    if line is not None:
        m, b = line
        x0 = int(m * roi_top + b)
        x1 = int(m * (h - 1) + b)
        cv2.line(out, (x0, roi_top), (x1, h - 1), (0, 0, 255), 2)

    for (x, y) in centers:
        cv2.circle(out, (x, y), 6, (0, 255, 0), -1)

    if offset_px is None:
        text = "NO LINE"
    elif angle_deg is None:
        text = f"offset: {offset_px:+.0f} px  angle: -- deg"
    else:
        text = f"offset: {offset_px:+.0f} px  angle: {angle_deg:+.1f} deg"
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def open_csi_camera():
    """Open and start the Pi ribbon-cable camera (skips USB/UVC cameras)."""
    from picamera2 import Picamera2

    csi_num = None
    for idx, info in enumerate(Picamera2.global_camera_info()):
        text = " ".join(str(v).lower() for v in info.values())
        if "usb" not in text and "uvc" not in text:
            csi_num = idx
            break
    if csi_num is None:
        raise RuntimeError("No Raspberry Pi CSI camera found")

    camera = Picamera2(csi_num)
    camera.configure(camera.create_video_configuration(
        main={"size": (FRAME_W, FRAME_H), "format": "XRGB8888"}
    ))
    camera.start()
    return camera


def read_frame(camera):
    """Capture one 640x480 BGR frame."""
    return cv2.cvtColor(camera.capture_array(), cv2.COLOR_BGRA2BGR)


def read_dash_line(camera):
    """Capture a frame and return find_dash_line() on it."""
    return find_dash_line(read_frame(camera))


def close_camera(camera):
    """Stop and close the camera; safe to call with None."""
    if camera is None:
        return
    try:
        camera.stop()
    finally:
        camera.close()
