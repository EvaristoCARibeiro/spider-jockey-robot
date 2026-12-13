##########################################################################
# Main Robot Controller for ND Robotics Course
# 5-8-2026
# Professor McLaughlin
#
# robot_controller_location.py: copy of robot_controller_dualcam.py (front
# camera in full-sensor mode, as robot_controller_dualcam_fullfov.py) plus the
# intersection location service (location_service.py worker process):
#   - frames shared with the worker through shared memory (FramePublisher)
#   - zone / cues / evidence drawn on the display, narration on zone changes
#   - turn_service: D-pad LEFT/RIGHT in MANUAL/PRECISION = automatic 90 deg turn
#   - AUTO mission (robot_controller_auto.py), one intersection at a time:
#       TRAVEL   lane centering; location service (location_service_stop) watches for the sign
#       READING  zone READ_SIGN: stopped, sign_reader_v21 reads the board (then keeps reading on the move)
#       BACKUP   stop point fired late (past PAUSE_TARGET_D): reverse straight by the overshoot
#       STOPPED  zone STOP_POINT: stop STOP_POINT_S (STOP sign: STOP_SIGN_S)
#       TURNING  LEFT/RIGHT: TurnService arc from the stop point
#       CROSSING STRAIGHT/STOP: lane centering through the intersection for CROSS_TIME_S
#     then the location service is reset (new session) and the mission is TRAVEL again.
#   - location fields added to captures.csv (Square snapshot, Circle burst)
#   - Cross press: reset the location service to CONTINUE_TRAVEL
#   - every drive command goes through drive_trim.TrimmedDrive (speed-proportional trim)
#   - location detection runs only in AUTO (reset to CONTINUE_TRAVEL at every AUTO start,
#     off when AUTO ends); LOCATION_IN_MANUAL = True also runs it in MANUAL/PRECISION (debug)
#   - AUTO: stop PAUSE_DURATION_S in the pause zone (once per intersection), then slow
#     mode (AUTO_SLOW_SPEED, steering scaled) until CONTINUE_TRAVEL (drive_config.py)
# The location service only REPORTS; all stop and speed decisions are made here.
#
# Run:  ./python3/bin/python3 robot_controller_location.py
#       ./python3/bin/python3 robot_controller_location.py --no-location   (baseline timing)
##########################################################################
import math
import copy
import os
import course_map
import statistics
import sys
import pygame
import time
import cv2
import numpy as np
from sabertooth import Sabertooth
from ps5_controller import PS5_Controller
import dash_detector_light as dash_detector  # grass-proof: a dash must be surrounded by road (lighting)
from display import RobotDisplay
from display_hud import HudDisplay
from display_view import ViewCache
import hud_canvas
import hud_state
import mat_finder                        # End mode: mat outline / far edge / stop X (no fixed colours)
from sign_box_fit import fit_frame_box   # drawn sign box snapped to the black frame (display only)
from finish_detect import FinishDetector
import finish_detect
from imu_controller import IMUDevice
from usb_sound_controller import USB_SoundController
from robot_sounds_narrator import NarratorSoundManager
from dash_detector_filtered import LOOKAHEAD_Y
import dual_camera
from front_camera_fullfov import open_csi_camera_fullfov
import location_config as LC
from location_detect_stop import draw_annotations
from location_service_stop import LocationClient
import drive_config as DC
from drive_trim import TrimmedDrive
from turn_service import TurnService
import sign_reader_light as SR   # v21 + inner-frame fallback + crop white balance (lighting)
from sign_reader import Smoother as SignSmoother, SIGNS as SIGN_LABELS

# ---- AUTO mission tunables ----
RAW_STREAK_MIN = 3          # same raw sign in this many frames in a row = good enough if the 5-of-7 vote
RAW_STREAK_KEEP_S = 4.0     # never completes (sign left the image: run 20261210_162913 STOP, 4 raw reads)
ROAD_END_CREEP_IN = 4.5   # = the normal stop (crossroad lost + 2.6 in) + the ~2 in already crept;     # road end: creep this much FORWARD before the turn (was: backed up 3 in -> early)
EARLY_READ_AFTER_S = 2.5    # read signs while driving too, from this long after an intersection / AUTO start
                            # (earlier would re-read the sign of the intersection just left)
SIGN_READ_TIMEOUT_S = 2.0   # max time stopped reading the sign; then keep reading while driving
                            # slowly to the stop point (the board grows as the robot gets closer)
ROAD_END_FALLBACK = "RIGHT" # no sign (or STRAIGHT) where the road ends: default turn (course rule)
SIGN_FALLBACK = "STRAIGHT"  # action when no stable sign label is read in time (course policy)
STOP_POINT_S = 1.0          # stop at the stop point before LEFT / RIGHT / STRAIGHT
STOP_SIGN_S = 5.0           # stop at the stop point for a STOP sign, then straight
BACKUP_ONLY_FOR_TURNS = True  # STRAIGHT / STOP: never back up at the stop point (only turns need the exact spot)
# Victory at the finish: play FINISH_SONG and wiggle +-DANCE_DEG around the finish heading.
FINISH_SONG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sounds", "steveslavachicken.mp3")
DANCE_S = 5.0                 # dance length
DANCE_DEG = 30.0              # swing this far each side of the finish heading
DANCE_TURN = 45               # in-place turn command (REALIGN_TURN_MIN = 30 is the least that rotates)
DANCE_HALF_MAX_S = 0.6
DANCE_BACK_DEG = 3.0          # after the dance: turn back to the finish heading until within this
DANCE_BACK_MAX_S = 2.5        # ... or for at most this long
END_FINISH_MAX_S = 20.0       # End mode: longer mats need more than FINISH_MAX_S at slow speed
END_MAT_LOST_S = 1.5          # End mode: no mat seen this long while finishing -> stop there        # flip direction after this long even if the IMU says not there yet
FINISH_MAX_S = 9.0            # finish approach (AUTO_SLOW_SPEED, ~3 in/s, ~27 in): stop after this long regardless
# Finish without the mat colour (room light can change the mat's colour): the centre line ends within
# FINISH_AFTER_CROSS_S of finishing a crossing and no crossroad was seen since FINISH_NO_CROSS_LEAD_S
# before that crossing ended. A real T always shows its crossroad first (checked on every capture);
# the finish mat sits right after the last junction. Then drive FINISH_BLIND_IN onto the mat and stop.
FINISH_AFTER_CROSS_S = 3.0
FINISH_NO_CROSS_LEAD_S = 1.0
FINISH_BLIND_IN = 8.0
# Zone missed: AUTO started close to the first intersection, so the location service never entered
# READ_SIGN (its corner stop only works from READ_SIGN). A sign already read + the corner detector
# at the stop distance while the zone is still CONTINUE_TRAVEL -> act as the stop point here.
# (Run 20261210_174607: STRAIGHT read at junction 1 was otherwise carried to junction 2, a STOP.)
ZONE_MISS_CONFIRM_N = 3       # location results in a row (distinct frames)
ZONE_MISS_AFTER_S = 4.0       # not within this long after the previous junction (leftover corners)
LATE_TOL_IN = 1.0           # robot this much past PAUSE_TARGET_D or more -> back up first
STOP_SETTLE_S = 0.5         # after stopping, wait this long, then re-check where the robot came to rest
FALLBACK_OVERSHOOT_IN = 3.0 # crossroad-lost fallback has no distance: assume this overshoot
BACKUP_SPEED = 25           # reverse speed (positive = backward on this robot)
BACKUP_IN_S = LC.SLOW_SPEED_IN_S   # in/s at that speed (same calibration as AUTO_SLOW_SPEED)
BACKUP_MAX_S = 3.0          # never reverse longer than this
CROSS_TIME_S = 3.0          # STRAIGHT/STOP: drive (slow, lane centering) this long to clear the
                            # intersection before watching for the next sign. Tune on the mat.

SIGN_BANNER_COLORS = {"LEFT": (255, 200, 0), "RIGHT": (255, 200, 0), "STRAIGHT": (0, 220, 0),
                      "STOP": (0, 0, 255)}   # BGR


def draw_sign_banner(canvas, big, small="", color=(255, 255, 255)):
    """Large centered label over the camera panels, with an optional small line under it."""
    H, W = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_DUPLEX
    scale, th = 2.0, 4
    (tw, tht), _ = cv2.getTextSize(big, font, scale, th)
    (sw, sht), _ = cv2.getTextSize(small, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2) if small else ((0, 0), 0)
    bw = max(tw, sw) + 40
    bh = tht + (sht + 16 if small else 0) + 36
    x0, y0 = (W - bw) // 2, H - bh - 70
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + bw, y0 + bh), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0, canvas)
    cv2.rectangle(canvas, (x0, y0), (x0 + bw, y0 + bh), color, 3)
    cv2.putText(canvas, big, ((W - tw) // 2, y0 + 18 + tht), font, scale, color, th, cv2.LINE_AA)
    if small:
        cv2.putText(canvas, small, ((W - sw) // 2, y0 + 18 + tht + 14 + sht), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)


def save_sign_snapshot(session_dir, frame, box, label, how):
    """Save the frame the sign decision was made on (box drawn) next to the captures."""
    try:
        os.makedirs(session_dir, exist_ok=True)
        img = frame.copy()
        if box is not None:
            cv2.rectangle(img, box[:2], box[2:], (0, 255, 255), 2)
        cv2.putText(img, f"{label} ({how})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        path = os.path.join(session_dir, f"sign_{time.strftime('%H%M%S')}_{label}_{how}.png")
        cv2.imwrite(path, img)
        print(f"MISSION sign snapshot: {path}")
    except Exception as e:
        print(f"Sign snapshot error: {e}")

dual_camera.open_front_camera = open_csi_camera_fullfov   # same as robot_controller_dualcam_fullfov.py

SHARE_BUTTON = 8   # PS5 Share button index
HOLD_TIME = 0.5    # seconds Share must be held to switch mode
TRIANGLE_BUTTON = 2 # PS5 Triangle button index: mute/unmute sounds
SOUND_MOVE_MIN = 19 # stick value (out of 127) that counts as moving for footsteps (0.15)
OPTIONS_BUTTON = 9 # PS5 Options ("Start") button index: hold in MANUAL <-> PRECISION
PRECISION_SPEED = 0.4   # PRECISION: fraction of forward/backward speed
PRECISION_TURN = 0.30   # PRECISION: fraction of turn
DPAD_SPEED = 60    # D-pad up/down drive speed (out of 127) in MANUAL
DPAD_TURN = 60     # D-pad left/right turn (out of 127) in MANUAL
SQUARE_BUTTON = 3  # PS5 Square button index: take one snapshot
CIRCLE_BUTTON = 1  # PS5 Circle button index: burst recording on/off
BURST_INTERVAL = 0.2    # s between burst captures (5 Hz)
FLASH_TIME = 0.25       # s the snapshot flash stays on screen
DISPLAY_INTERVAL = 0.05 # seconds between camera frames (also the AUTO steering rate)
CROSS_BUTTON = 0        # PS5 Cross button index: reset the location service
# Screen: "blocky" (full-screen front camera + game-style HUD, ui_hud.py) or "classic" (old split
# screen). CLI: --layout classic | --layout blocky.  --check-frames asserts perception gets raw frames.
DISPLAY_LAYOUT = "blocky"
if "--layout" in sys.argv:
    DISPLAY_LAYOUT = sys.argv[sys.argv.index("--layout") + 1]
CHECK_FRAMES = "--check-frames" in sys.argv
NATIVE_SHAPE = (480, 640, 3)  # camera capture shape (front and side)
HUD_SEND_HZ = 12              # SET_HUD rate
L3_BUTTON = 11                # left stick press: hold for MANUAL <-> PRECISION (moved off Options)
# Title menu (Options button): see menu_screen.py / ui_hud.py
MENU_ITEMS = ["Full Course", "Manual", "Lane", "End", "Intersection"]
MENU_MODES = ["FULL_COURSE", "MANUAL_COURSE", "LANE_CENTERING", "END_DETECT", "INTERSECTION"]
MENU_TODO = ()     # buttons shown, not coded yet
MENU_STICK_REPEAT_S = 0.25    # left stick held up/down: one step per this long
SIGN_DEMO_HOLD_S = 0.5       # Sign Reading: no sign box this long -> label cleared (screen fades it 1.5 s)
COUNTDOWN_S = 3.0
IJ_CONT_AFTER_S = 1.3            # "continue travel" this long after "exiting intersection" (clip is 1.1 s)
IJ_CLIPS = {"READ": "reading_sign.wav", "LEFT": "turning_left.wav", "RIGHT": "turning_right.wav",
            "STRAIGHT": "going_straight.wav", "STOP": "pause_zone.wav",
            "ENTER": "entering_intersection.wav", "EXIT": "exiting_intersection.wav",
            "CONT": "continue_travel.wav"}   # Intersection mode
ONE_JUNCTION_RECENTER_S = 3.5   # Intersection mode: lane centering this long after the turn, then stop
ONE_JUNCTION_RECENTER_MAX_S = 5.0  # ... or at most this long if the line isn't confident yet             # 3, 2, 1, GO before a mode that drives
GO_SHOW_S = 0.8


def _version_string():
    """Footer text: git short hash when available, else the controller file's date, else 'dev'."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        import subprocess
        h = subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"], capture_output=True,
                           text=True, timeout=2).stdout.strip()
        if h:
            return f"Robot v1.4 ({h})"
    except Exception:
        pass
    try:
        return "Robot v1.4 (" + time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(__file__))) + ")"
    except Exception:
        return "dev"


L2_BUTTON, R2_BUTTON = 6, 7   # Full Course: hold BOTH for RESUME_HOLD_S = continue the stopped run (Share = fresh start)
RESUME_HOLD_S = 1.0
# Early-stop veto: a corner/stop-point stop is ignored while the crossroad's dashes are still far up the
# image (rounded road flares before a junction look like the junction corner) and no near crossroad was
# seen lately. At the real stop point (d ~25 in) the crossroad is at row ~380.
CROSS_FAR_ROW = 280           # crossroad above this row = still > ~38 in away
CROSS_NEAR_ROW = 300          # crossroad at/below this row = the junction is near
CROSS_NEAR_KEEP_S = 2.5       # a near crossroad seen this recently disables the veto (it may have left the view)
L1_BUTTON, R1_BUTTON = 4, 5   # unused before: L1 = HUD debug on/off, R1 = cover/fit view (debug only)
TIMING_PRINT_S = 10.0   # s between main-loop timing prints

# Lane centering (AUTO): simple PID on the line's x at LOOKAHEAD_Y (row 400)
AUTO_SPEED = -50       # out of 127; negative = forward on this robot
KP         = 0.10      # turn per pixel of error
KI         = 0.0       # turn per (pixel * second) of accumulated error
KD         = 0.0       # turn per (pixel / second) of error change
TURN_LIMIT = 30        # max |turn| sent to the Sabertooth
I_LIMIT    = 200.0     # max |integral| (pixel * second), stops wind-up
LINE_LOST_TIME = 0.5   # s without a line -> stop, go MANUAL
CENTER_TOL_PX = 20     # |error| at row 400 within this many px counts as "Center"

# Kick recovery (AUTO, needs the IMU)
DRIFT_DEG         = 18    # heading this far from the good heading (fast or slow) -> realign
GOOD_LAG          = 0.5   # s; good heading = newest confident-line heading at least this old
GOOD_MAX_ERR_PX   = 60    # only learn the good heading while |line error| is below this
HISTORY_TIME      = 3.0   # s of heading history kept
CONFIDENT_DASHES  = 3     # line is "confident" with at least this many dashes...
CONFIDENT_FIT_PX  = 8     # ...all within this many px of the fitted line
K_HOLD            = 1.0   # no confident line: turn per degree to hold the good heading
HOLD_TURN_MAX     = 20    # max |turn| while holding heading
REALIGN_DONE_DEG  = 8     # confident line AND within this of the target -> line centering again
K_REALIGN         = 0.6   # turn per degree of heading error while realigning
REALIGN_TURN_MIN  = 30    # least |turn| that actually rotates the robot (below this it sits still)
REALIGN_TURN_MAX  = 40    # max |turn| while realigning
REALIGN_TURN_STEP = 4     # max change of turn per frame (smooth ramp)
REALIGN_SPEED     = -15   # forward creep while realigning, only once within CREEP_DEG of the target
REALIGN_STALL_S   = 0.3     # realign spinning but heading not coming back for this long -> more power
REALIGN_STALL_DEG = 1.0     # "coming back" = error shrank at least this much
REALIGN_BOOST_STEP = 5      # extra |turn| per stall (carpet / low battery / a foot in the way)
REALIGN_BOOST_MAX = 60      # never spin harder than this
CREEP_DEG         = 15    # farther off than this: spin in place (no sideways drift)
REALIGN_TIMEOUT   = 4.0   # s to realign, else stop and go MANUAL
BOOST_TIME        = 1.0   # s after a realign with stronger centering
KP_BOOST          = 0.15  # KP during the boost
KD_BOOST          = 0.005 # KD during the boost (damps the faster pull-in)
IMU_SIGN          = +1    # imu_check.py: clockwise -> heading goes up, so + error = rotated right

def line_confident(centers, line):
    # True when enough dashes are seen and they all sit on the fitted line
    if line is None or len(centers) < CONFIDENT_DASHES:
        return False
    m, b = line
    return all(abs(x - (m * y + b)) <= CONFIDENT_FIT_PX for (x, y) in centers)

def wrap180(deg):
    # Angle difference in [-180, 180)
    return ((deg + 180) % 360) - 180

def move_robot(saber, control_request, speed_scale=1.0, turn_scale=1.0):
    # Sends motor commands to the Sabertooth motor controller.
    speed = control_request["reqLeftJoyYValue"]
    turn = control_request["reqLeftJoyXValue"]
    saber.drive(int(round(speed * speed_scale)), int(round(turn * turn_scale)))

def dpad_drive(hat):
    # (speed, turn) for the D-pad while it is held; up = forward (negative speed).
    hx, hy = hat
    return -hy * DPAD_SPEED, hx * DPAD_TURN

def pid_turn(error, integral, prev_error, dt, kp=None, kd=None, limit=None, ki=None, i_limit=None):
    # error = line x at row 400 minus image center (px); + = line right -> turn right.
    # Returns (turn, new_integral). kp/kd override KP/KD (used for the post-realign boost).
    kp = KP if kp is None else kp
    kd = KD if kd is None else kd
    ki = KI if ki is None else ki
    i_limit = I_LIMIT if i_limit is None else i_limit
    if dt > 0:
        integral = max(-i_limit, min(i_limit, integral + error * dt))
    derivative = (error - prev_error) / dt if (prev_error is not None and dt > 0) else 0.0
    turn = kp * error + ki * integral + kd * derivative
    limit = TURN_LIMIT if limit is None else limit
    turn = max(-limit, min(limit, turn))
    return int(round(turn)), integral

def auto_speed_mode(result, status, mission):
    if mission == "CROSSING":
        return "NORMAL"     # breaks away cleanly after the stop, clears the intersection sooner
    # "SLOW" from READ_SIGN to the end of the intersection, else "NORMAL".
    # A stale/offline location result gives NORMAL (except while crossing).
    if mission == "CROSSING":
        return "SLOW"
    if result is None or status != "OK":
        return "NORMAL"
    return "SLOW" if result.zone in ("READ_SIGN", "STOP_POINT") else "NORMAL"


def scaled_limit(limit, ratio):
    return max(DC.MIN_TURN_LIMIT, int(round(limit * ratio)))


MODE_CHANGE_HOOK = None   # set by main(): turns the location service on/off on every mode change


def set_mode(saber, ps5, new_mode, reason=""):
    # Stop the motors, announce the new mode and buzz the controller.
    saber.stop()
    print(f"MODE -> {new_mode}{f' ({reason})' if reason else ''}")
    if MODE_CHANGE_HOOK is not None:
        MODE_CHANGE_HOOK(new_mode)
    ps5.rumble(0.6, 0.6, 300)
    return new_mode

LOC_CSV_COLUMNS = ["loc_zone", "loc_sign_read_ready", "loc_stop_point_ready",
                   "loc_sign_bbox", "loc_sign_h_px", "loc_front_cross_row", "loc_est_d", "loc_est_d_source",
                   "loc_front_frame_id", "loc_age_ms", "loc_status",
                   "loc_corner_row", "loc_corner_d", "loc_zone_trigger", "loc_stop_by", "loc_side_road",
                   "mission", "sign_action"]


class LocationCaptureWriter(dual_camera.CaptureWriter):
    # dual_camera.CaptureWriter with the location columns added to captures.csv
    def _save(self, index, when, images, row):
        if self._csv is None:
            import csv, os
            os.makedirs(self.session_dir, exist_ok=True)
            self._csv_file = open(os.path.join(self.session_dir, "captures.csv"), "w", newline="")
            self._csv = csv.DictWriter(self._csv_file, dual_camera.CSV_COLUMNS + LOC_CSV_COLUMNS)
            self._csv.writeheader()
        super()._save(index, when, images, row)


def location_status(loc, result, now, enabled=True):
    # "OFFLINE" (worker dead), "OFF" (not running in this mode), "STARTING" (no result of this
    # session yet), "STALE" (> STALE_AFTER_S) or "OK"
    if loc is None or not loc.alive():
        return "OFFLINE"
    if not enabled:
        return "OFF"
    if result is None:
        return "STARTING"
    if now - result.front_ts > LC.STALE_AFTER_S:
        return "STALE"
    return "OK"


def location_csv_fields(result, status, now):
    blank = {k: "" for k in LOC_CSV_COLUMNS}
    if status == "OFF":
        return blank                # location not running in this mode: columns left empty
    blank["loc_status"] = status
    if result is None:
        return blank
    f = lambda v, fmt="{:.3f}": "" if v is None else fmt.format(v)
    s = result.sign
    return {
        "loc_zone": result.zone,
        "loc_sign_read_ready": result.cues["sign_read_ready"],
        "loc_stop_point_ready": result.cues["stop_point_ready"],
        "loc_sign_bbox": "" if s is None else "%d %d %d %d" % tuple(s["bbox"]),
        "loc_sign_h_px": "" if s is None else f"{s['height_px']:.1f}",
        "loc_front_cross_row": f(result.front["crossroad_row"], "{:.1f}"),
        "loc_est_d": f(result.est_d_in, "{:.1f}"),
        "loc_est_d_source": result.est_d_source or "",
        "loc_front_frame_id": result.front_frame_id,
        "loc_age_ms": f"{(now - result.front_ts) * 1000:.0f}",
        "loc_status": status,
        "loc_corner_row": f(result.corner.get("corner_row"), "{:.0f}"),
        "loc_corner_d": f(result.corner.get("corner_d_est"), "{:.1f}"),
        "loc_zone_trigger": result.zone_trigger,
        "loc_stop_by": result.cues.get("stop_by", ""),
        "loc_side_road": f(result.side.get("side_road_clean")),
    }


def _text(img, txt, org, scale, color, th=2):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def draw_location(canvas, result, status, now, drive_txt=""):
    # Evidence on both panels + zone / cues / est_d / latency / warnings in the bands above and below
    s = dual_camera.PANEL_W / dual_camera.FRAME_W
    py = dual_camera.PANEL_Y
    if status == "OFF":
        _text(canvas, "LOCATION: OFF", (8, 42), 0.9, (140, 140, 140), 2)
        return
    if result is not None and status != "OFFLINE":
        draw_annotations(canvas, result.annotations, "front", s, (0, py))
        draw_annotations(canvas, result.annotations, "side", s, (dual_camera.PANEL_W, py))
    zone = result.zone if result is not None else "--"
    zcol = (0, 255, 255) if status == "OK" else (120, 120, 120)
    _text(canvas, zone.replace("_", " "), (8, 42), 1.1, zcol, 3)
    if drive_txt:
        (zw, _), _ = cv2.getTextSize(zone.replace("_", " "), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
        dcol = (0, 0, 255) if drive_txt.startswith("PAUSED") else (0, 200, 255) if drive_txt.startswith("SLOW") else (200, 200, 200)
        _text(canvas, drive_txt, (20 + zw, 40), 0.7, dcol, 2)
    if status != "OK":
        _text(canvas, f"LOCATION {status}", (560, 42), 0.75, (0, 0, 255), 2)
    yb = py + dual_camera.PANEL_H + 38
    x = 8
    cues = result.cues if result is not None else {}
    for key, label in (("sign_read_ready", "SIGN"), ("stop_point_ready", "STOP")):
        on = bool(cues.get(key)) and status == "OK"
        cv2.circle(canvas, (x + 10, yb - 8), 10, (0, 255, 0) if on else (60, 60, 60), -1)
        cv2.circle(canvas, (x + 10, yb - 8), 10, (200, 200, 200), 1)
        _text(canvas, label, (x + 26, yb), 0.6, (255, 255, 255) if on else (140, 140, 140), 1)
        x += 110
    if result is not None:
        d = "--" if result.est_d_in is None else f"{result.est_d_in:.0f}in ({result.est_d_source})"
        age = (now - result.front_ts) * 1000
        _text(canvas, f"d~{d}  {result.processing_ms:.0f}ms  age {age:.0f}ms", (x + 4, yb), 0.55, (255, 255, 255), 1)
        cd = result.corner.get("corner_d_est")
        _text(canvas, f"corner d~{'--' if cd is None else f'{cd:.1f}'} | by: {result.zone_trigger}",
              (8, yb + 19), 0.5, (255, 200, 255), 1)


def main():
    disp = None
    imu = None
    sound_ctrl = None
    sounds = None
    front_cam = None
    side_cam = None
    writer = None
    loc = None
    use_location = "--no-location" not in sys.argv
    try:
        # Start the display first so its pygame UI process starts before the controller's
        blocky = DISPLAY_LAYOUT == "blocky"
        if blocky:
            disp = HudDisplay(fullscreen=True, fps=30, size=(800, 480), bg_color=(0, 0, 0))   # no status bar
        else:
            disp = RobotDisplay(fullscreen=True, fps=30, size=(800, 480), bg_color=(0, 0, 0))
            disp.set_status("Mode: MANUAL", position="top", bg_color=(20, 20, 20), text_color=(255, 255, 255))
        last_status = "Mode: MANUAL"
        print(f"Display layout: {DISPLAY_LAYOUT}{' (--check-frames)' if CHECK_FRAMES else ''}")
        hud_debug = False
        front_view = ViewCache(800, 480, "cover")
        side_view = ViewCache(int(800 * hud_canvas.INSET_W_FRAC), int(round(800 * hud_canvas.INSET_W_FRAC * 3 / 4)), "fit")
        chat = hud_state.ChatLog()
        chat_watch = hud_state.ChatWatcher(chat)
        xp = hud_state.XpTracker()
        hud_last_send = 0.0
        lane_last_ok = time.time()
        snap_lit_until = 0.0
        l1_was_down = r1_was_down = False
        finish = FinishDetector()   # end of course: grey finish mat ahead -> stop, MANUAL
        finish_until = 0.0          # FINISH title on screen until this time
        finish_ahead = finish_detect.AheadDetector()
        finish_start, finish_heading, finish_edge = 0.0, None, None
        dance_start, dance_h0, dance_dir, dance_flip_t = 0.0, None, 1, 0.0
        finish_blind_s = None         # FINISHING without the mat colour: stop after this long
        crossing_end_t = 0.0          # time.time() the last CROSSING finished (0 = none this AUTO run)
        cross_seen_t = 0.0            # time.time() the location service last saw a crossroad
        eye_toggle_req = False      # HUD eye slot tapped: switch MANUAL <-> AUTO like a Share hold
        # Title menu state (Options). run_mode: MANUAL | LANE_CENTERING | SIGN_READING | FULL_COURSE
        ui_screen, run_mode, prev_run_mode = "HUD", "MANUAL", "MANUAL"
        menu_index, menu_select_req = 0, None
        menu_hat_was, menu_stick_t, opt_was_down = (0, 0), 0.0, False
        countdown_until, countdown_mode, go_until = 0.0, None, 0.0
        lane_only = False           # LANE_CENTERING: AUTO lane loop only (no signs/junctions/location stops/finish)
        end_only = False            # END_DETECT: lane centering to the finish mat, stop at its centre, dance
        mat_m, mat_edge_n, mat_seen_t = None, 0, 0.0 # End mode: last mat_finder result; frames in a row with the edge at the stop row
        one_junction = False        # INTERSECTION: full-course logic for ONE junction, then stop
        def ij_say(key):
            """Intersection mode narration: each clip once per run, newest cuts the older one."""
            if not one_junction or key in ij_said or sounds is None:
                return
            ij_said.add(key)
            try:
                path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sounds", IJ_CLIPS[key])
                if path not in sounds.durations:
                    sounds.durations[path] = pygame.mixer.Sound(path).get_length()
                sounds.zone_paths["IJ_" + key] = path
                sounds.announce("IJ_" + key)
                print(f"SOUND (intersection) {IJ_CLIPS[key]}")
            except Exception as e:
                print(f"Sound error: {e}")
        ij_cont_at = 0.0            # Intersection mode: when to say "continue travel" after the exit
        ij_said = set()             # Intersection mode: clips already played this run
        one_junction_end = 0.0      # >0: junction done, stop at this time (after re-centering)
        manual_course = False       # MANUAL_COURSE: sticks only; Share hold = MANUAL <-> PRECISION
        sign_demo = False           # SIGN_READING: reader on, motors only from the sticks (PRECISION)
        sign_demo_label, sign_demo_raw, sign_demo_t = None, "--", 0.0
        sign_demo_seen_t = 0.0      # last time the reader had a sign box
        l3_hold_start, l3_hold_used = None, False
        sd_hold_start, sd_hold_used = None, False   # Share hold in Sign Reading (restart the reader)
        version_txt = _version_string()

        def send_screen():
            if hasattr(disp, "set_screen"):
                disp.set_screen(ui_screen, {"index": menu_index, "items": MENU_ITEMS, "footer_left": version_txt,
                                            "footer_right": "X select   O back"})
            elif ui_screen == "MENU":
                print("MENU (classic layout: not drawn) -> " + " | ".join(
                    f"{'>' if i == menu_index else ' '}{t}" for i, t in enumerate(MENU_ITEMS)))

        # Sounds (after the display, before the controller's pygame.init); robot runs without them
        try:
            sound_ctrl = USB_SoundController()
            sounds = NarratorSoundManager(sound_ctrl)
            if os.path.exists(FINISH_SONG):     # mp3 -> wav once, now, so the finish has no delay
                import threading
                threading.Thread(target=sound_ctrl._convert_mp3_to_wav, args=(FINISH_SONG,), daemon=True).start()
            else:
                print(f"Finish song not found: {FINISH_SONG} (dance will be silent)")
        except Exception as e:
            print(f"Sounds not available: {e}")
            sounds = None

        # IMU for kick recovery; without it AUTO is the plain camera PID
        try:
            imu = IMUDevice()
        except Exception as e:
            print(f"IMU not available (no kick recovery): {e}")

        # Initialize the PS5 Controller class
        ps5 = PS5_Controller()
        ps5.initialize_controller()

        # Initialize Sabertooth motor controller
        saber = TrimmedDrive(Sabertooth())   # every drive/stop goes through the trim
        saber.set_ramping(8)  # Fast Ramping 1-10, Slow 11-20, Intermediate 21-80
        print(f"Drive trim K_TRIM = {saber.k_trim:+.4f} (turn += K_TRIM * speed)")
        isMoving = False

        # Both cameras run in their own threads, so a slow or dead camera can't stall this loop.
        # Started after Sabertooth, whose child process must not inherit them.
        front_cam, side_cam = dual_camera.start_cameras()
        writer = LocationCaptureWriter()
        print(f"Captures will be saved in {writer.session_dir}")

        # Location worker (spawned process; reads frames from shared memory, reports only)
        if use_location:
            try:
                loc = LocationClient()
                loc.start({"front": front_cam, "side": side_cam})
            except Exception as e:
                print(f"Location service not available: {e}")
                loc = None
        loc_result = None
        loc_last_zone = "CONTINUE_TRAVEL"
        loc_enabled = False     # worker processing (AUTO, or any mode with LOCATION_IN_MANUAL)
        loc_session_id = 0      # +1 per enable; results from other sessions are ignored
        loc_last_seq = 0
        loc_last_status = None
        pause_until = 0.0       # time.time() the stop-point stop ends (mission STOPPED)
        cross_until = 0.0       # time.time() CROSSING ends
        mission = "TRAVEL"      # AUTO: TRAVEL | READING | BACKUP | STOPPED | TURNING | CROSSING
        backup_until = 0.0      # time.time() BACKUP ends
        stop_checked = False    # the at-rest overshoot check ran for this intersection
        stop_start = 0.0
        sign_action = None      # LEFT/RIGHT/STRAIGHT/STOP for the coming intersection (None = not read)
        early_read_at = 0.0     # time.time() from which signs are read while driving
        zone_miss_n, zone_miss_ts, zone_miss_d = 0, None, None
        last_junction_t = 0.0   # time.time() the previous junction finished (0 = none since AUTO start)
        raw_streak = ("", 0)    # (raw label, consecutive frames)
        raw_recent = None       # (label, time) of the latest RAW_STREAK_MIN streak
        backup_dir = 1          # +1 back, -1 forward (road-end creep)
        sign_zone_seen = False  # READ_SIGN zone seen since the sign was read (for the give-up rule)
        line_end = False        # center line ended at an intersection: act as a (late) stop point
        road_end = False        # this intersection is a road end: STRAIGHT impossible -> RIGHT
        course = course_map.CourseTracker()   # where on the 3x3 grid (reset at each AUTO start)
        course_h0 = None        # IMU heading at AUTO start = "N" (robot starts on the start road)
        jlog = {}               # the current junction's log entry
        jlog_line = ""          # last junction summary (screen)
        read_start = 0.0
        keep_reading = False    # sign not read while stopped: keep reading on the way to the stop point
        sign_how = ""           # "read" / "read moving" / "not read" (fallback)
        sign_raw = "--"         # newest raw reader label + box width (for the screen)
        sign_tracker = SR.BoxTracker()
        sign_smoother = SignSmoother()
        sign_zones = SR.zones_px(SR.SEARCH_ZONE, SR.SIGN_SIDE, LC.FRAME_W, LC.FRAME_H)
        speed_mode = "NORMAL"
        drive_speed = AUTO_SPEED
        was_slow = False
        loc_stopped_sent = False
        cross_was_down = False
        loop_times = []        # s per main-loop pass
        tick_times = []        # s per display tick (detection, drawing, captures)
        timing_last_print = time.time()
        loop_prev = time.perf_counter()

        def on_mode_change(new_mode):
            # Every mode change: clear zone, pause flag and slow mode; detection on only in AUTO
            # (or every mode with LOCATION_IN_MANUAL), always from a fresh CONTINUE_TRAVEL.
            nonlocal loc_enabled, loc_session_id, loc_result, loc_last_zone
            nonlocal pause_until, speed_mode, drive_speed, loc_stopped_sent
            nonlocal resume_state
            # Full Course stopped (Share, line lost, time-out...) before the finish: keep the course
            # progress for an L2+R2 resume. An unfinished junction is rolled back so it is done again.
            try:
                stopping_full = (new_mode != "AUTO" and mode == "AUTO" and program == "FULL_COURSE"
                                 and run_mode == "FULL_COURSE" and mission not in ("FINISHING", "DANCING"))
            except NameError:            # called during start-up, before the run state exists
                stopping_full = False
            if stopping_full:
                try:
                    redo = junction_open and junction_snap is not None
                    c = copy.deepcopy(junction_snap if redo else course)
                    resume_state = {"course": c, "h0": course_h0, "redo": redo}
                    if redo:
                        tip = "repeat last junction"
                    elif c.count == 0:
                        tip = "place on the start road"
                    else:
                        tip = "place right after last junction"
                    print(f"RESUME available (L2+R2): {tip} | course {c.where()} after {c.count} junctions")
                    chat.push(f"Stopped. L2+R2 resume: {tip}", time.time())
                except Exception as e:
                    print(f"RESUME snapshot failed: {e}")
            loc_result = None
            loc_last_zone = "CONTINUE_TRAVEL"
            pause_until = 0.0
            speed_mode = "NORMAL"
            drive_speed = AUTO_SPEED
            if loc is None:
                return
            if loc_stopped_sent:
                loc.set_stopped(False)
                loc_stopped_sent = False
            if new_mode == "AUTO" or LC.LOCATION_IN_MANUAL:
                loc_session_id += 1
                loc.enable(loc_session_id)
                loc_enabled = True
                print(f"LOCATION on (session {loc_session_id})")
                if new_mode == "AUTO" and LC.ANNOUNCE_ON_AUTO_START and sounds is not None:
                    try:
                        sounds.announce("CONTINUE_TRAVEL")
                    except Exception as e:
                        print(f"Sound error: {e}")
            else:
                loc.disable()
                if loc_enabled:
                    print("LOCATION off")
                loc_enabled = False

        global MODE_CHANGE_HOOK
        MODE_CHANGE_HOOK = on_mode_change
        if LC.LOCATION_IN_MANUAL:
            print("LOCATION_IN_MANUAL = True (debug): location runs in every mode")
            on_mode_change("MANUAL")

        ps5_last_check_time = time.time()
        ps5_loop_interval = 0.02  # 20ms interval
        
        motor_controller_last_check_time = time.time()
        motor_controller_loop_interval = 0.04  # 40ms interval

        # Drive mode: "MANUAL" (joystick) or "AUTO" (autonomous)
        mode = "MANUAL"
        hold_start = None   # time Share was first pressed
        hold_used = False   # True once this hold has switched mode
        triangle_was_down = False
        is_moving = False
        opt_hold_start = None   # time Options was first pressed
        opt_hold_used = False   # True once this hold has switched mode
        print("MODE -> MANUAL")

        display_last_check_time = time.time()
        line_last_seen = 0.0
        turn = 0
        offset_px = None
        centers, line = [], None
        turn_svc = TurnService()    # D-pad LEFT/RIGHT in MANUAL/PRECISION: automatic 90 deg turn
        hat_was = (0, 0)
        turn_print_t = 0.0
        pid_integral = 0.0
        pid_prev_error = None
        heading_hist = []       # (time, heading, line confident) over the last HISTORY_TIME seconds
        good_heading = None     # heading to go back to after a kick
        realigning = False
        realign_start = 0.0
        realign_err = None
        realign_boost, realign_ref_err, realign_ref_t = 0, None, 0.0   # stall boost while realigning
        far_veto_print_t = 0.0
        cross_near_t = 0.0          # last time a crossroad was seen near (row >= CROSS_NEAR_ROW)
        resume_state = None         # Full Course stopped mid-run: what L2+R2 restores (None = nothing to resume)
        resume_req = None           # set by the L2+R2 hold; applied by the AUTO start path
        junction_snap, junction_open = None, False   # course before the current junction; junction not finished yet
        lr_hold_start, lr_hold_used = None, False
        program = "FULL_COURSE"     # last driving choice from the menu; a Share hold / eye tap restarts it
        boost_until = 0.0       # stronger centering until this time (after a realign)
        hold_err = None
        pid_prev_time = 0.0
        tuning_last_print = 0.0
        last_front_id = 0
        square_was_down = False
        circle_was_down = False
        snapshot_requested = False
        burst_on = False
        next_burst_time = 0.0
        flash_until = 0.0
        flash_number = 0
        snapshot_count = 0

        while True:
            current_time = time.time()

            # Check PS5 controller state
            if current_time - ps5_last_check_time >= ps5_loop_interval:
                pygame.event.pump()
                ps5.check_controls()
                ps5_last_check_time = current_time

                # ---- Title menu (Options). Safety first: zero speed in this same iteration.
                in_menu = ui_screen == "MENU"
                opt_down = ps5.joystick.get_button(OPTIONS_BUTTON)
                opt_press = opt_down and not opt_was_down
                opt_was_down = opt_down
                stamp = time.strftime("%H:%M:%S")
                if opt_press and not in_menu:
                    t_press = time.perf_counter()
                    saber.drive(0, 0)
                    turn_svc.cancel()
                    zero_ms = (time.perf_counter() - t_press) * 1000
                    prev_run_mode = run_mode
                    if mode != "MANUAL":
                        mode = set_mode(saber, ps5, "MANUAL", "menu")
                    isMoving = False
                    if mission in ("FINISHING", "DANCING"):
                        mission = "TRAVEL"
                    countdown_until, countdown_mode, go_until = 0.0, None, 0.0
                    lane_only, sign_demo, manual_course, run_mode = False, False, False, "MANUAL"
                    one_junction, one_junction_end = False, 0.0
                    end_only = False
                    ui_screen, menu_index = "MENU", 0
                    send_screen()
                    print(f"{stamp} SCREEN -> MENU (was {prev_run_mode}; zero speed sent {zero_ms:.1f} ms after Options)")
                elif in_menu:
                    step = 0
                    hatm = ps5.joystick.get_hat(0)
                    if hatm != menu_hat_was and hatm[1] != 0:
                        step = -hatm[1]                              # D-pad up = previous item
                    elif hatm != menu_hat_was and hatm[0] != 0:
                        step = hatm[0]                               # D-pad right = next item (grid)
                    menu_hat_was = hatm
                    jy = ps5.joystick.get_axis(1)                    # left stick, up = negative
                    if abs(jy) > 0.6 and current_time - menu_stick_t >= MENU_STICK_REPEAT_S:
                        step, menu_stick_t = (1 if jy > 0 else -1), current_time
                    elif abs(jy) <= 0.3:
                        menu_stick_t = 0.0
                    if step:
                        menu_index = (menu_index + step) % len(MENU_ITEMS)
                        send_screen()
                    if ps5.joystick.get_button(CROSS_BUTTON) and not cross_was_down:
                        menu_select_req = menu_index
                    elif (ps5.joystick.get_button(CIRCLE_BUTTON) and not circle_was_down) or opt_press:
                        ui_screen, run_mode = "HUD", "MANUAL"
                        send_screen()
                        print(f"{stamp} SCREEN -> HUD (menu closed) | MODE MANUAL")
                        chat.push("Menu closed: MANUAL", time.time())
                if menu_select_req is not None:
                    i_sel, menu_select_req = menu_select_req, None
                    if ui_screen == "MENU":
                        resume_state = None       # mode chosen in the menu: always a fresh start
                    if ui_screen == "MENU" and MENU_MODES[i_sel] in MENU_TODO:
                        print(f"{stamp} MENU: {MENU_ITEMS[i_sel]} is not coded yet")
                        chat.push(f"{MENU_ITEMS[i_sel]}: not coded yet", time.time())
                    elif ui_screen == "MENU" and MENU_MODES[i_sel] == "MANUAL_COURSE":
                        run_mode, ui_screen, manual_course = "MANUAL_COURSE", "HUD", True
                        send_screen()
                        mode = set_mode(saber, ps5, "MANUAL", "Manual Course")
                        print(f"{stamp} SCREEN -> HUD | RUN MODE MANUAL_COURSE")
                        chat.push("Started: Manual Course (Share = precision)", time.time())
                    elif ui_screen == "MENU":
                        run_mode, ui_screen = MENU_MODES[i_sel], "HUD"
                        send_screen()
                        if run_mode == "SIGN_READING":
                            sign_demo = True
                            sign_tracker.reset()
                            sign_smoother = SignSmoother()
                            sign_demo_label, sign_demo_raw = None, "--"
                            mode = set_mode(saber, ps5, "PRECISION", "Sign Reading")
                        else:
                            program = run_mode
                            countdown_until, countdown_mode = time.time() + COUNTDOWN_S, run_mode
                        print(f"{stamp} SCREEN -> HUD | RUN MODE {run_mode}")
                        chat.push(f"Started: {MENU_ITEMS[i_sel]}", time.time())
                # countdown over: start AUTO through the normal start path (same as a Share hold)
                if countdown_until and time.time() >= countdown_until and ui_screen == "HUD":
                    countdown_until, countdown_mode, go_until = 0.0, None, time.time() + GO_SHOW_S
                    if mode != "AUTO":
                        eye_toggle_req = True
                    print(f"{stamp} GO: {run_mode}{' (lane centering only)' if lane_only else ''}")

                # Hold Share for HOLD_TIME to switch mode (once per hold).
                # A tap on the HUD eye slot does the same (acts as a completed Share hold).
                if eye_toggle_req:
                    eye_toggle_req = False
                    share_down = True
                    hold_start, hold_used = current_time - HOLD_TIME, False
                else:
                    share_down = ps5.joystick.get_button(SHARE_BUTTON) and ui_screen == "HUD" and not in_menu
                    if manual_course:
                        # Manual Course: a Share hold flips MANUAL <-> PRECISION, never AUTO
                        if share_down and sd_hold_start is None:
                            sd_hold_start = current_time
                        elif share_down and not sd_hold_used and current_time - sd_hold_start >= HOLD_TIME:
                            sd_hold_used = True
                            isMoving = False
                            turn_svc.cancel()
                            mode = set_mode(saber, ps5, "PRECISION" if mode == "MANUAL" else "MANUAL", "Manual Course")
                        if not share_down:
                            sd_hold_start, sd_hold_used = None, False
                        share_down = False
                    elif sign_demo:
                        # Sign Reading: a Share hold restarts this mode (fresh reader), it does not start AUTO
                        if share_down and sd_hold_start is None:
                            sd_hold_start = current_time
                        elif share_down and not sd_hold_used and current_time - sd_hold_start >= HOLD_TIME:
                            sd_hold_used = True
                            sign_tracker.reset()
                            sign_smoother = SignSmoother()
                            sign_demo_label, sign_demo_raw = None, "--"
                            print(f"{time.strftime('%H:%M:%S')} SIGN READING restarted (Share)")
                            chat.push("Restarted: Sign Reading", time.time())
                        if not share_down:
                            sd_hold_start, sd_hold_used = None, False
                        share_down = False
                if not share_down:
                    hold_start = None
                    hold_used = False
                elif hold_start is None:
                    hold_start = current_time
                elif not hold_used and current_time - hold_start >= HOLD_TIME:
                    hold_used = True
                    isMoving = False
                    turn_svc.cancel(); mode = set_mode(saber, ps5, "AUTO" if mode != "AUTO" else "MANUAL")
                    if mode == "AUTO":
                        lane_only = program in ("LANE_CENTERING", "END_DETECT")   # menu choice sticks across restarts
                        end_only, mat_edge_n = program == "END_DETECT", 0
                        one_junction, one_junction_end = program == "INTERSECTION", 0.0
                        ij_said = set()
                        run_mode = program
                        print(f"{time.strftime('%H:%M:%S')} AUTO start: {program} | lane_only {lane_only}"
                              f" end_only {end_only} one_junction {one_junction}")
                        chat.push(f"AUTO: {MENU_ITEMS[MENU_MODES.index(program)] if program in MENU_MODES else program}", time.time())
                    if mission in ("FINISHING", "DANCING"):
                        mission = "TRAVEL"        # manual switch during the finish approach: start fresh
                    last_junction_t, zone_miss_n = 0.0, 0
                    crossing_end_t = 0.0
                    early_read_at = time.time() + EARLY_READ_AFTER_S
                    sign_tracker.reset()
                    sign_smoother = SignSmoother()
                    if mode == "AUTO" and mission == "TRAVEL" and sign_action is None:
                        course, course_h0, jlog_line = course_map.CourseTracker(), None, ""
                        junction_snap, junction_open = None, False
                        print("COURSE reset: start road, heading N (AUTO started)")
                    if mode == "AUTO" and resume_req is not None:
                        course, course_h0 = resume_req["course"], resume_req["h0"]
                        junction_open = False
                        msg = (f"RESUME: redo junction #{course.count + 1}" if resume_req["redo"]
                               else f"RESUME: after junction #{course.count}") + f", heading {course.heading}"
                        print(f"{time.strftime('%H:%M:%S')} {msg} | course {course.where()}")
                        chat.push(msg, time.time())
                        resume_req, resume_state = None, None
                    elif mode == "AUTO":
                        resume_state = None       # fresh start: the old run can't be resumed any more
                    pause_until = 0.0             # leaving AUTO during a pause: MANUAL, stopped
                    line_last_seen = time.time()  # don't count AUTO start as line lost
                    turn = 0
                    pid_integral = 0.0      # fresh PID state each time AUTO starts
                    pid_prev_error = None
                    heading_hist = []       # fresh kick-recovery state each AUTO run
                    good_heading = None
                    boost_until = 0.0
                    realigning = False
                    mission, sign_action, sign_how, keep_reading = "TRAVEL", None, "", False

                # Hold L2+R2 (both) for RESUME_HOLD_S: resume the stopped Full Course run (MANUAL only)
                lr_down = (ps5.joystick.get_button(L2_BUTTON) and ps5.joystick.get_button(R2_BUTTON)
                           and ui_screen == "HUD" and not countdown_until)
                if not lr_down:
                    lr_hold_start, lr_hold_used = None, False
                elif lr_hold_start is None:
                    lr_hold_start = current_time
                elif not lr_hold_used and current_time - lr_hold_start >= RESUME_HOLD_S:
                    lr_hold_used = True
                    if mode == "AUTO" or program != "FULL_COURSE":
                        pass                                  # resume is a Full Course / stopped-only action
                    elif resume_state is None:
                        print("RESUME: nothing to resume (use Share for a fresh start)")
                        chat.push("Nothing to resume: Share = fresh start", time.time())
                    else:
                        resume_req = resume_state
                        eye_toggle_req = True                 # start AUTO through the normal path

                # Hold L3 (left stick press) for HOLD_TIME: MANUAL <-> PRECISION (ignored in AUTO / menu).
                # (Was the Options hold; Options now opens the title menu.)
                if not ps5.joystick.get_button(L3_BUTTON) or ui_screen != "HUD":
                    l3_hold_start = None
                    l3_hold_used = False
                elif l3_hold_start is None:
                    l3_hold_start = current_time
                elif not l3_hold_used and current_time - l3_hold_start >= HOLD_TIME and mode != "AUTO":
                    l3_hold_used = True
                    isMoving = False
                    turn_svc.cancel(); mode = set_mode(saber, ps5, "PRECISION" if mode == "MANUAL" else "MANUAL")

                # Triangle press: mute/unmute (one toggle per press, Manual/Precision only)
                triangle_down = ps5.joystick.get_button(TRIANGLE_BUTTON)
                if triangle_down and not triangle_was_down and mode != "AUTO" and sounds is not None:
                    try:
                        sounds.toggle_enabled()
                    except Exception as e:
                        print(f"Sound error: {e}")
                triangle_was_down = triangle_down

                # Square press: one snapshot per press (all modes)
                square_down = ps5.joystick.get_button(SQUARE_BUTTON)
                if square_down and not square_was_down:
                    snapshot_requested = True
                square_was_down = square_down

                # Circle press: burst recording on/off (all modes)
                circle_down = ps5.joystick.get_button(CIRCLE_BUTTON)
                if circle_down and not circle_was_down and not in_menu:
                    burst_on = not burst_on
                    next_burst_time = current_time
                    print(f"Burst recording {'ON' if burst_on else 'OFF'}")
                circle_was_down = circle_down

                # L1: HUD debug on/off; R1: front view cover <-> fit (debug only). Display only.
                l1_down = ps5.joystick.get_button(L1_BUTTON)
                if l1_down and not l1_was_down:
                    hud_debug = not hud_debug
                l1_was_down = l1_down
                r1_down = ps5.joystick.get_button(R1_BUTTON)
                if r1_down and not r1_was_down and hud_debug:
                    front_view.mode = "fit" if front_view.mode == "cover" else "cover"
                r1_was_down = r1_down

                # Cross press: reset the location service (all modes)
                cross_down = ps5.joystick.get_button(CROSS_BUTTON)
                if cross_down and not cross_was_down and loc is not None and loc_enabled and not in_menu:
                    loc.reset()
                    print("LOCATION reset requested")
                cross_was_down = cross_down

                # run mode follows the drive mode (AUTO ended by line lost / finish / Share, etc.)
                if run_mode == "SIGN_READING" and mode != "PRECISION":
                    sign_demo, run_mode = False, "MANUAL"
                if mode != "AUTO" and run_mode in ("LANE_CENTERING", "FULL_COURSE", "INTERSECTION", "END_DETECT") and not countdown_until:
                    print(f"{stamp} RUN MODE {run_mode} -> MANUAL ({mode})")
                    run_mode, lane_only = "MANUAL", False
                if mode == "AUTO" and run_mode == "MANUAL":
                    run_mode = program

            # Example: Use Arrow Up as a function call trigger
            if ps5.control_request["reqArrowUp"]:
                print("This should call by function tied to Arrow Up")

            if mode in ("MANUAL", "PRECISION") and ui_screen == "HUD" and not countdown_until:
                # PRECISION = MANUAL at half forward speed and 35% turn
                speed_scale = PRECISION_SPEED if mode == "PRECISION" else 1.0
                turn_scale = PRECISION_TURN if mode == "PRECISION" else 1.0
                hat = ps5.joystick.get_hat(0)
                stick_used = (abs(ps5.control_request["reqLeftJoyYValue"]) >= SOUND_MOVE_MIN
                              or abs(ps5.control_request["reqLeftJoyXValue"]) >= SOUND_MOVE_MIN)
                # D-pad LEFT/RIGHT press (from rest): start an automatic turn
                if not turn_svc.active and hat_was == (0, 0) and hat in ((-1, 0), (1, 0)) and not stick_used:
                    h0 = imu.heading() if imu is not None else None
                    direction = "LEFT" if hat[0] < 0 else "RIGHT"
                    out = turn_svc.start(direction, h0)
                    print(f"TURN {direction} start | heading {h0} | {out.status} {out.reason}")
                # Any stick use or D-pad UP/DOWN cancels a running turn (driver takes over)
                elif turn_svc.active and (stick_used or hat[1] != 0):
                    turn_svc.cancel()
                    saber.stop()
                    print("TURN cancelled by driver")
                hat_was = hat
                if turn_svc.active:
                    if current_time - motor_controller_last_check_time >= motor_controller_loop_interval:
                        h = imu.heading() if imu is not None else None
                        out = turn_svc.update(h, time.time() if h is not None else None,
                                              offset_px, line_confident(centers, line))
                        if out.status == "RUNNING":
                            saber.drive(out.speed, out.turn)
                            isMoving = True
                        else:
                            saber.stop()
                            isMoving = False
                            print(f"TURN {out.status} {out.reason} | rotated {out.rotated_deg:.1f} deg")
                        if out.status != "RUNNING" or current_time - turn_print_t >= 0.25:
                            turn_print_t = current_time
                            off = f"{offset_px:+.0f}" if offset_px is not None else "--"
                            print(f"TURN {out.phase} | rotated {out.rotated_deg:5.1f} | off {off} | cmd {out.speed},{out.turn:+d}")
                        motor_controller_last_check_time = time.time()
                    hat = (0, 0)  # the D-pad press that started the turn must not also drive
                    is_moving = True
                is_moving = (hat != (0, 0)
                             or abs(ps5.control_request["reqLeftJoyYValue"]) >= SOUND_MOVE_MIN
                             or abs(ps5.control_request["reqLeftJoyXValue"]) >= SOUND_MOVE_MIN)
                # Move the robot if left joystick is moved
                if turn_svc.active:
                    pass                      # turn service has the motors this tick
                elif ps5.control_request["reqLeftJoyMade"]:
                    if current_time - motor_controller_last_check_time >= motor_controller_loop_interval:
                        move_robot(saber, ps5.control_request, speed_scale, turn_scale)
                        isMoving = True
                        motor_controller_last_check_time = time.time()
                # D-pad: keep driving in that direction while it is held
                elif hat != (0, 0):
                    if current_time - motor_controller_last_check_time >= motor_controller_loop_interval:
                        speed, dturn = dpad_drive(hat)
                        saber.drive(int(round(speed * speed_scale)), int(round(dturn * turn_scale)))
                        isMoving = True
                        motor_controller_last_check_time = time.time()
                else:
                    if isMoving:
                        isMoving = False
                        saber.stop()
            else:
                # AUTO: lane centering / signs / turning come later
                pass

            # Sounds: Manual and Precision only, never stops the drive loop
            if sounds is not None:
                try:
                    sounds.set_active(mode != "AUTO")
                    sounds.update(is_moving)
                except Exception as e:
                    print(f"Sound error: {e}")

            # Cameras to screen with the yellow dash line and center guide (all modes); drive in AUTO
            front_frame, front_id = front_cam.latest()
            new_front_frame = front_frame is None or front_id != last_front_id
            # Steer once per new frame, as before; a dead front camera counts as "no line" so AUTO still ends
            if new_front_frame and current_time - display_last_check_time >= DISPLAY_INTERVAL:
                display_last_check_time = current_time
                last_front_id = front_id
                tick_start = time.perf_counter()
                try:
                    h = None
                    if front_frame is not None:
                        if CHECK_FRAMES:
                            assert front_frame.shape == NATIVE_SHAPE, f"lane input {front_frame.shape}"
                        centers, line, offset_px, angle_deg = dash_detector.find_dash_line(front_frame)
                        if line is not None:
                            lane_last_ok = time.time()
                    if front_frame is not None and not blocky:
                        front_panel = dash_detector.draw_dash_line(front_frame, centers, line, offset_px, angle_deg)
                        # Center guide: vertical line at image center, tick where the offset is measured
                        cx = dash_detector.CENTER_X
                        cv2.line(front_panel, (cx, 0), (cx, front_panel.shape[0]), (255, 255, 255), 1)
                        cv2.line(front_panel, (cx - 20, LOOKAHEAD_Y), (cx + 20, LOOKAHEAD_Y), (255, 255, 255), 2)
                        # Center / Off-Center label
                        centered = offset_px is not None and abs(offset_px) <= CENTER_TOL_PX
                        label, color = ("Center", (0, 255, 0)) if centered else ("Off-Center", (0, 0, 255))
                        cv2.putText(front_panel, label, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3, cv2.LINE_AA)
                    elif front_frame is None:
                        centers, line, offset_px, angle_deg = [], None, None, None
                        front_panel = None
                    else:
                        front_panel = None              # blocky: overlays drawn in screen space
                    # Location: newest result (non-blocking), narration + log on zone change, drawing
                    if loc is not None:
                        newest = loc.poll()
                        if newest is not None and (not loc_enabled or newest.session_id != loc_session_id):
                            newest = None           # from an earlier session (just before a mode switch)
                        if newest is not None:
                            loc_result = newest
                            for seq, _, text in loc_result.event_log:
                                if seq > loc_last_seq:
                                    print(f"LOCATION event: {text}")
                            if loc_result.event_log:
                                loc_last_seq = max(loc_last_seq, loc_result.event_log[-1][0])
                            if loc_result.zone != loc_last_zone:
                                d_txt = "--" if loc_result.est_d_in is None else f"{loc_result.est_d_in:.1f} ({loc_result.est_d_source})"
                                print(f"LOCATION zone {loc_last_zone} -> {loc_result.zone} | est_d {d_txt}")
                                loc_last_zone = loc_result.zone
                                if sounds is not None and not lane_only and not one_junction:
                                    try:
                                        # STOP_POINT reuses the old pause-zone clip
                                        sounds.announce({"STOP_POINT": "PAUSE_ZONE"}.get(loc_result.zone, loc_result.zone))
                                    except Exception as e:
                                        print(f"Sound error: {e}")
                    now_mono = time.monotonic()
                    loc_status = location_status(loc, loc_result, now_mono, loc_enabled) if use_location else "OFF"
                    if loc_status == "OK" and loc_result.front.get("crossroad_visible"):
                        cross_seen_t = time.time()
                        cr_ = loc_result.front.get("crossroad_row")
                        if cr_ is not None and cr_ >= CROSS_NEAR_ROW:
                            cross_near_t = time.time()
                    if loc_status != loc_last_status:
                        print(f"LOCATION status {loc_status}")
                        loc_last_status = loc_status
                    # READ_SIGN gave up (false start, back to CONTINUE_TRAVEL): forget this approach
                    if (mode == "AUTO" and mission == "TRAVEL" and (sign_action is not None or keep_reading) and sign_zone_seen
                            and loc_status == "OK" and loc_result.zone == "CONTINUE_TRAVEL"):
                        print(f"MISSION READ_SIGN ended without a stop point, sign {sign_action} dropped")
                        sign_action, sign_how, keep_reading, sign_zone_seen = None, "", False, False
                    speed_mode = "NORMAL" if lane_only else auto_speed_mode(loc_result, loc_status, mission)
                    slow = speed_mode == "SLOW"
                    ratio = max(DC.AUTO_SLOW_SPEED / AUTO_SPEED, DC.SLOW_GAIN_MIN) if slow else 1.0
                    if slow != was_slow:
                        pid_integral = 0.0          # fresh integral for each slow stretch
                        was_slow = slow
                    drive_speed = DC.AUTO_SLOW_SPEED if slow else AUTO_SPEED

                    # SIGN_READING demo: the robot's sign reader (QUIZ3 reader + lighting fixes) on every frame,
                    # result shown as the HUD title. Motors only from the sticks (PRECISION).
                    if sign_demo and front_frame is not None:
                        try:
                            _, _, res_d, _, rv = SR.process(front_frame, sign_tracker, sign_zones, time.monotonic())
                            if rv:
                                sign_smoother = SignSmoother()
                            lab = sign_smoother.update(res_d.label)
                            b = sign_tracker.int_box
                            if b is not None:
                                sign_demo_seen_t = time.time()
                            elif sign_demo_label is not None and time.time() - sign_demo_seen_t > SIGN_DEMO_HOLD_S:
                                # sign gone: clear the label (and stale votes) -> the title fades out
                                sign_demo_label, sign_smoother, lab = None, SignSmoother(), "NONE"
                            sign_demo_raw = (f"raw {res_d.label} | {sign_tracker.state} | "
                                             f"box {'--' if b is None else b[2] - b[0]}px")
                            if lab in SIGN_LABELS:
                                if lab != sign_demo_label:
                                    print(f"{time.strftime('%H:%M:%S')} SIGN READING: {lab} ({sign_demo_raw})")
                                    chat.push(f"Sign read: {lab}", time.time())
                                    if sounds is not None:
                                        try:
                                            sounds.announce(f"SIGN_{lab}")
                                        except Exception:
                                            pass
                                sign_demo_label, sign_demo_t = lab, time.time()
                        except Exception as e:
                            print(f"Sign reader error: {e}")

                    # Intersection mode: after the one junction, re-center briefly in the new lane, then stop
                    if mode == "AUTO" and one_junction and one_junction_end:
                        tn_ = time.time()
                        if ij_cont_at and tn_ >= ij_cont_at:
                            ij_cont_at = 0.0
                            ij_say("CONT")          # continued travel in the new lane
                        if (tn_ >= one_junction_end and confident) or tn_ >= one_junction_end - ONE_JUNCTION_RECENTER_S + ONE_JUNCTION_RECENTER_MAX_S:
                            saber.drive(0, 0)
                            print("INTERSECTION demo done: turned and re-centered")
                            chat.push("Intersection done", time.time())
                            one_junction_end = 0.0
                            mode = set_mode(saber, ps5, "MANUAL", "intersection demo done")
                            isMoving = False

                    # FINISH: finish mat ahead (middle band) or under the robot (bottom band) while
                    # travelling / crossing -> FINISHING: hold the heading and drive onto the mat until its
                    # far edge reaches FINISH_EDGE_ROW (centre of the mat), then stop and go MANUAL.
                    # Checked before the road-end logic (the centre line ends where the mat starts).
                    # End mode: find the mat every frame (outline on screen, stop by its far edge)
                    mat_m = (mat_finder.find_mat(front_frame) if (program == "END_DETECT" and run_mode != "MANUAL_COURSE"
                                                                  and front_frame is not None and ui_screen == "HUD") else None)
                    if mode == "AUTO" and mission in ("TRAVEL", "CROSSING") and front_frame is not None and (not lane_only or end_only) and not one_junction:
                        a_hit = finish_ahead.update(front_frame)
                        b_hit = finish.update(front_frame)
                        if a_hit or b_hit:
                            m_, y_, n_ = finish_ahead.last
                            print(f"MISSION FINISHING: finish mat {'ahead' if a_hit else 'under'}"
                                  f" (mid mat {m_:.2f} navy {n_:.2f}) -> driving to the mat centre")
                            turn_svc.cancel()
                            mission, realigning, keep_reading = "FINISHING", False, False
                            sign_action, line_end, road_end, pause_until = None, False, False, 0.0
                            finish_start = time.time()
                            finish_heading = imu.heading() if imu is not None else None
                            if end_only and good_heading is not None:
                                finish_heading = good_heading     # straight-lane heading, not the current wiggle
                            finish_edge, finish_blind_s = None, None
                    else:
                        finish.reset()
                        finish_ahead.reset()
                    if mode == "AUTO" and mission == "FINISHING":
                        hf = imu.heading() if imu is not None else None
                        finish_edge = finish_detect.far_edge_row(front_frame) if front_frame is not None else None
                        done_why = None
                        if end_only:
                            if mat_m is not None or mat_seen_t < finish_start:
                                mat_seen_t = time.time()
                            fe = mat_m["far_row"] if mat_m is not None else None
                            mat_edge_n = mat_edge_n + 1 if (fe is not None and fe >= finish_detect.FINISH_EDGE_ROW) else 0
                            if mat_edge_n >= 2:
                                finish_edge = fe
                        if finish_edge is not None and finish_edge >= finish_detect.FINISH_EDGE_ROW:
                            done_why = f"mat far edge at row {finish_edge}"
                        elif finish_blind_s is not None and time.time() - finish_start >= finish_blind_s:
                            done_why = f"{FINISH_BLIND_IN:.0f} in past the line end"
                        elif end_only and mat_m is None and time.time() - mat_seen_t >= END_MAT_LOST_S:
                            done_why = f"mat not seen for {END_MAT_LOST_S:.1f} s"
                        elif time.time() - finish_start >= (END_FINISH_MAX_S if end_only else FINISH_MAX_S):
                            done_why = "time limit"
                        if done_why:
                            print(f"MISSION FINISH: stopped on the mat ({done_why}) -> victory dance")
                            saber.drive(0, 0)
                            mission = "DANCING"
                            dance_start = dance_flip_t = time.time()
                            dance_h0, dance_dir = (finish_heading if (end_only and finish_heading is not None) else hf), 1
                            finish_until = time.time() + DANCE_S + 8.0
                            if sound_ctrl is not None and os.path.exists(FINISH_SONG):
                                try:
                                    sound_ctrl.play_audio(FINISH_SONG)
                                except Exception as e:
                                    print(f"Sound error: {e}")
                            finish.reset()
                            finish_ahead.reset()
                        else:
                            ft = 0
                            if hf is not None and finish_heading is not None:
                                e = wrap180(IMU_SIGN * (hf - finish_heading))
                                ft = int(round(max(-HOLD_TURN_MAX, min(HOLD_TURN_MAX, -K_HOLD * e))))
                            saber.drive(DC.AUTO_SLOW_SPEED, ft)

                    if mode == "AUTO" and mission == "DANCING":
                        tnow = time.time()
                        hd = imu.heading() if imu is not None else None
                        back_err = wrap180(IMU_SIGN * (hd - dance_h0)) if (hd is not None and dance_h0 is not None) else None
                        if (tnow - dance_start >= DANCE_S and back_err is not None and abs(back_err) > DANCE_BACK_DEG
                                and tnow - dance_start < DANCE_S + DANCE_BACK_MAX_S):
                            # dance over: one last rotation back to the heading it finished with (looking straight)
                            size = max(REALIGN_TURN_MIN, min(DANCE_TURN, int(2 * abs(back_err))))
                            saber.drive(0, -size if back_err > 0 else size)
                        elif tnow - dance_start >= DANCE_S:
                            saber.drive(0, 0)
                            print(f"MISSION FINISH: dance done (heading error {back_err if back_err is None else round(back_err, 1)} deg)")
                            mode = set_mode(saber, ps5, "MANUAL", "FINISH")
                            isMoving = False
                            mission = "TRAVEL"
                        else:
                            hd = imu.heading() if imu is not None else None
                            err = wrap180(IMU_SIGN * (hd - dance_h0)) if (hd is not None and dance_h0 is not None) else None
                            reached = err is not None and (err >= DANCE_DEG if dance_dir > 0 else err <= -DANCE_DEG)
                            # first swing is half as long (starts from the centre)
                            half = DANCE_HALF_MAX_S * (0.5 if dance_flip_t == dance_start else 1.0)
                            if reached or tnow - dance_flip_t >= half:
                                dance_dir, dance_flip_t = -dance_dir, tnow
                            saber.drive(0, dance_dir * DANCE_TURN)

                    if mode == "AUTO" and mission not in ("FINISHING", "DANCING"):
                        now = time.time()
                        h = imu.heading() if imu is not None else None

                        confident = line_confident(centers, line)
                        intersection_done = False

                        # MISSION 1: READ_SIGN starts -> stop and read the sign (once per intersection)
                        if (mission == "TRAVEL" and sign_action is None and not keep_reading and not lane_only
                                and loc_status == "OK" and loc_result.zone == "READ_SIGN"):
                            mission, read_start, sign_raw = "READING", now, "--"
                            ij_say("READ")
                            sign_tracker.reset()
                            sign_smoother = SignSmoother()
                            realigning = False
                            print("MISSION READING: stopped to read the sign")
                        if loc_status == "OK" and loc_result is not None and loc_result.zone == "READ_SIGN":
                            sign_zone_seen = True
                        early = (mission == "TRAVEL" and sign_action is None and not keep_reading and now >= early_read_at
                                 and not lane_only)
                        if mission == "READING" or (keep_reading and mission == "TRAVEL" and sign_action is None) or early:
                            label = "NONE"
                            if front_frame is not None:
                                try:
                                    if CHECK_FRAMES:
                                        assert front_frame.shape == NATIVE_SHAPE, f"sign input {front_frame.shape}"
                                    _, _, res, _, reset_votes = SR.process(front_frame, sign_tracker, sign_zones,
                                                                           time.monotonic())
                                    if reset_votes:
                                        sign_smoother = SignSmoother()
                                    label = sign_smoother.update(res.label)
                                    if res.label in SIGN_LABELS:
                                        raw_streak = (res.label, raw_streak[1] + 1 if raw_streak[0] == res.label else 1)
                                        if raw_streak[1] >= RAW_STREAK_MIN:
                                            raw_recent = (res.label, now)
                                    else:
                                        raw_streak = ("", 0)
                                    b = sign_tracker.int_box
                                    need = int(SR.TRIGGER_WIDTH * front_frame.shape[1])
                                    sign_raw = (f"raw {res.label} | {sign_tracker.state} | "
                                                f"box {'--' if b is None else b[2] - b[0]}px (need {need})")
                                except Exception as e:
                                    print(f"Sign reader error: {e}")
                            if label in SIGN_LABELS:
                                sign_action, keep_reading = label, False
                                sign_how = "read" if mission == "READING" else ("read early" if early else "read moving")
                                print(f"MISSION reader: {sign_raw}")
                                if front_frame is not None:
                                    save_sign_snapshot(writer.session_dir, front_frame, sign_tracker.int_box,
                                                       label, sign_how.replace(" ", "_"))
                                print(f"MISSION sign {sign_action} read"
                                      f"{' on the move' if mission == 'TRAVEL' else ''}, driving to the stop point")
                            elif (mission == "READING" and now - read_start > SIGN_READ_TIMEOUT_S and raw_recent
                                    and now - raw_recent[1] <= RAW_STREAK_KEEP_S):
                                sign_action, keep_reading, sign_how = raw_recent[0], False, "read (streak)"
                                print(f"MISSION sign {sign_action} from {RAW_STREAK_MIN}+ raw frames in a row (vote incomplete)")
                            elif mission == "READING" and now - read_start > SIGN_READ_TIMEOUT_S:
                                keep_reading = True
                                print(f"MISSION reader after {SIGN_READ_TIMEOUT_S:.0f} s: {sign_raw}")
                                if front_frame is not None:
                                    save_sign_snapshot(writer.session_dir, front_frame, sign_tracker.int_box,
                                                       "NONE", "stopped_timeout")
                                print(f"MISSION sign not read in {SIGN_READ_TIMEOUT_S:.0f} s stopped -> "
                                      f"reading on the way to the stop point")
                            if mission == "READING" and (sign_action is not None or keep_reading):
                                mission = "TRAVEL"
                                line_last_seen = now        # resume lane centering cleanly
                                good_heading, heading_hist = h, []
                                pid_integral, pid_prev_error = 0.0, None
                            if sign_action is not None and one_junction:
                                ij_say("READ")
                                ij_say(sign_action)
                            if sign_action is not None and label in SIGN_LABELS:
                                if sounds is not None:
                                    try:
                                        sounds.announce(f"SIGN_{sign_action}")
                                    except Exception:
                                        pass

                        if course_h0 is None and h is not None:
                            course_h0 = h
                        # MISSION 2: stop point -> (back up if late) -> stop -> act
                        # zone missed (see ZONE_MISS_*): corner at the stop distance, sign already read
                        corner_stop = False
                        if (mission == "TRAVEL" and sign_action is not None and loc_status == "OK"
                                and loc_result.zone == "CONTINUE_TRAVEL"
                                and (last_junction_t == 0.0 or now - last_junction_t >= ZONE_MISS_AFTER_S)):
                            if loc_result.front_ts != zone_miss_ts:
                                zone_miss_ts = loc_result.front_ts
                                cdv = loc_result.corner.get("corner_d_est")
                                hit = cdv is not None and cdv <= LC.PAUSE_TARGET_D + 2.0
                                zone_miss_n = zone_miss_n + 1 if hit else 0
                                zone_miss_d = cdv if hit else None
                            corner_stop = zone_miss_n >= ZONE_MISS_CONFIRM_N
                            if corner_stop:
                                print(f"MISSION zone missed: corner d~{zone_miss_d:.1f} with sign {sign_action}"
                                      f" read, zone still CONTINUE_TRAVEL -> stop point here")
                        else:
                            zone_miss_n = 0
                        stop_hit = (mission == "TRAVEL" and not lane_only
                                    and (line_end or corner_stop or (loc_status == "OK" and loc_result.zone == "STOP_POINT")))
                        if stop_hit and not line_end and loc_status == "OK":
                            cr_ = loc_result.front.get("crossroad_row")
                            if (cr_ is not None and cr_ < CROSS_FAR_ROW and now - cross_near_t > CROSS_NEAR_KEEP_S):
                                stop_hit, corner_stop, zone_miss_n = False, False, 0
                                if now - far_veto_print_t > 1.0:
                                    far_veto_print_t = now
                                    if loc is not None and loc_result.zone == "STOP_POINT":
                                        loc.reset()       # zone latched on the flare: detect the approach again
                                    print(f"MISSION stop ignored: crossroad still far (row {cr_:.0f}),"
                                          f" corner d {loc_result.corner.get('corner_d_est')} is a road flare")
                        if stop_hit:
                            keep_reading = False
                            junction_snap, junction_open = copy.deepcopy(course), True
                            node = course.arrive()
                            cues = loc_result.cues if loc_result is not None else {}
                            if sign_action is None and raw_recent and now - raw_recent[1] <= RAW_STREAK_KEEP_S:
                                sign_action, sign_how = raw_recent[0], "read (streak)"
                                print(f"MISSION sign {sign_action} from a raw streak at the stop point")
                            read = sign_action
                            # A read sign is final (the map never overrides it: its grid position can be wrong).
                            # No sign: STRAIGHT; at a road end (line_end) straight is impossible -> the one open side.
                            action, why = read, "sign"
                            road_end = line_end
                            if read is None:
                                action, why = (ROAD_END_FALLBACK, "no sign, road ends: default turn") if line_end \
                                    else (SIGN_FALLBACK, "no sign: STRAIGHT")
                                sign_how = "not read"
                            elif line_end and read == "STRAIGHT":
                                action, why = ROAD_END_FALLBACK, "STRAIGHT read but the road ends: default turn"
                                sign_how = "road end"
                            print(f"COURSE junction #{course.count} {node} heading {course.heading}: sign {read} -> {action} ({why})"
                                  f" | openings {cues.get('open_n')}{' | LINE END' if line_end else ''}")
                            if action is None:
                                saber.drive(0, 0)
                                mode = set_mode(saber, ps5, "MANUAL", why)
                                isMoving = False
                            if action != read:
                                sign_how = "not read" if read is None else "map"
                            sign_action = action
                            if action is not None:
                                jlog = {"n": course.count, "node": node, "head": course.heading, "read": read,
                                        "act": action, "how": sign_how, "by": cues.get("stop_by") or "?",
                                        "d": cues.get("stop_d"), "rest": None, "t0": now}
                                stop_d = None if line_end else (zone_miss_d if corner_stop else cues.get("stop_d"))
                                over = (LC.PAUSE_TARGET_D - stop_d) if stop_d is not None else FALLBACK_OVERSHOOT_IN
                                by = "line end" if line_end else ("corner (zone missed)" if corner_stop
                                                                  else (cues.get("stop_by") or "?"))
                                jlog["by"] = by
                                print(f"MISSION STOP POINT by {by} ({'' if line_end else loc_result.zone_trigger})"
                                      f" | overshoot {over:+.1f} in | sign {sign_action}")
                                if line_end:
                                    over = -ROAD_END_CREEP_IN       # road end: the turn starts too early otherwise
                                elif over < 0:
                                    over = 0.0                      # early stop: never creep forward (made turns late)
                                elif BACKUP_ONLY_FOR_TURNS and sign_action not in ("LEFT", "RIGHT"):
                                    if over >= LATE_TOL_IN:
                                        print(f"MISSION no backup for {sign_action} (overshoot {over:.1f} in ignored)")
                                    over = 0.0
                                backup_dir = 1 if over > 0 else -1
                                if abs(over) >= LATE_TOL_IN:
                                    backup_s = min(BACKUP_MAX_S, abs(over) / BACKUP_IN_S)
                                    mission, backup_until = "BACKUP", now + backup_s
                                    print(f"MISSION {'BACKUP' if over > 0 else 'CREEP forward'} {abs(over):.1f} in ({backup_s:.1f} s)")
                                else:
                                    mission = "STOPPED"
                                    pause_until = now + (STOP_SIGN_S if sign_action == "STOP" else (0.0 if one_junction and sign_action == "STRAIGHT" else STOP_POINT_S))
                                stop_checked, stop_start = abs(over) >= LATE_TOL_IN or line_end, now   # moved: no second check
                                realigning = False
                            line_end = False
                        if mission == "BACKUP" and now >= backup_until:
                            mission, stop_start = "STOPPED", now
                            pause_until = now + (STOP_SIGN_S if sign_action == "STOP" else (0.0 if one_junction and sign_action == "STRAIGHT" else STOP_POINT_S))
                        # at rest: re-measure with the corner detector (the robot coasts after the stop fires)
                        if (mission == "STOPPED" and not stop_checked and now - stop_start >= STOP_SETTLE_S
                                and loc_status == "OK"):
                            stop_checked = True
                            rest_d = loc_result.corner.get("corner_d_est")
                            if rest_d is not None:
                                rest_over = LC.PAUSE_TARGET_D - rest_d
                                print(f"MISSION at rest d={rest_d:.1f} ({rest_over:+.1f} in past the target)")
                                jlog["rest"] = rest_d
                                if rest_over >= LATE_TOL_IN and not (BACKUP_ONLY_FOR_TURNS
                                                                     and sign_action not in ("LEFT", "RIGHT")):
                                    backup_s = min(BACKUP_MAX_S, rest_over / BACKUP_IN_S)
                                    mission, backup_until = "BACKUP", now + backup_s
                                    print(f"MISSION BACKUP {rest_over:.1f} in ({backup_s:.1f} s at +{BACKUP_SPEED})")
                            else:
                                print("MISSION at rest: no corner reading, keeping position")
                        if mission == "STOPPED" and now >= pause_until:
                            pause_until = 0.0
                            line_last_seen = now
                            good_heading, heading_hist = h, []
                            pid_integral, pid_prev_error = 0.0, None
                            turn_dir = sign_action if sign_action in ("LEFT", "RIGHT") else (ROAD_END_FALLBACK if road_end else None)
                            if lane_only:
                                turn_dir = None       # Lane / End modes: never turn (belt and braces)
                            if turn_dir is not None:
                                out = turn_svc.start(turn_dir, h)
                                print(f"MISSION TURNING {turn_dir} | heading {h} | {out.status} {out.reason}")
                                if out.status == "RUNNING":
                                    mission = "TURNING"
                                else:
                                    mission = "TRAVEL"
                                    mode = set_mode(saber, ps5, "MANUAL", f"turn could not start ({out.reason})")
                                    isMoving = False
                            else:
                                mission, cross_until = "CROSSING", now + CROSS_TIME_S
                                print(f"MISSION CROSSING ({sign_action}) {CROSS_TIME_S:.1f} s lane centering")
                        if mission == "CROSSING" and now >= cross_until:
                            intersection_done = True

                        if one_junction and mission in ("TURNING", "CROSSING"):
                            ij_say("ENTER")
                        paused = mission in ("READING", "STOPPED", "BACKUP")
                        if loc is not None and paused != loc_stopped_sent:
                            loc.set_stopped(paused)
                            loc_stopped_sent = paused

                        # Good heading: newest confident-line heading at least GOOD_LAG old
                        # (the lag keeps the start of a kick out of it)
                        if h is not None and not realigning and not paused and mission in ("TRAVEL", "CROSSING"):
                            heading_hist = [p for p in heading_hist if now - p[0] <= HISTORY_TIME]
                            heading_hist.append((now, h, confident and abs(offset_px) <= GOOD_MAX_ERR_PX))
                            older = [hh for (t, hh, c) in heading_hist if c and now - t >= GOOD_LAG]
                            if older:
                                good_heading = older[-1]

                        # Drift (fast kick or slow push): too far from the good heading -> realign
                        hold_err = wrap180(IMU_SIGN * (h - good_heading)) if (h is not None and good_heading is not None) else None
                        if (not paused and mission in ("TRAVEL", "CROSSING") and not realigning
                                and hold_err is not None and abs(hold_err) > DRIFT_DEG):
                            realigning = True
                            realign_start = now
                            realign_boost, realign_ref_err, realign_ref_t = 0, None, now
                            turn = 0                    # ramp up from 0, no jerk
                            print(f"KICK: off by {hold_err:+.0f} deg, heading {h:.1f}, going back to {good_heading:.1f}")

                        if mission == "TURNING":
                            out = turn_svc.update(h, now if h is not None else None, offset_px, confident)
                            line_last_seen = now
                            if out.status == "RUNNING":
                                saber.drive(out.speed, out.turn)
                                if now - tuning_last_print >= 0.25:
                                    tuning_last_print = now
                                    off = f"{offset_px:+.0f}" if offset_px is not None else "--"
                                    print(f"TURN {out.phase} | rotated {out.rotated_deg:5.1f} | off {off} | cmd {out.speed},{out.turn:+d}")
                            elif out.status == "DONE":
                                saber.drive(0, 0)
                                print(f"MISSION turn DONE (rotated {out.rotated_deg:.1f} deg) -> lane centering")
                                boost_until = now + BOOST_TIME
                                intersection_done = True
                            else:
                                saber.drive(0, 0)
                                mission = "TRAVEL"
                                mode = set_mode(saber, ps5, "MANUAL", f"turn failed ({out.reason})")
                                isMoving = False
                        elif mission == "BACKUP":
                            saber.drive(backup_dir * BACKUP_SPEED, 0)    # straight back by the overshoot (or road-end creep)
                            turn = 0
                            line_last_seen = now
                        elif paused:
                            # Stopped: no HOLD/REALIGN, no line-lost time; vision/location/narration keep running
                            saber.drive(0, 0)
                            turn = 0
                            line_last_seen = now
                        elif realigning:
                            realign_err = hold_err
                            if realign_err is None or now - realign_start > REALIGN_TIMEOUT:
                                realigning = False
                                turn_svc.cancel(); mode = set_mode(saber, ps5, "MANUAL", "realign failed")
                                isMoving = False
                            elif confident and abs(realign_err) <= REALIGN_DONE_DEG:
                                realigning = False      # line confidently in view again: line centering
                                heading_hist = []       # start the good-heading history fresh
                                line_last_seen = now
                                pid_integral = 0.0
                                pid_prev_error = None
                                boost_until = now + BOOST_TIME
                                print(f"REALIGN done ({realign_err:+.1f} deg), boost {BOOST_TIME:.1f} s")
                            else:
                                # Turn toward the target heading (and hold it) until the line is confident.
                                # + error = rotated right of the good heading -> turn left (negative)
                                # stall boost: the heading must come back; if it doesn't, push harder
                                if realign_ref_err is None or abs(realign_err) <= abs(realign_ref_err) - REALIGN_STALL_DEG:
                                    realign_ref_err, realign_ref_t = realign_err, now
                                    if realign_boost and realign_ref_err is not None:
                                        realign_start = max(realign_start, now - REALIGN_TIMEOUT + 1.5)  # progress: time left
                                elif now - realign_ref_t >= REALIGN_STALL_S:
                                    realign_boost = min(REALIGN_BOOST_MAX - REALIGN_TURN_MIN, realign_boost + REALIGN_BOOST_STEP)
                                    realign_ref_t = now
                                    print(f"REALIGN stalled at {realign_err:+.1f} deg -> turn boost +{realign_boost}")
                                if abs(realign_err) > REALIGN_DONE_DEG:
                                    size = max(REALIGN_TURN_MIN, min(REALIGN_TURN_MAX, K_REALIGN * abs(realign_err)))
                                    size = min(REALIGN_BOOST_MAX, size + realign_boost)
                                    target = -size if realign_err > 0 else size
                                else:
                                    target = 0          # on the target heading: go straight, wait for a confident line
                                turn = int(round(turn + max(-REALIGN_TURN_STEP, min(REALIGN_TURN_STEP, target - turn))))
                                # spin in place while far off (no sideways drift), creep forward once close
                                speed = REALIGN_SPEED if abs(realign_err) <= CREEP_DEG else 0
                                saber.drive(speed, turn)
                        elif confident:
                            # Camera PID only on a confident line (stronger right after a realign)
                            line_last_seen = now
                            boosting = now < boost_until
                            dt = now - pid_prev_time if pid_prev_error is not None else 0.0
                            # slow mode: gains/limit scaled by max(speed ratio, SLOW_GAIN_MIN), plus an
                            # integral term (SLOW_KI) that builds up against a steady pull
                            kp = (KP_BOOST if boosting else KP) * ratio
                            kd = (KD_BOOST if boosting else KD) * ratio
                            limit = scaled_limit(TURN_LIMIT, ratio) if slow else TURN_LIMIT
                            turn, pid_integral = pid_turn(offset_px, pid_integral, pid_prev_error, dt, kp, kd, limit,
                                                          DC.SLOW_KI if slow else None, DC.SLOW_I_LIMIT if slow else None)
                            pid_prev_error = offset_px
                            pid_prev_time = now
                            saber.drive(drive_speed, turn)
                        elif now - line_last_seen <= LINE_LOST_TIME:
                            # No confident line (gap, glare, floor): don't chase it
                            hold_max = scaled_limit(HOLD_TURN_MAX, ratio) if slow else HOLD_TURN_MAX
                            if hold_err is not None:
                                turn = int(round(max(-hold_max, min(hold_max, -K_HOLD * hold_err))))  # hold good heading
                            elif slow:
                                turn = max(-hold_max, min(hold_max, turn))
                            saber.drive(drive_speed, turn)  # without a good heading: keep the last turn
                        elif end_only and mission == "TRAVEL":
                            # End mode: the centre line ends at the mat -> drive onto it holding the lane heading
                            print("MISSION FINISHING (End mode): line ended -> driving to the mat centre")
                            turn_svc.cancel()
                            mission, realigning = "FINISHING", False
                            finish_start = now
                            finish_heading = good_heading if good_heading is not None else h
                            finish_edge, finish_blind_s, mat_edge_n = None, None, 0
                        elif lane_only:
                            # LANE_CENTERING (QUIZ2 behaviour): line lost -> stop, MANUAL
                            turn_svc.cancel(); mode = set_mode(saber, ps5, "MANUAL", "line lost (lane centering)")
                            isMoving = False
                        elif one_junction and one_junction_end:
                            # Intersection mode, junction already done: line lost in the new lane -> just stop
                            saber.drive(0, 0)
                            print("INTERSECTION demo done: line lost after the junction")
                            one_junction_end = 0.0
                            mode = set_mode(saber, ps5, "MANUAL", "intersection demo done")
                            isMoving = False
                        elif (mission == "TRAVEL" and not one_junction and front_frame is not None
                              and finish_detect.mat_ahead_loose(front_frame)):
                            # centre line ended at the finish mat (not a T): approach the mat centre
                            print("MISSION FINISHING: line ended at the finish mat -> driving to the mat centre")
                            mission, sign_action, line_end, road_end = "FINISHING", None, False, False
                            finish_start, finish_heading, finish_edge, finish_blind_s = now, h, None, None
                        elif (mission == "TRAVEL" and not one_junction and not line_end and loc_status == "OK" and crossing_end_t > 0
                                and now - crossing_end_t <= FINISH_AFTER_CROSS_S
                                and cross_seen_t < crossing_end_t - FINISH_NO_CROSS_LEAD_S):
                            # line ended right after a crossing with no junction ahead: the finish
                            print(f"MISSION FINISHING: line ended {now - crossing_end_t:.1f} s after crossing, no crossroad"
                                  f" since -> finish (driving {FINISH_BLIND_IN:.0f} in onto the mat)")
                            mission, sign_action, line_end, road_end = "FINISHING", None, False, False
                            finish_start, finish_heading, finish_edge = now, h, None
                            finish_blind_s = FINISH_BLIND_IN / LC.SLOW_SPEED_IN_S
                        elif mission == "TRAVEL":
                            # center line ended (T / corner where the road ends): stop and act there
                            saber.drive(0, 0)
                            if not line_end:
                                print("MISSION center line ended at the intersection -> stop point (road end)")
                            line_end = True
                        elif mission == "CROSSING":
                            # crossing the intersection: center line gaps / crossroad dashes are expected.
                            # Hold the heading the robot had at the stop point instead of giving up.
                            if hold_err is not None:
                                turn = int(round(max(-HOLD_TURN_MAX, min(HOLD_TURN_MAX, -K_HOLD * hold_err))))
                            saber.drive(drive_speed, turn)
                        else:
                            turn_svc.cancel(); mode = set_mode(saber, ps5, "MANUAL", "line lost")
                            isMoving = False
                        if intersection_done:
                            print(f"MISSION intersection done ({sign_action}) -> TRAVEL, watching for the next sign")
                            course.done(sign_action, h, course_h0)
                            junction_open = False
                            if jlog:
                                fd = lambda v: f"{v:.1f}" if v is not None else "--"
                                jlog_line = (f"#{jlog['n']} {jlog['node']} {jlog['head']}: {jlog['act']}"
                                             f"{'' if jlog['how'] in ('', 'read', 'read moving') else ' (' + jlog['how'] + ')'}"
                                             f" | stop {jlog['by']} d{fd(jlog['d'])} rest {fd(jlog['rest'])}"
                                             f" | {now - jlog['t0']:.1f} s -> {course.where()}")
                                print("JUNCTION " + jlog_line)
                                jlog = {}
                            was_crossing = mission == "CROSSING"
                            if was_crossing:
                                crossing_end_t = now
                            mission, sign_action, sign_how, keep_reading = "TRAVEL", None, "", False
                            line_last_seen = now    # fresh line-lost grace after the intersection
                            # the old sign is only passed again after going straight; after a turn it is behind
                            early_read_at = now + (EARLY_READ_AFTER_S if was_crossing else 0.0)
                            if one_junction:
                                one_junction_end = now + ONE_JUNCTION_RECENTER_S
                                early_read_at = now + 3600.0     # no second sign in this mode
                                print("INTERSECTION demo: junction done -> re-centering, then stop")
                                ij_say("EXIT")
                                ij_cont_at = now + IJ_CONT_AFTER_S
                            last_junction_t, zone_miss_n = now, 0
                            raw_streak, raw_recent = ("", 0), None
                            sign_zone_seen, line_end, road_end = False, False, False
                            # fresh reader: the vote smoother still held the last sign's votes, so early
                            # reading "re-read" it with no sign in view (run 20261210_162024: stuck on STRAIGHT)
                            sign_tracker.reset()
                            sign_smoother = SignSmoother()
                            sign_raw = "--"
                            pause_until = 0.0
                            good_heading, heading_hist = h, []
                            pid_integral, pid_prev_error = 0.0, None
                            turn = 0
                            if loc is not None and loc_enabled:
                                loc_session_id += 1          # fresh zone machine: CONTINUE_TRAVEL
                                loc.enable(loc_session_id)
                                loc_result, loc_last_zone = None, "CONTINUE_TRAVEL"
                        if mode == "AUTO" and mission != "TURNING" and (realigning or now - tuning_last_print >= 0.5):
                            tuning_last_print = now
                            err_txt = f"{offset_px:+.0f}" if offset_px is not None else "--"
                            h_txt = f"{h:.1f}" if h is not None else "--"
                            g_txt = f"{good_heading:.1f}" if good_heading is not None else "--"
                            if realigning:
                                print(f"REALIGN | heading {h_txt} -> {g_txt} | off {realign_err:+.1f} deg | dashes {len(centers)}{' OK' if confident else ''} | turn {turn:+d}")
                            elif mission == "READING":
                                print(f"READING sign {now - read_start:.1f} s | {sign_raw}")
                            elif mission == "BACKUP":
                                print(f"BACKUP {max(0.0, backup_until - now):.1f} s left")
                            elif mission == "TURNING":
                                pass
                            elif paused:
                                print(f"PAUSED {pause_until - now:.1f} s | err {err_txt} px | dashes {len(centers)}")
                            else:
                                state = ("PID+BOOST" if now < boost_until else "PID") if confident else "HOLD"
                                print(f"{state} {speed_mode} {drive_speed} | err {err_txt} px | dashes {len(centers)} | heading {h_txt} | good {g_txt} | turn {turn:+d}")
                    side_frame, _ = side_cam.latest()
                    if blocky:
                        canvas = None
                    else:
                        canvas = dual_camera.compose_panels(front_panel, side_frame)

                    if use_location and not blocky:
                        if mode == "AUTO":
                            drive_txt = (f"{mission} {sign_action or ''}" if mission != "TRAVEL"
                                         else f"PAUSED {max(0.0, pause_until - time.time()):.1f}s {sign_action or ''}" if pause_until
                                         else f"{speed_mode} {drive_speed} {sign_action or ''}")
                        else:
                            drive_txt = ""
                        draw_location(canvas, loc_result, loc_status, now_mono, drive_txt)
                    if mode == "AUTO" and not blocky:
                        if mission == "READING":
                            draw_sign_banner(canvas, "READING SIGN...", sign_raw, (0, 255, 255))
                        elif keep_reading and sign_action is None:
                            draw_sign_banner(canvas, "READING (moving)", sign_raw, (0, 255, 255))
                        elif sign_action is not None:
                            if sign_how == "not read":
                                draw_sign_banner(canvas, f"FALLBACK {sign_action}", "no sign read", (0, 140, 255))
                            elif sign_how == "road end":
                                draw_sign_banner(canvas, f"ROAD END {sign_action}", "", (0, 140, 255))
                            else:
                                draw_sign_banner(canvas, sign_action, "", SIGN_BANNER_COLORS.get(sign_action))

                    if (mode == "AUTO" or jlog_line) and not blocky:
                        cv2.putText(canvas, f"COURSE {course.where()} | {jlog_line}", (8, canvas.shape[0] - 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                    # Status: mode, per-camera FPS, snapshot count, REC
                    if mode == "AUTO":
                        err_txt = f"{offset_px:+.0f}" if offset_px is not None else "--"
                        drv = "PAUSED" if pause_until else f"{speed_mode} {drive_speed}"
                        sign_txt = sign_action or ("reading..." if mission == "READING" or keep_reading else "--")
                        mode_txt = (f"AUTO {mission}{' REALIGN' if realigning else ''} | SIGN {sign_txt} | {drv}"
                                    f" | err {err_txt} px | turn {turn:+d}")
                    else:
                        mode_txt = f"Mode: {mode}"
                    status = (f"{'REC | ' if burst_on else ''}{mode_txt} | FPS F{front_cam.fps():.0f} S{side_cam.fps():.0f}"
                              f" | Snaps {snapshot_count}")

                    if blocky:
                        for ev in disp.poll_events():
                            if ev == "TOGGLE_DEBUG":
                                hud_debug = not hud_debug
                            elif ev.startswith("MENU_SELECT:") and ui_screen == "MENU":
                                try:
                                    menu_index = menu_select_req = int(ev.split(":")[1])
                                except ValueError:
                                    pass
                            elif ev == "TOGGLE_AUTO" and ui_screen == "HUD" and not manual_course and not sign_demo:
                                eye_toggle_req = True
                            elif ev == "TOGGLE_VIEW" and hud_debug:
                                front_view.mode = "fit" if front_view.mode == "cover" else "cover"
                        if not hud_debug and front_view.mode != "cover":
                            front_view.mode = "cover"
                        loc_ok_res = (loc_result if (use_location and loc_status not in ("OFF", "OFFLINE")
                                                     and not lane_only) else None)   # lane centering: lane only
                        reading_box = (sign_tracker.int_box if (mode == "AUTO" and (mission == "READING" or keep_reading))
                                       or sign_demo else None)
                        if reading_box is not None and front_frame is not None:
                            reading_box = fit_frame_box(front_frame, reading_box)
                        sign_lab = (sign_demo_label or "SIGN") if sign_demo else "SIGN"
                        side_txt = None
                        if loc_ok_res is not None and loc_ok_res.side:
                            sr = loc_ok_res.side.get("side_road_clean")
                            if sr is not None:
                                side_txt = f"side road {sr:.2f}{' L' if loc_ok_res.side.get('side_road_left') else ''}"
                        ov = {"line": line, "centers": centers, "rejected": dash_detector.last_rejected(),
                              "center_x": dash_detector.CENTER_X, "lookahead_y": LOOKAHEAD_Y,
                              "roi_top": int(dash_detector.ROI_TOP * dash_detector.FRAME_H),
                              "frame_h": dash_detector.FRAME_H,
                              "search_area": [tuple(p) for p in np.asarray(dash_detector.SEARCH_AREA).reshape(-1, 2)],
                              "loc_annotations": loc_ok_res.annotations if loc_ok_res is not None else None,
                              "sign_box": reading_box, "sign_label": sign_lab if reading_box is not None else None,
                              "side_text": side_txt}
                        vw = front_view.get(front_frame.shape if front_frame is not None else NATIVE_SHAPE)
                        disp_front = front_frame
                        if mat_m is not None and front_frame is not None:
                            disp_front = mat_finder.draw_mat(front_frame.copy(), mat_m, None)   # outline + far edge
                        canvas = None if ui_screen == "MENU" else hud_canvas.compose_blocky_canvas(
                            disp_front, side_frame, ov, vw, side_view,
                            {"debug": hud_debug, "side_live": side_frame is not None})   # menu: not shown, skip

                        # title set here: countdown, GO, Sign Reading result
                        tn = time.time()
                        title_override = None
                        if countdown_until:
                            title_override = {"text": str(max(1, math.ceil(countdown_until - tn))), "color": (255, 255, 255),
                                              "sub": MENU_ITEMS[MENU_MODES.index(countdown_mode)] if countdown_mode else None}
                        elif tn < go_until:
                            title_override = {"text": "GO", "color": (80, 230, 80), "sub": None}
                        elif sign_demo and sign_demo_label is not None:
                            # no label -> no title: the screen fades the last one out
                            title_override = {"text": sign_demo_label,
                                              "color": hud_state.TITLE_COLORS.get(sign_demo_label, (255, 255, 255)),
                                              "sub": sign_demo_raw if hud_debug else None}

                        # HUD state (display only: reads existing variables)
                        est_d = loc_result.est_d_in if (loc_result is not None and loc_status == "OK") else None
                        exec_action = None
                        if mode == "AUTO" and mission == "TURNING":
                            exec_action = sign_action if sign_action in ("LEFT", "RIGHT") else (
                                ROAD_END_FALLBACK if road_end else None)
                        elif mode == "AUTO" and mission == "CROSSING":
                            exec_action = "STRAIGHT"
                        lr = loc_result if (loc_status == "OK" and not lane_only) else None
                        cd = lr.corner.get("corner_d_est") if lr is not None else None
                        hs = {
                            "mode": mode, "mission": mission, "realigning": realigning,
                            "sign_action": sign_action, "sign_how": sign_how, "keep_reading": keep_reading,
                            "sign_raw": sign_raw, "exec_action": exec_action,
                            "paused_s": max(0.0, pause_until - time.time()) if pause_until else None,
                            "speed_mode": speed_mode, "drive_speed": drive_speed,
                            "lane_ok": line is not None, "lane_lost_s": time.time() - lane_last_ok,
                            "err_px": offset_px, "turn": int(turn), "center_tol_px": CENTER_TOL_PX,
                            "loc_status": loc_status if use_location else "DISABLED",
                            "loc_age_s": (now_mono - loc_result.front_ts) if loc_result is not None else None,
                            "loc_stale_s": LC.STALE_AFTER_S,
                            "zone": lr.zone if lr is not None else None,
                            "sign_cue": bool(lr.cues.get("sign_read_ready")) if lr is not None else False,
                            "stop_cue": bool(lr.cues.get("stop_point_ready")) if lr is not None else False,
                            "crossroad": bool(lr.front.get("crossroad_visible")) if lr is not None else False,
                            "junction": course.count, "xp_frac": xp.update(course.count, est_d),
                            "course_line": f"COURSE {course.where()} | {jlog_line}", "junction_line": jlog_line,
                            "loc_line": (f"d~{'--' if est_d is None else f'{est_d:.0f}in ({lr.est_d_source})'}"
                                         f"  {lr.processing_ms:.0f}ms  age {(now_mono - lr.front_ts) * 1000:.0f}ms"
                                         if lr is not None else f"location {loc_status}"),
                            "corner_line": (f"corner d~{'--' if cd is None else f'{cd:.1f}'} | by: {lr.zone_trigger}"
                                            if lr is not None else None),
                            "snap_lit": time.time() < snap_lit_until, "snapshot_count": snapshot_count,
                            "rec_on": burst_on, "fps_front": front_cam.fps(), "fps_side": side_cam.fps(),
                            "debug": hud_debug, "view_mode": front_view.mode, "flash_until": flash_until,
                            "finished": time.time() < finish_until,
                            "run_mode": run_mode, "title_override": title_override,
                        }
                        chat_watch.update(hs, time.time())
                        if time.time() - hud_last_send >= 1.0 / HUD_SEND_HZ:
                            hud_last_send = time.time()
                            hs["chat"] = chat.recent(time.time())
                            disp.set_hud(hud_state.build_hud_state(hs, time.time()))

                    # Snapshot and burst captures
                    take_burst = burst_on and current_time >= next_burst_time
                    if snapshot_requested or take_burst:
                        images = {}
                        if front_frame is not None:
                            images["front_raw"] = front_frame
                        if side_frame is not None:
                            images["side_raw"] = side_frame
                        if snapshot_requested:
                            if canvas is not None:
                                images["display"] = canvas.copy() if blocky else dual_camera.compose_screen(canvas, status)
                        heading = h if h is not None else (imu.heading() if imu is not None else None)
                        index = writer.submit(images, {
                            "mode": mode,
                            "imu_heading": "" if heading is None else f"{heading:.1f}",
                            "dash_count": len(centers),
                            "offset_px": "" if offset_px is None else f"{offset_px:.1f}",
                            "angle_deg": "" if angle_deg is None else f"{angle_deg:.1f}",
                            "confident": line_confident(centers, line),
                            **location_csv_fields(loc_result, loc_status, now_mono),
                            "mission": mission, "sign_action": sign_action or "",
                        })
                        if snapshot_requested and index is not None:
                            snapshot_count += 1
                            flash_number = snapshot_count
                            flash_until = current_time + FLASH_TIME
                            snap_lit_until = current_time + hud_state.SNAP_LIT_S
                            ps5.rumble(0.4, 0.4, 150)
                        if take_burst:
                            next_burst_time = current_time + BURST_INTERVAL
                        snapshot_requested = False

                    if current_time < flash_until and not blocky:
                        dual_camera.draw_snapshot_flash(canvas, flash_number)
                    if not disp._ui_proc.is_alive():
                        # Esc / window closed on the screen: quit the whole program (same path as Ctrl+C)
                        print("Screen closed (Esc) -> stopping the robot program")
                        raise KeyboardInterrupt
                    if canvas is not None:
                        disp.set_frame(canvas)
                    if status != last_status and not blocky:
                        disp.set_status(status, position="top", bg_color=(20, 20, 20), text_color=(255, 255, 255))
                        last_status = status
                except Exception as e:
                    print(f"Display frame error: {e}")
                tick_times.append(time.perf_counter() - tick_start)
            # Reset PS5 request variables for next loop
            if ps5.control_request["reqMade"]:
                ps5.reset_controller_state()
                
            # Provide a brief sleep to allow worker threads to catch up to main loop
            time.sleep(.001)

            # Main-loop timing (compare with --no-location)
            loop_now = time.perf_counter()
            loop_times.append(loop_now - loop_prev)
            loop_prev = loop_now
            if current_time - timing_last_print >= TIMING_PRINT_S and tick_times:
                lt = sorted(loop_times)
                tt = sorted(tick_times)
                extra = ""
                if loc_result is not None:
                    extra = f" | worker {loc_result.processing_ms:.1f} ms"
                print(f"TIMING loop median {statistics.median(lt) * 1000:.2f} ms p99 {lt[int(0.99 * (len(lt) - 1))] * 1000:.2f} max {lt[-1] * 1000:.1f}"
                      f" | display tick median {statistics.median(tt) * 1000:.1f} ms max {tt[-1] * 1000:.1f} ({len(tt)} ticks)"
                      f" | location {'ON' if use_location else 'OFF'}{extra}"
                      f" | layout {DISPLAY_LAYOUT} | cam FPS F{front_cam.fps():.1f} S{side_cam.fps():.1f}")
                loop_times, tick_times = [], []
                timing_last_print = current_time

    except KeyboardInterrupt:
        print("Exiting program...")

    finally:
        MODE_CHANGE_HOOK = None
        if loc is not None:
            try:
                loc.shutdown()
            except Exception as e:
                print(f"Location stop error: {e}")
        for cam in (front_cam, side_cam):
            if cam is not None:
                cam.close()
        if writer is not None:
            writer.close()
            print(f"Captures: {writer.saved} saved, {writer.dropped} dropped, {writer.bytes_written / 1e6:.1f} MB")
        if disp is not None:
            try:
                disp.close()
            except Exception as e:
                print(f"Display close error: {e}")
        if imu is not None:
            try:
                imu.close()
            except Exception as e:
                print(f"IMU close error: {e}")
        if sounds is not None:
            try:
                sounds.shutdown()
            except Exception as e:
                print(f"Sound stop error: {e}")
        pygame.joystick.quit()
        pygame.quit()
        saber.stop()
        saber.close()
        if sound_ctrl is not None:
            sound_ctrl.close()
        print("PS5 controller disconnected.")

if __name__ == "__main__":
    main()
