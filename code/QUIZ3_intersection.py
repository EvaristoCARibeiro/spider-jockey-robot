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
import statistics
import sys
import pygame
import time
import cv2
from sabertooth import Sabertooth
from ps5_controller import PS5_Controller
import dash_detector_filtered as dash_detector  # SEARCH_AREA yellow search, crossroad dashes ignored (dash_shapes.py)
from display import RobotDisplay
from imu_controller import IMUDevice
from usb_sound_controller import USB_SoundController
from robot_sounds_narrator import NarratorSoundManager
from dash_detector_filtered import LOOKAHEAD_Y
import dual_camera
from front_camera_fullfov import open_csi_camera_fullfov
import location_config as LC
from location_detect import draw_annotations
from location_service import LocationClient
import drive_config as DC
from drive_trim import TrimmedDrive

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

def should_pause(result):
    # Pause rule for an intersection. Every intersection for now; later: only for a STOP sign.
    return True


def auto_speed_mode(result, status, paused_here):
    # "SLOW" through the intersection (or after pausing in the pause zone), else "NORMAL".
    # A stale/offline location result always gives NORMAL.
    if result is None or status != "OK":
        return "NORMAL"
    z = result.zone
    # slow from READ_SIGN (after its judging stop) all the way to CONTINUE_TRAVEL
    if z in ("READ_SIGN", "PAUSE_ZONE", "ENTERING_INTERSECTION", "TURN_ZONE", "EXITING_INTERSECTION"):
        return "SLOW"
    if (DC.SLOW_BEFORE_PAUSE and z == "READ_SIGN" and result.front.get("crossroad_row") is not None
            and result.front["crossroad_row"] >= DC.SLOW_ROW):
        return "SLOW"
    return "NORMAL"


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

LOC_CSV_COLUMNS = ["loc_zone", "loc_sign_read_ready", "loc_pause_point_ready", "loc_turn_point_ready",
                   "loc_sign_bbox", "loc_sign_h_px", "loc_front_cross_row", "loc_side_road_fraction",
                   "loc_side_near_x", "loc_side_far_x", "loc_side_line_x", "loc_est_d", "loc_est_d_source",
                   "loc_front_frame_id", "loc_age_ms", "loc_status",
                   "loc_corner_row", "loc_corner_d", "loc_zone_trigger", "loc_d_odo"]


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
        "loc_pause_point_ready": result.cues["pause_point_ready"],
        "loc_turn_point_ready": result.cues["turn_point_ready"],
        "loc_sign_bbox": "" if s is None else "%d %d %d %d" % tuple(s["bbox"]),
        "loc_sign_h_px": "" if s is None else f"{s['height_px']:.1f}",
        "loc_front_cross_row": f(result.front["crossroad_row"], "{:.1f}"),
        "loc_side_road_fraction": f(result.side["road_fraction"]),
        "loc_side_near_x": f(result.side["near_edge_x"]),
        "loc_side_far_x": f(result.side["far_edge_x"]),
        "loc_side_line_x": f(result.side["crossroad_line_x"]),
        "loc_est_d": f(result.est_d_in, "{:.1f}"),
        "loc_est_d_source": result.est_d_source or "",
        "loc_front_frame_id": result.front_frame_id,
        "loc_age_ms": f"{(now - result.front_ts) * 1000:.0f}",
        "loc_status": status,
        "loc_corner_row": f(result.corner.get("corner_row"), "{:.0f}"),
        "loc_corner_d": f(result.corner.get("corner_d_est"), "{:.1f}"),
        "loc_zone_trigger": result.zone_trigger,
        "loc_d_odo": f(result.odo.get("d_odo") if result.odo else None, "{:.1f}"),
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
    for key, label in (("sign_read_ready", "SIGN"), ("pause_point_ready", "PAUSE"), ("turn_point_ready", "TURN")):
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
        od = result.odo.get("d_odo") if result.odo else None
        _text(canvas, f"corner d~{'--' if cd is None else f'{cd:.1f}'} | odo d~{'--' if od is None else f'{od:.1f}'} | by: {result.zone_trigger}",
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
        disp = RobotDisplay(fullscreen=True, fps=30, size=(800, 480), bg_color=(0, 0, 0))
        disp.set_status("Mode: MANUAL", position="top", bg_color=(20, 20, 20), text_color=(255, 255, 255))
        last_status = "Mode: MANUAL"

        # Sounds (after the display, before the controller's pygame.init); robot runs without them
        try:
            sound_ctrl = USB_SoundController()
            sounds = NarratorSoundManager(sound_ctrl)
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
        paused_here = False     # paused at this intersection (cleared at CONTINUE_TRAVEL)
        pause_until = 0.0       # time.time() the AUTO pause ends; 0 = not paused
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
            nonlocal paused_here, pause_until, speed_mode, drive_speed, loc_stopped_sent
            loc_result = None
            loc_last_zone = "CONTINUE_TRAVEL"
            paused_here = False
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
        pid_integral = 0.0
        pid_prev_error = None
        heading_hist = []       # (time, heading, line confident) over the last HISTORY_TIME seconds
        good_heading = None     # heading to go back to after a kick
        realigning = False
        realign_start = 0.0
        realign_err = None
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

                # Hold Share for HOLD_TIME to switch mode (once per hold)
                if not ps5.joystick.get_button(SHARE_BUTTON):
                    hold_start = None
                    hold_used = False
                elif hold_start is None:
                    hold_start = current_time
                elif not hold_used and current_time - hold_start >= HOLD_TIME:
                    hold_used = True
                    isMoving = False
                    mode = set_mode(saber, ps5, "AUTO" if mode != "AUTO" else "MANUAL")
                    pause_until = 0.0             # leaving AUTO during a pause: MANUAL, stopped
                    line_last_seen = time.time()  # don't count AUTO start as line lost
                    turn = 0
                    pid_integral = 0.0      # fresh PID state each time AUTO starts
                    pid_prev_error = None
                    heading_hist = []       # fresh kick-recovery state each AUTO run
                    good_heading = None
                    boost_until = 0.0
                    realigning = False

                # Hold Options for HOLD_TIME: MANUAL <-> PRECISION (ignored in AUTO)
                if not ps5.joystick.get_button(OPTIONS_BUTTON):
                    opt_hold_start = None
                    opt_hold_used = False
                elif opt_hold_start is None:
                    opt_hold_start = current_time
                elif not opt_hold_used and current_time - opt_hold_start >= HOLD_TIME and mode != "AUTO":
                    opt_hold_used = True
                    isMoving = False
                    mode = set_mode(saber, ps5, "PRECISION" if mode == "MANUAL" else "MANUAL")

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
                if circle_down and not circle_was_down:
                    burst_on = not burst_on
                    next_burst_time = current_time
                    print(f"Burst recording {'ON' if burst_on else 'OFF'}")
                circle_was_down = circle_down

                # Cross press: reset the location service (all modes)
                cross_down = ps5.joystick.get_button(CROSS_BUTTON)
                if cross_down and not cross_was_down and loc is not None and loc_enabled:
                    loc.reset()
                    print("LOCATION reset requested")
                cross_was_down = cross_down

            # Example: Use Arrow Up as a function call trigger
            if ps5.control_request["reqArrowUp"]:
                print("This should call by function tied to Arrow Up")

            if mode in ("MANUAL", "PRECISION"):
                # PRECISION = MANUAL at half forward speed and 35% turn
                speed_scale = PRECISION_SPEED if mode == "PRECISION" else 1.0
                turn_scale = PRECISION_TURN if mode == "PRECISION" else 1.0
                hat = ps5.joystick.get_hat(0)
                is_moving = (hat != (0, 0)
                             or abs(ps5.control_request["reqLeftJoyYValue"]) >= SOUND_MOVE_MIN
                             or abs(ps5.control_request["reqLeftJoyXValue"]) >= SOUND_MOVE_MIN)
                # Move the robot if left joystick is moved
                if ps5.control_request["reqLeftJoyMade"]:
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
                        centers, line, offset_px, angle_deg = dash_detector.find_dash_line(front_frame)
                        front_panel = dash_detector.draw_dash_line(front_frame, centers, line, offset_px, angle_deg)
                        # Center guide: vertical line at image center, tick where the offset is measured
                        cx = dash_detector.CENTER_X
                        cv2.line(front_panel, (cx, 0), (cx, front_panel.shape[0]), (255, 255, 255), 1)
                        cv2.line(front_panel, (cx - 20, LOOKAHEAD_Y), (cx + 20, LOOKAHEAD_Y), (255, 255, 255), 2)
                        # Center / Off-Center label
                        centered = offset_px is not None and abs(offset_px) <= CENTER_TOL_PX
                        label, color = ("Center", (0, 255, 0)) if centered else ("Off-Center", (0, 0, 255))
                        cv2.putText(front_panel, label, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3, cv2.LINE_AA)
                    else:
                        centers, line, offset_px, angle_deg = [], None, None, None
                        front_panel = None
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
                                    if text == "pause_zone_missed":
                                        print("PAUSE skipped: pause_zone_missed (continuing)")
                            if loc_result.event_log:
                                loc_last_seq = max(loc_last_seq, loc_result.event_log[-1][0])
                            if loc_result.zone != loc_last_zone:
                                d_txt = "--" if loc_result.est_d_in is None else f"{loc_result.est_d_in:.1f} ({loc_result.est_d_source})"
                                print(f"LOCATION zone {loc_last_zone} -> {loc_result.zone} | est_d {d_txt}")
                                loc_last_zone = loc_result.zone
                                # Judging stop: brief stop at the start of each intersection zone (AUTO only)
                                # (PAUSE_ZONE: the 2 s pause is the only stop there, no judging stop on top)
                                if (mode == "AUTO" and DC.JUDGE_PAUSE and loc_result.zone in DC.JUDGE_PAUSE_ZONES
                                        and not (loc_result.zone == "PAUSE_ZONE" and should_pause(loc_result))):
                                    pause_until = max(pause_until, time.time() + DC.JUDGE_PAUSE_S)
                                    print(f"JUDGE STOP {DC.JUDGE_PAUSE_S:.1f} s at {loc_result.zone} | est_d {d_txt}")
                                if sounds is not None:
                                    try:
                                        sounds.announce(loc_result.zone)
                                    except Exception as e:
                                        print(f"Sound error: {e}")
                    now_mono = time.monotonic()
                    loc_status = location_status(loc, loc_result, now_mono, loc_enabled) if use_location else "OFF"
                    if loc_status != loc_last_status:
                        print(f"LOCATION status {loc_status}")
                        loc_last_status = loc_status
                    # Intersection bookkeeping: the pause flag clears once back to CONTINUE_TRAVEL
                    if loc_status == "OK" and loc_result.zone == "CONTINUE_TRAVEL" and paused_here:
                        paused_here = False
                        print("PAUSE flag cleared (CONTINUE_TRAVEL)")
                    speed_mode = auto_speed_mode(loc_result, loc_status, paused_here)
                    slow = speed_mode == "SLOW"
                    ratio = max(DC.AUTO_SLOW_SPEED / AUTO_SPEED, DC.SLOW_GAIN_MIN) if slow else 1.0
                    if slow != was_slow:
                        pid_integral = 0.0          # fresh integral for each slow stretch
                        was_slow = slow
                    drive_speed = DC.AUTO_SLOW_SPEED if slow else AUTO_SPEED

                    if mode == "AUTO":
                        now = time.time()
                        h = imu.heading() if imu is not None else None

                        # Pause zone stop: once per intersection, only on a fresh result
                        if (not paused_here and loc_status == "OK"
                                and loc_result.cues.get("pause_point_ready") and should_pause(loc_result)):
                            pause_until = max(pause_until, now + DC.PAUSE_DURATION_S)   # covers the judging stop
                            paused_here = True
                            realigning = False
                            print(f"PAUSE {DC.PAUSE_DURATION_S:.1f} s at est_d {loc_result.est_d_in}")
                        if pause_until and now >= pause_until:
                            # Resume: slow mode, fresh line-lost timer, current heading as the good heading
                            pause_until = 0.0
                            line_last_seen = now
                            good_heading = h
                            heading_hist = []
                            pid_integral = 0.0
                            pid_prev_error = None
                            print(f"PAUSE done, resuming ({speed_mode} {drive_speed})")

                        confident = line_confident(centers, line)

                        paused = pause_until != 0.0
                        if loc is not None and paused != loc_stopped_sent:
                            loc.set_stopped(paused)
                            loc_stopped_sent = paused

                        # Good heading: newest confident-line heading at least GOOD_LAG old
                        # (the lag keeps the start of a kick out of it)
                        if h is not None and not realigning and not paused:
                            heading_hist = [p for p in heading_hist if now - p[0] <= HISTORY_TIME]
                            heading_hist.append((now, h, confident and abs(offset_px) <= GOOD_MAX_ERR_PX))
                            older = [hh for (t, hh, c) in heading_hist if c and now - t >= GOOD_LAG]
                            if older:
                                good_heading = older[-1]

                        # Drift (fast kick or slow push): too far from the good heading -> realign
                        hold_err = wrap180(IMU_SIGN * (h - good_heading)) if (h is not None and good_heading is not None) else None
                        if not paused and not realigning and hold_err is not None and abs(hold_err) > DRIFT_DEG:
                            realigning = True
                            realign_start = now
                            turn = 0                    # ramp up from 0, no jerk
                            print(f"KICK: off by {hold_err:+.0f} deg, heading {h:.1f}, going back to {good_heading:.1f}")

                        if paused:
                            # Stopped: no HOLD/REALIGN, no line-lost time; vision/location/narration keep running
                            saber.drive(0, 0)
                            turn = 0
                            line_last_seen = now
                        elif realigning:
                            realign_err = hold_err
                            if realign_err is None or now - realign_start > REALIGN_TIMEOUT:
                                realigning = False
                                mode = set_mode(saber, ps5, "MANUAL", "realign failed")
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
                                if abs(realign_err) > REALIGN_DONE_DEG:
                                    size = max(REALIGN_TURN_MIN, min(REALIGN_TURN_MAX, K_REALIGN * abs(realign_err)))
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
                        else:
                            mode = set_mode(saber, ps5, "MANUAL", "line lost")
                            isMoving = False
                        if mode == "AUTO" and (realigning or now - tuning_last_print >= 0.5):
                            tuning_last_print = now
                            err_txt = f"{offset_px:+.0f}" if offset_px is not None else "--"
                            h_txt = f"{h:.1f}" if h is not None else "--"
                            g_txt = f"{good_heading:.1f}" if good_heading is not None else "--"
                            if realigning:
                                print(f"REALIGN | heading {h_txt} -> {g_txt} | off {realign_err:+.1f} deg | dashes {len(centers)}{' OK' if confident else ''} | turn {turn:+d}")
                            elif paused:
                                print(f"PAUSED {pause_until - now:.1f} s | err {err_txt} px | dashes {len(centers)}")
                            else:
                                state = ("PID+BOOST" if now < boost_until else "PID") if confident else "HOLD"
                                print(f"{state} {speed_mode} {drive_speed} | err {err_txt} px | dashes {len(centers)} | heading {h_txt} | good {g_txt} | turn {turn:+d}")
                    side_frame, _ = side_cam.latest()
                    canvas = dual_camera.compose_panels(front_panel, side_frame)

                    if use_location:
                        if mode == "AUTO":
                            drive_txt = (f"PAUSED {max(0.0, pause_until - time.time()):.1f}s" if pause_until
                                         else f"{speed_mode} {drive_speed}")
                        else:
                            drive_txt = ""
                        draw_location(canvas, loc_result, loc_status, now_mono, drive_txt)

                    # Status: mode, per-camera FPS, snapshot count, REC
                    if mode == "AUTO":
                        err_txt = f"{offset_px:+.0f}" if offset_px is not None else "--"
                        drv = "PAUSED" if pause_until else f"{speed_mode} {drive_speed}"
                        mode_txt = f"Mode: AUTO{' REALIGN' if realigning else ''} {drv} | err {err_txt} px | turn {turn:+d}"
                    else:
                        mode_txt = f"Mode: {mode}"
                    status = (f"{'REC | ' if burst_on else ''}{mode_txt} | FPS F{front_cam.fps():.0f} S{side_cam.fps():.0f}"
                              f" | Snaps {snapshot_count}")

                    # Snapshot and burst captures
                    take_burst = burst_on and current_time >= next_burst_time
                    if snapshot_requested or take_burst:
                        images = {}
                        if front_frame is not None:
                            images["front_raw"] = front_frame
                        if side_frame is not None:
                            images["side_raw"] = side_frame
                        if snapshot_requested:
                            images["display"] = dual_camera.compose_screen(canvas, status)
                        heading = h if h is not None else (imu.heading() if imu is not None else None)
                        index = writer.submit(images, {
                            "mode": mode,
                            "imu_heading": "" if heading is None else f"{heading:.1f}",
                            "dash_count": len(centers),
                            "offset_px": "" if offset_px is None else f"{offset_px:.1f}",
                            "angle_deg": "" if angle_deg is None else f"{angle_deg:.1f}",
                            "confident": line_confident(centers, line),
                            **location_csv_fields(loc_result, loc_status, now_mono),
                        })
                        if snapshot_requested and index is not None:
                            snapshot_count += 1
                            flash_number = snapshot_count
                            flash_until = current_time + FLASH_TIME
                            ps5.rumble(0.4, 0.4, 150)
                        if take_burst:
                            next_burst_time = current_time + BURST_INTERVAL
                        snapshot_requested = False

                    if current_time < flash_until:
                        dual_camera.draw_snapshot_flash(canvas, flash_number)
                    disp.set_frame(canvas)
                    if status != last_status:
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
                      f" | location {'ON' if use_location else 'OFF'}{extra}")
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
