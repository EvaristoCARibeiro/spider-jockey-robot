##########################################################################
# Main Robot Controller for ND Robotics Course
# 5-8-2026
# Professor McLaughlin
##########################################################################
import math
import pygame
import time
import cv2
from sabertooth import Sabertooth
from ps5_controller import PS5_Controller
import dash_detector_roi_0 as dash_detector  # yellow search limited to a symmetric SEARCH_AREA
from display import RobotDisplay
from imu_controller import IMUDevice
from usb_sound_controller import USB_SoundController
from robot_sounds import RobotSoundManager
from dash_detector_roi_0 import LOOKAHEAD_Y

SHARE_BUTTON = 8   # PS5 Share button index
HOLD_TIME = 0.5    # seconds Share must be held to switch mode
TRIANGLE_BUTTON = 2 # PS5 Triangle button index: mute/unmute sounds
SOUND_MOVE_MIN = 19 # stick value (out of 127) that counts as moving for footsteps (0.15)
OPTIONS_BUTTON = 9 # PS5 Options ("Start") button index: hold in MANUAL <-> PRECISION
PRECISION_SPEED = 0.4   # PRECISION: fraction of forward/backward speed
PRECISION_TURN = 0.30   # PRECISION: fraction of turn
DPAD_SPEED = 60    # D-pad up/down drive speed (out of 127) in MANUAL
DPAD_TURN = 60     # D-pad left/right turn (out of 127) in MANUAL
DISPLAY_INTERVAL = 0.05 # seconds between camera frames (also the AUTO steering rate)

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

def pid_turn(error, integral, prev_error, dt, kp=None, kd=None):
    # error = line x at row 400 minus image center (px); + = line right -> turn right.
    # Returns (turn, new_integral). kp/kd override KP/KD (used for the post-realign boost).
    kp = KP if kp is None else kp
    kd = KD if kd is None else kd
    if dt > 0:
        integral = max(-I_LIMIT, min(I_LIMIT, integral + error * dt))
    derivative = (error - prev_error) / dt if (prev_error is not None and dt > 0) else 0.0
    turn = kp * error + KI * integral + kd * derivative
    turn = max(-TURN_LIMIT, min(TURN_LIMIT, turn))
    return int(round(turn)), integral

def set_mode(saber, ps5, new_mode, reason=""):
    # Stop the motors, announce the new mode and buzz the controller.
    saber.stop()
    print(f"MODE -> {new_mode}{f' ({reason})' if reason else ''}")
    ps5.rumble(0.6, 0.6, 300)
    return new_mode

def main():
    disp = None
    camera = None
    imu = None
    sound_ctrl = None
    sounds = None
    try:
        # Start the display first so its pygame UI process starts before the controller's
        disp = RobotDisplay(fullscreen=True, fps=30, size=(800, 480), bg_color=(0, 0, 0))
        disp.set_status("Mode: MANUAL", position="top", bg_color=(20, 20, 20), text_color=(255, 255, 255))
        last_status = "Mode: MANUAL"

        # Sounds (after the display, before the controller's pygame.init); robot runs without them
        try:
            sound_ctrl = USB_SoundController()
            sounds = RobotSoundManager(sound_ctrl)
        except Exception as e:
            print(f"Sounds not available: {e}")
            sounds = None

        # Front Pi camera (flex cable), not the USB webcam
        try:
            camera = dash_detector.open_csi_camera()
        except Exception as e:
            print(f"Camera not started: {e}")

        # IMU for kick recovery; without it AUTO is the plain camera PID
        try:
            imu = IMUDevice()
        except Exception as e:
            print(f"IMU not available (no kick recovery): {e}")

        # Initialize the PS5 Controller class
        ps5 = PS5_Controller()
        ps5.initialize_controller()

        # Initialize Sabertooth motor controller
        saber = Sabertooth()
        saber.set_ramping(8)  # Fast Ramping 1-10, Slow 11-20, Intermediate 21-80
        isMoving = False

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

            # Camera to screen with the yellow dash line and center guide (both modes); drive in AUTO
            if current_time - display_last_check_time >= DISPLAY_INTERVAL:
                display_last_check_time = current_time
                if camera is not None:
                    try:
                        frame = cv2.cvtColor(camera.capture_array(), cv2.COLOR_BGRA2BGR)
                        centers, line, offset_px, angle_deg = dash_detector.find_dash_line(frame)
                        frame = dash_detector.draw_dash_line(frame, centers, line, offset_px, angle_deg)
                        # Center guide: vertical line at image center, tick where the offset is measured
                        cx = dash_detector.CENTER_X
                        cv2.line(frame, (cx, 0), (cx, frame.shape[0]), (255, 255, 255), 1)
                        cv2.line(frame, (cx - 20, LOOKAHEAD_Y), (cx + 20, LOOKAHEAD_Y), (255, 255, 255), 2)
                        # Center / Off-Center label
                        centered = offset_px is not None and abs(offset_px) <= CENTER_TOL_PX
                        label, color = ("Center", (0, 255, 0)) if centered else ("Off-Center", (0, 0, 255))
                        cv2.putText(frame, label, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3, cv2.LINE_AA)
                        if mode == "AUTO":
                            now = time.time()
                            h = imu.heading() if imu is not None else None

                            confident = line_confident(centers, line)

                            # Good heading: newest confident-line heading at least GOOD_LAG old
                            # (the lag keeps the start of a kick out of it)
                            if h is not None and not realigning:
                                heading_hist = [p for p in heading_hist if now - p[0] <= HISTORY_TIME]
                                heading_hist.append((now, h, confident and abs(offset_px) <= GOOD_MAX_ERR_PX))
                                older = [hh for (t, hh, c) in heading_hist if c and now - t >= GOOD_LAG]
                                if older:
                                    good_heading = older[-1]

                            # Drift (fast kick or slow push): too far from the good heading -> realign
                            hold_err = wrap180(IMU_SIGN * (h - good_heading)) if (h is not None and good_heading is not None) else None
                            if not realigning and hold_err is not None and abs(hold_err) > DRIFT_DEG:
                                realigning = True
                                realign_start = now
                                turn = 0                    # ramp up from 0, no jerk
                                print(f"KICK: off by {hold_err:+.0f} deg, heading {h:.1f}, going back to {good_heading:.1f}")

                            if realigning:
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
                                turn, pid_integral = pid_turn(offset_px, pid_integral, pid_prev_error, dt,
                                                              KP_BOOST if boosting else None, KD_BOOST if boosting else None)
                                pid_prev_error = offset_px
                                pid_prev_time = now
                                saber.drive(AUTO_SPEED, turn)
                            elif now - line_last_seen <= LINE_LOST_TIME:
                                # No confident line (gap, glare, floor): don't chase it
                                if hold_err is not None:
                                    turn = int(round(max(-HOLD_TURN_MAX, min(HOLD_TURN_MAX, -K_HOLD * hold_err))))  # hold good heading
                                saber.drive(AUTO_SPEED, turn)  # without a good heading: keep the last turn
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
                                else:
                                    state = ("PID+BOOST" if now < boost_until else "PID") if confident else "HOLD"
                                    print(f"{state} | err {err_txt} px | dashes {len(centers)} | heading {h_txt} | good {g_txt} | turn {turn:+d}")
                        disp.set_frame(frame)
                    except Exception as e:
                        print(f"Display frame error: {e}")
                if mode == "AUTO":
                    err_txt = f"{offset_px:+.0f}" if offset_px is not None else "--"
                    status = f"Mode: AUTO{' REALIGN' if realigning else ''} | err {err_txt} px | turn {turn:+d}"
                else:
                    status = f"Mode: {mode}"
                if status != last_status:
                    disp.set_status(status, position="top", bg_color=(20, 20, 20), text_color=(255, 255, 255))
                    last_status = status

            # Reset PS5 request variables for next loop
            if ps5.control_request["reqMade"]:
                ps5.reset_controller_state()
                
            # Provide a brief sleep to allow worker threads to catch up to main loop
            time.sleep(.001)

    except KeyboardInterrupt:
        print("Exiting program...")

    finally:
        if camera is not None:
            try:
                camera.stop()
                camera.close()
            except Exception as e:
                print(f"Camera close error: {e}")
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
