"""
drive_config.py

Tunables for the drive trim (drive_trim.py), the AUTO pause-zone stop and the
slow mode through intersections (robot_controller_location.py), and drive_tests.py.
The normal AUTO speed stays AUTO_SPEED in robot_controller_location.py.
"""

# Speed-proportional trim: turn_out = turn + K_TRIM * speed (speed < 0 = forward).
# The robot curves LEFT going forward, so the fix is a right turn (+) at negative
# speed: expect K_TRIM < 0. Measure with drive_tests.py straight / ktrim.
K_TRIM = -0.07   # was -0.05 (robot pulled slightly left, 2026-12-12)

PAUSE_DURATION_S = 2.0      # AUTO stop in the pause zone
AUTO_SLOW_SPEED = -25       # AUTO speed through the intersection (lowest smooth speed from the sweep)
SLOW_BEFORE_PAUSE = False   # also slow in READ_SIGN once the crossroad row passes SLOW_ROW
SLOW_ROW = 400              # front crossroad row (raw), ~ d = 30
MIN_TURN_LIMIT = 8          # slow-mode PID/HOLD turn limits never go below this

TURN_MAX = 127              # Sabertooth mixed-mode turn range

# Judging stops (AUTO): a short stop at the start of each intersection zone so the
# professor can check the robot's position. Set JUDGE_PAUSE = False to turn them off.
JUDGE_PAUSE = True
JUDGE_PAUSE_S = 1.0
JUDGE_PAUSE_ZONES = ("READ_SIGN", "PAUSE_ZONE", "ENTERING_INTERSECTION", "TURN_ZONE", "EXITING_INTERSECTION")

# Slow-mode steering. Scaling the gains by the full speed ratio (0.5 at -25) left the
# turn commands too small to beat the robot's left pull, so:
SLOW_GAIN_MIN = 0.8         # slow-mode KP/KD/turn-limit multiplier = max(speed ratio, this)
SLOW_KI = 0.08              # integral gain in slow mode only (turn per px*s): removes a steady offset
SLOW_I_LIMIT = 75.0         # max |integral| (px*s) in slow mode -> at most SLOW_KI * this = 6 turn units
