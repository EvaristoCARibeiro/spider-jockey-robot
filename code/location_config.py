"""
location_config.py

Every tunable value for the intersection location service
(location_detect.py, location_service.py, robot_controller_location.py,
robot_sounds_narrator.py, location_replay.py). Coordinates are in the raw
640x480 image of the named camera unless noted. Distances in inches.
"""

import dash_detector

FRAME_W = 640
FRAME_H = 480

# --- Color classes (HSV, OpenCV ranges: H 0-179, S/V 0-255) ---
YELLOW_LOW = dash_detector.YELLOW_LOW      # reuse the lane dash thresholds
YELLOW_HIGH = dash_detector.YELLOW_HIGH
GRASS_H_MIN = 28            # green hue
GRASS_H_MAX = 80
GRASS_S_MIN = 28            # moderate saturation (side camera grass is pale)
GRASS_V_MIN = 70
ROAD_V_MAX = 135            # road is dark (V ~60-110)...
ROAD_S_MAX = 140            # ...and not strongly colored
FLOOR_V_MIN = 150           # bright + low saturation = floor / white: never road
FLOOR_S_MAX = 30
SEAM_OPEN_PX = 9            # open kernel (half-res px, ~18 raw) wider than a tile seam
ROAD_CLOSE_PX = 5           # close kernel (half-res px) filling road speckle

# --- Front camera: dashes ---
FRONT_YELLOW_TOP = 150      # ignore yellow above this row (background)
FRONT_DASH_MIN_AREA = 25    # px (raw)
FRONT_DASH_ROAD_MIN = 0.5   # a dash must be surrounded mostly by road (rejects yellow clutter off the mat)
CENTER_MIN_SPAN_PX = 60    # center-line dashes must span this many rows...
CENTER_MAX_SLOPE = 1.2     # ...and be closer to vertical than this (dx/dy)
CENTER_FIT_PX = 12         # center dash within this of the fitted line = inlier
CENTER_MIN_DASHES = 3      # inliers needed for a center line
CENTER_MAX_DROPS = 5       # worst-point drops in the center-line fit
CENTER_MIN_INLIERS = 0.6   # inlier fraction needed
# Dash shapes (dash_shapes.py; shared by the lane detector and the location service)
CROSS_ASPECT_MIN = 1.6      # long/short side of minAreaRect for a crossroad dash
CROSS_ANGLE_MAX = 30        # deg of the long side from horizontal
CROSS_MIN_LEN = 14          # px: shorter blobs are too small to judge -> center
OUTLIER_PX = 12             # lane refit: drop the worst center dash farther than this
OUTLIER_MAX_DROPS = 2
OUTLIER_KEEP_MIN = 3
CROSS_RESCUE_TIGHT_PX = 6   # crossroad-shaped blob this close to the first center fit -> center
CROSS_RESCUE_PX = 12        # crossroad-shaped blob this close to the first center fit...
CROSS_RESCUE_ASPECT_MAX = 3.0   # ...and stubby (or cut by the bottom edge) -> center-dash fragment
CROSS_RIGHT_OF_CENTER = 30  # px right of the fitted center line
CROSS_ROW_TOL = 30          # px: dashes within this row spread form one crossroad
CROSS_MIN_DASHES = 2
FRONT_CROSSROAD_NEAR_ROW = 400   # last seen at/below this row then missing -> front_crossroad_lost
FRONT_CROSSROAD_LOST_FRAMES = 3

# --- Front camera: sign localization ---
SIGN_SEARCH = (0, 60, 320, 400)  # x0, y0, x1, y1 (raw)
SIGN_WHITE_V_MIN = 165
SIGN_WHITE_S_MAX = 70
SIGN_DARK_V_MAX = 110            # border and arrow
SIGN_MIN_AREA = 500              # px (raw) of the bright interior
SIGN_MAX_AREA = 40000
SIGN_MIN_ASPECT = 0.55           # w/h of the interior (perspective allowed)
SIGN_MAX_ASPECT = 1.8
SIGN_BORDER_DARK_MIN = 0.35      # fraction of the ring just outside the interior that is dark
SIGN_SIDE_DARK_MIN = 0.2         # each visible side's ring must be at least this dark
SIGN_BORDER_REL = 0.8            # ring pixel is 'dark' below this fraction of the board's white V
SIGN_INTERIOR_BRIGHT_MIN = 0.55  # interior mostly bright...
SIGN_INTERIOR_DARK_MIN = 0.04    # ...with some dark content (the arrow)
SIGN_INTERIOR_DARK_MAX = 0.45
SIGN_INTERIOR_DARK_MIN_CLIPPED = 0.02   # a clipped board shows less of the arrow
SIGN_RING_FRAC = 0.05            # border ring thickness as a fraction of the interior height
SIGN_BELOW_SUPPORT_MIN = 0.15    # fraction of grass/dark (stand) in the strip below the board
SIGN_CLIP_X = 2                  # box x <= this -> clipped_left
SIGN_CONFIRM_FRAMES = 3          # consecutive detections before reporting
SIGN_KEEP_FRAMES = 2             # missed frames tolerated
SIGN_SMOOTH = 0.5                # EMA weight of the newest box
SIGN_FOCAL_PX = 400.0            # est_distance_in = SIGN_FOCAL_PX * 6 / height_px (calibrated)
SIGN_BOARD_IN = 6.0

# --- Side camera ---
SIDE_BAND = (190, 480)           # mat band rows (raw)
SIDE_REF_ROWS = (330, 400)       # edge measurement row band (raw)
SIDE_COL_SMOOTH = 9              # columns (half-res) in the road-fraction smoothing
SIDE_EDGE_END_FRAC = 0.04        # width fraction at each side used to decide "touches the edge"
SIDE_EDGE_TOUCH_MIN = 0.6        # that strip must be this much road (or grass)
SIDE_EDGE_ROWS_MIN = 0.5         # fraction of reference rows that must agree
SIDE_YELLOW_TOP = 0              # yellow dashes may be above the band (mat continues up)
SIDE_DASH_MIN_AREA = 60          # px (raw)
SIDE_DASH_MAX_LEN = 140          # px: longer = tape measure etc.
SIDE_DASH_MAX_ASPECT = 6.0
SIDE_DASH_ROAD_MIN = 0.4         # road fraction around a dash (rejects things on grass/floor)
SIDE_LINE_REF_ROW = 120          # row where the crossroad line x is reported
SIDE_MIN_CLASSIFIED = 0.3        # band fraction that must be road+grass for side.valid

# --- Zone state machine ---
ZONE_CONFIRM_N = 3
SIDE_ROAD_MIN = 0.04             # PAUSE -> ENTERING
SIDE_ROAD_GONE = 0.03            # TURN -> EXITING (side road no longer seen)
ZONE_TIMEOUT_S = 15.0

# --- est_d calibration tables: (measurement, d) ascending by measurement ---
EST_D_FRONT_ROW = [(262, 50.0), (428, 30.0)]          # 20261111_214933 d=50, 30
EST_D_NEAR_X = [(0.08, 20.0), (0.61, 14.0)]            # 20261111_210408 #4, 214933 d=14
EST_D_FAR_X = [(0.22, 7.0), (0.3, 4.5), (0.71, 0.0)]    # 214933 d=7, 0; 4.5 from the task table
EST_D_LINE_X = [(0.07, 14.0), (0.56, 7.0), (0.83, 0.0)] # 214933 d=14, 7, 0
EST_D_SOURCES = ["corner", "front_row"]   # most reliable first (side-edge tables retired)

# --- Worker / controller ---
WORKER_IDLE_SLEEP = 0.003        # s between polls when no new frame
WORKER_MIN_PERIOD_S = 0.066      # worker runs at most ~15 Hz (spec: >= 10 Hz) to leave CPU for the main loop
STALE_AFTER_S = 0.3
PUBLISH_POLL_S = 0.004           # frame publisher thread poll

# --- Narration: zone -> clip in sounds/ (None = silent). Add a clip by naming it here. ---
ZONE_CLIPS = {
    "CONTINUE_TRAVEL": "continue_travel.wav",
    "READ_SIGN": "reading_sign.wav",
    "PAUSE_ZONE": "pause_zone.wav",
    "ENTERING_INTERSECTION": "entering_intersection.wav",
    "TURN_ZONE": "turn_zone.wav",
    "EXITING_INTERSECTION": "exiting_intersection.wav",
}
NARRATOR_REPEAT_S = 1.0

# --- When the service runs ---
ANNOUNCE_ON_AUTO_START = True    # play continue_travel.wav once when AUTO starts (detection is on)
LOCATION_IN_MANUAL = False       # DEBUG: also run in MANUAL/PRECISION (display + narration only,
                                 # pause/slow still AUTO only). Must be False for the exam.

# --- Front camera: corner opening detector (precise pause) ---
CORNER_SCAN_TOP = 250            # first scanned row (raw)
CORNER_ROW_STEP = 4              # scan every N rows
CORNER_GAP_PX = 10               # bridge non-road gaps up to this (raw px): dash halos, seams
CORNER_DEV_PX = 12               # edge outward of the straight-road model by more than this = opening
CORNER_MIN_RUN = 3               # consecutive opening rows needed
# Straight-road model: edge distance from the lane line (raw px) = a * row + b, per side.
CORNER_MODEL_LEFT = (0.6446, -68.8)    # 20261113_191008 #11 straight road
CORNER_MODEL_RIGHT = (0.6219, -62.3)   # 20261113_191008 #11 straight road

# --- Zone triggers (d = rear axle to the crossroad's yellow center line, inches) ---
# CONTINUE_TRAVEL -> READ_SIGN at d ~ 40 (calibrated: 20261113_191008 #1, d = 40)
READ_SIGN_START_SIGN_PX = 72     # stable, fully visible sign at least this tall (also sign_read_ready)
READ_SIGN_START_ROW = 320        # fallback: front crossroad row at/below this
# Corner row -> d (calibrated: 20261113_191008 #1-#10, d = 40 ... 20; ~9.9 px/in near d = 25.5)
CORNER_D_TABLE = [(266, 40.0), (334, 29.5), (346, 28.5), (354, 27.5), (362, 26.5), (378, 25.5),
                  (386, 24.5), (394, 23.5), (402, 22.5), (422, 20.0)]
CORNER_CONFIRM_N = 2             # corner-based transitions need this many results in a row
CORNER_NOISE_IN = 1.0            # corner_d may rise this much above its minimum and still count
PAUSE_TARGET_D = 25.5            # where the robot should stand still in the pause zone
PAUSE_LEAD_IN = 0.5              # slide after the stop is negligible; covers detection delay (pause at corner d <= 26.0)
PAUSE_BLOCK_ON_CROSS_DASHES = True   # no corner pause while crossroad (horizontal) dashes are still in the front image
ENTERING_D = 20.0                # PAUSE -> ENTERING (front bumper at the crossroad's edge)
EXIT_TO_CT_DELAY_S = 0.8         # EXITING -> CONTINUE_TRAVEL after this much driving time

# --- Side camera (classes separate from the front camera; washed-out colors) ---
SIDE_SMALL = (160, 120)          # side analysis resolution
SIDE_ROAD_H = (95, 140)          # road = blue-violet hue, not darkness
SIDE_ROAD_S_MIN = 35
SIDE_ROAD_V = (55, 160)
SIDE_ROAD_DARK_V_MAX = 110       # ...or dark and not very saturated (classroom lighting: grey road)
SIDE_ROAD_DARK_S_MAX = 90
SIDE_GREEN_H = (25, 55)          # shaded grass (green hue, some saturation) is never dark road
SIDE_GREEN_S_MIN = 35
SIDE_NEAR_TOP = 200              # near band: rows >= this (raw)
SIDE_OPEN_K = 9                  # elliptical open kernel at 160x120: removes seams and borders
SIDE_MIN_COMPONENT = 120         # px at 160x120; road components must also touch the band bottom
SIDE_MIN_THICKNESS_PX = 6        # component max distance-to-edge (160x120); thinner = seam/border/shadow
SIDE_LEFT_TOUCH_PX = 2           # ENTERING needs a kept component with x <= this (enters from the left)
PAUSE_MISSED_MAX_D = 24.0        # side camera may skip the pause only when the front says d <= this
SIDE_YELLOW_H = (22, 50)         # side dashes (display only)
SIDE_YELLOW_S_MIN = 25
SIDE_YELLOW_V_MIN = 165
SIDE_DASH_AREA = (4, 400)        # dash blob area at 160x120
SIDE_DASH_MIN_ASPECT = 1.3       # dashes are elongated
SIDE_DASH_INSIDE_MIN = 0.6       # fraction of the blob inside the (dilated) cleaned road
SIDE_DASH_ROAD_CLOSE = 25        # px at 160x120: close the road mask so dash holes count as inside
SIDE_DASH_FIT_PX = 8             # max distance of a dash from the fitted line (raw px)
SIDE_DASH_SPACING_RATIO = 2.5    # >= 3 dashes: largest gap / smallest gap at most this
SIDE_LINE_X_RANGE = (0.02, 0.98) # line x at the band's middle row must be inside this
SIDE_CONFIRM_N = 2               # side transitions need this many results in a row
SIDE_ENTER_FRAC = 0.08           # PAUSE -> ENTERING: side_road_clean at least this
TURN_MIN_PEAK = 0.25             # ENTERING -> TURN (side, secondary): after the peak reached this...
TURN_FALL_RATIO = 0.55           # ...and the fraction fell to this x peak
SIDE_GONE_FRAC = 0.02            # TURN -> EXITING: fraction at most this

# --- Odometry (primary TURN trigger): d_odo = anchor d - travel ---
# PLACEHOLDERS until calibrated (AUTO pause -> past the intersection, phone video + tape, 3 runs):
SLOW_SPEED_IN_S = 3.0            # in/s at AUTO_SLOW_SPEED while commanded to move
RESTART_LAG_S = 0.3              # s not counted after every stop (Sabertooth ramping)
SIDE_ENTER_D = 19.0              # d at the side-camera ENTERING (anchor when the pause was missed)
SIDE_PEAK_D = 7.5                # d at the side-road peak (re-anchor point)
TURN_START_D = 3.0               # ENTERING -> TURN when d_odo <= this
# Side crossroad dash line (third TURN trigger). PLACEHOLDERS until calibrated (push in MANUAL with
# LOCATION_IN_MANUAL, record line x at d = 8, 6, 4, 3, 2, 0; TURN_LINE_X = value at d = 3).
TURN_LINE_X = 0.65               # dash line x (0..1 at the band's middle row) at the turn point
DASHLINE_TURN_D = 3.0            # d where the dash line reaches TURN_LINE_X (re-anchor point)
DASHLINE_CONFIRM_N = 2
DASHLINE_MIN_TRAVEL_IN = 10.0    # dash-line TURN only after this much travel since the anchor
TURN_SIDE_MIN_TRAVEL_IN = 15.0   # side-camera TURN only after this much travel since the anchor
PEAK_CONFIRM_RATIO = 0.9         # the side peak is confirmed once the fraction falls below this x peak
REANCHOR_MAX_IN = 6.0            # re-anchor at the peak only if the correction is smaller than this
EXIT_FORCE_D = -8.0              # still in TURN at d_odo <= this -> EXITING
TRAVEL_DT_MAX_S = 0.5            # longest step counted (replay gaps / dropped frames)
ZONE_FORCE_MARGIN_IN = 6.0       # PAUSE -> ENTERING forced at d_odo <= ENTERING_D - this
