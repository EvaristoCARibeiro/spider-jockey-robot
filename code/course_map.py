"""
course_map.py

The course: a 3 x 3 grid of junctions (3 vertical roads x 3 horizontal roads). Junction (col, row):
col 0..2 left to right, row 0..2 bottom to top. The leftmost and rightmost vertical roads go one
mat further down: START below (0, 0), FINISH below (2, 0).

     (0,2)----(1,2)----(2,2)
       |        |        |
     (0,1)----(1,1)----(2,1)
       |        |        |
     (0,0)----(1,0)----(2,0)
       |                 |
     START             FINISH

CourseTracker follows the robot along the grid: one junction per stop point (in the direction it
is heading), heading updated after each action (from the IMU, rounded to N/E/S/W). It decides
the action at a junction from the sign, the legal exits and the road openings the cameras saw:

  * a sign that is legal here is always obeyed
  * a sign that is NOT legal here is replaced only when the cameras agree with the map
    (an opening is seen on the side of a map-legal turn) - a wrong map can't overrule a good sign
    unless reality backs it up
  * no sign (or replaced): the single option left after combining map and cameras; if more than
    one is left, no decision (the controller stops and hands over to MANUAL)

Pure logic, no hardware.  Self-test:  python3 course_map.py
"""

COLS, ROWS = 3, 3
START = (0, -1)                 # start road, below (0, 0)
FINISH = (2, -1)                # finish road, below (2, 0)
DIRS = ["N", "E", "S", "W"]     # clockwise: + 1 = turn right (IMU heading goes up clockwise)
VEC = {"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}
ACTION_TURN = {"STRAIGHT": 0, "STOP": 0, "RIGHT": 1, "LEFT": -1}


def on_grid(p):
    return 0 <= p[0] < COLS and 0 <= p[1] < ROWS


def exits(node):
    """Directions with a road out of a junction (START/FINISH roads included)."""
    out = []
    for d, (dx, dy) in VEC.items():
        q = (node[0] + dx, node[1] + dy)
        if on_grid(q) or q in (START, FINISH):
            out.append(d)
    return out


def turn_dir(heading, action):
    return DIRS[(DIRS.index(heading) + ACTION_TURN[action]) % 4]


def legal_actions(node, heading):
    """Actions (LEFT / RIGHT / STRAIGHT) that leave the junction on a road, never back."""
    ex = exits(node)
    return [a for a in ("LEFT", "RIGHT", "STRAIGHT") if turn_dir(heading, a) in ex]


def heading_from_imu(h, h_start, start_heading="N", imu_sign=+1):
    """Nearest of N/E/S/W from the IMU heading relative to the AUTO-start heading."""
    rel = ((imu_sign * (h - h_start) + 180) % 360) - 180
    return DIRS[(DIRS.index(start_heading) + int(round(rel / 90.0))) % 4]


class CourseTracker:
    def __init__(self, node=START, heading="N"):
        self.node, self.heading = node, heading
        self.count = 0                      # junctions handled
        self.lost = False                   # left the grid (map no longer trusted)

    def where(self):
        return "lost" if self.lost else f"{self.node} {self.heading}"

    def arrive(self):
        """Called at a stop point: move one junction ahead. Returns the junction (or None)."""
        if self.lost:
            return None
        dx, dy = VEC[self.heading]
        nxt = (self.node[0] + dx, self.node[1] + dy)
        if not on_grid(nxt):
            self.lost = True                # a stop point where the map has no junction
            return None
        self.node = nxt
        self.count += 1
        return nxt

    def decide(self, sign, open_left, open_right):
        """Return (action or None, reason). sign: LEFT/RIGHT/STRAIGHT/STOP or None (not read)."""
        if self.lost:
            return (sign, "map off") if sign else (None, "no sign, map off")
        legal = legal_actions(self.node, self.heading)
        if sign is not None and (sign if sign != "STOP" else "STRAIGHT") in legal:
            return sign, "sign"
        # cameras: a turn is only possible on a side where an opening was seen; STRAIGHT can't be
        # seen from the stop point, so it stays possible whenever the map allows it
        seen = {"LEFT": open_left, "RIGHT": open_right}
        options = [a for a in legal if a == "STRAIGHT" or seen[a]]
        cameras_agree = any(seen[a] for a in legal if a != "STRAIGHT")
        if sign is not None and not cameras_agree:
            return sign, f"sign (map says illegal here {legal}, cameras don't confirm the map)"
        if len(options) == 1:
            why = "replaces illegal " + sign if sign else "no sign"
            return options[0], f"only option ({why}; legal {legal}, open L={open_left} R={open_right})"
        why = f"illegal {sign}" if sign else "no sign"
        return None, f"{why}, options {options} (legal {legal}, open L={open_left} R={open_right})"

    def done(self, action, h=None, h_start=None, imu_sign=+1):
        """Called when the junction is finished: new heading (IMU when given, else by action)."""
        if self.lost:
            return
        if h is not None and h_start is not None:
            self.heading = heading_from_imu(h, h_start, "N", imu_sign)
        else:
            self.heading = turn_dir(self.heading, action)


if __name__ == "__main__":
    ok = True

    def check(name, got, want):
        global ok
        good = got == want
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {name}: {got}" + ("" if good else f"  (want {want})"))

    check("exits (0,0)", sorted(exits((0, 0))), ["E", "N", "S"])
    check("exits (1,1)", sorted(exits((1, 1))), ["E", "N", "S", "W"])
    check("exits (2,2)", sorted(exits((2, 2))), ["S", "W"])
    check("legal at (0,0) from start", legal_actions((0, 0), "N"), ["RIGHT", "STRAIGHT"])
    check("legal at (2,2) heading N", legal_actions((2, 2), "N"), ["LEFT"])
    check("legal at (2,0) heading E", legal_actions((2, 0), "E"), ["LEFT", "RIGHT"])
    check("imu heading", heading_from_imu(273 + 88, 273), "E")
    check("imu heading wrap", heading_from_imu(10 - 92, 10), "W")

    t = CourseTracker()
    check("arrive first", t.arrive(), (0, 0))
    check("legal sign obeyed", t.decide("RIGHT", False, True), ("RIGHT", "sign"))
    check("illegal LEFT, 2 options left -> none", t.decide("LEFT", False, True)[0], None)
    check("illegal LEFT, cameras disagree -> keep sign", t.decide("LEFT", True, False)[0], "LEFT")
    check("no sign, 2 options -> none", t.decide(None, False, True)[0], None)
    t.done("RIGHT")
    check("heading after right", t.heading, "E")
    t.arrive(); t.done("STRAIGHT"); t.arrive()          # (1,0) -> (2,0), heading E
    check("at (2,0)", t.node, (2, 0))
    check("no sign at (2,0), only left opening", t.decide(None, True, False)[0], "LEFT")
    t.done("LEFT")
    t.arrive(); t.arrive()                              # (2,1) -> (2,2) heading N
    check("L corner (2,2), no sign", t.decide(None, True, False), ("LEFT", "only option (no sign; legal ['LEFT'], open L=True R=False)"))
    check("L corner (2,2), STRAIGHT read", t.decide("STRAIGHT", True, False)[0], "LEFT")
    t.done("LEFT")
    t.arrive(); t.arrive()                              # (1,2) -> (0,2) heading W
    check("off grid next -> lost", (t.arrive(), t.lost), (None, True))
    check("lost: sign obeyed", t.decide("RIGHT", False, False), ("RIGHT", "map off"))
    raise SystemExit(0 if ok else 1)
