"""
turn_service.py  (DRAFT)

Turn service for LEFT / RIGHT at an intersection (RS Week 13 "service contract").
Design: IMU + camera assistance, constant-radius arc.
  - ROTATE: a heading reference sweeps from 0 to 90 deg at ARC_RATE_DPS; the turn command
    follows the gap between that reference and the IMU heading (never reverses).
  - FINISH: once the outgoing lane is visible near the target heading, a gentle heading
    hold around 90 deg, nudged by the lane offset, centers the robot for lane following.

Contract
  Receives : direction, activation (start) / cancel(), observations each update
             (heading + its time, lane offset/confidence), time, configured limits.
  Returns  : TurnOutput = motion recommendation (speed, turn) + status/phase/reason.
  Remembers: only the current turn. start() always resets everything.
The service NEVER touches the motors. The main controller decides whether to send
TurnOutput.speed/turn to saber.drive() (motor authority stays with the controller).

Conventions (from robot_controller_location.py)
  speed: -127..127, negative = forward.   turn: + = right.
  imu heading: degrees, clockwise -> heading goes up (IMU_SIGN = +1).

History / evidence
  captures/20261210_124638  manual RIGHT turn: new lane reappears ~74 deg, centered ~88-91 deg.
  captures/20261210_132014  fixed turn +9 at speed -50: only ~3.5 deg/s (small turns swallowed).
  captures/20261210_132502  yaw-RATE feedback: stick-slip lurches (~100 deg/s spikes), the rate
                            loop then commanded reverse turns -> bouncing, ended ~139 deg (49 over).
  => track HEADING (not differentiated rate), never reverse in ROTATE, slew-limit the turn.

Self-test (no hardware):  python3 turn_service.py
"""

import random
import time
from dataclasses import dataclass, field

# ---- Tunables -------------------------------------------------------------
TARGET_DEG        = 90.0   # heading change for a turn

# Arc. Arc radius = forward speed / rotation rate; with the speed fixed, ARC_RATE_DPS sets it:
#   robot lands PAST the outgoing lane (too wide)  -> raise ARC_RATE_DPS
#   robot cuts the inside corner (too tight)       -> lower ARC_RATE_DPS
ARC_SPEED         = -50    # forward speed for the bulk of the arc
ARC_SPEED_SLOW    = -40    # last SLOWDOWN_DEG of the arc (reference rate scales with speed)
SLOWDOWN_DEG      = 20
ARC_RATE_DPS      = 27.0   # reference sweep rate at ARC_SPEED. 18 ran wide (ended left of the
                           # lane, near the next intersection, 2026-12-10 photo); 24 still a bit
                           # wide in AUTO (run 20261210_141647, lane +180 px right) -> tighter
ROTATE_END_DEG    = 8      # stop the arc this far before TARGET_DEG (momentum carries the rest)

# Heading tracking in ROTATE: turn = TURN_FF + HEAD_KP * (reference - heading), clamped to
# [0, TURN_MAX] in the turn direction -> it can ease off but never turns the wrong way.
TURN_FF           = 25     # base |turn| while the reference is sweeping
HEAD_KP           = 2.0    # |turn| per degree the robot lags the reference
HEAD_KI           = 6.0    # |turn| per (degree * s) of lag: removes the steady lag that made the
                           # robot rotate slower than ARC_RATE_DPS (arc wider than intended)
HEAD_I_MAX        = 35     # cap on that catch-up term (|turn|)
LEAD_MAX_DEG      = 10     # reference never runs more than this ahead of the robot (no wind-up)
TURN_MAX          = 85     # max |turn| in ROTATE (still slew-limited)
TURN_SLEW         = 6      # max change of turn per update (all phases): no sudden kicks

# Heading hold (FINISH with a lane, HOLD without one): gentle, deadzone against chatter
HOLD_TOL_DEG      = 3      # |heading error| below this: no turn
HOLD_FF           = 20     # |turn| to start a correction (beats the deadband)
HOLD_KP           = 1.5    # |turn| per degree beyond HOLD_TOL_DEG
HOLD_TURN_MAX     = 35
HOLD_SPEED        = -20    # forward speed while holding / finishing (less run-out)

ACQUIRE_FROM_DEG  = 65     # start trusting lane observations after this much rotation
ACQUIRE_MAX_PX    = 250    # a lane this far off center is ignored. Was 120: a lane at +180 px after a
                           # slightly wide turn was ignored and the turn would have failed (no_lane)
FINISH_DEG_PER_PX = 0.05   # lane offset -> heading nudge (deg per px)
FINISH_CORR_MAX   = 8      # max heading nudge from the lane (deg)

DONE_HEAD_TOL     = 10     # |heading error| for completion
DONE_OFFSET_PX    = 250    # |lane offset| for completion: once the heading is right and the lane is
                           # confidently in view, lane following (built for centering) takes over
SETTLE_UPDATES    = 3      # consecutive good updates before DONE

NO_LANE_HOLD_S    = 1.5    # arc finished, no lane: hold heading and creep this long, then FAIL
OVERSHOOT_MAX_DEG = 25     # beyond target by more than this -> FAIL
STALL_S           = 1.5    # ROTATE must progress STALL_MIN_DEG within this window
STALL_MIN_DEG     = 4
STALL_GRACE_S     = 1.0    # no stall check right after start
IMU_STALE_S       = 0.3    # heading older than this (or None) -> FAIL, never complete
TIMEOUT_S         = 10.0
IMU_SIGN          = +1


def wrap180(deg):
    return ((deg + 180) % 360) - 180


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


@dataclass
class TurnOutput:
    speed: int = 0
    turn: int = 0
    status: str = "IDLE"      # IDLE | RUNNING | DONE | FAILED
    phase: str = "IDLE"       # ROTATE | FINISH | HOLD | SETTLED | STOPPED
    reason: str = ""          # failure reason: imu_stale, no_lane, overshoot, stalled, timeout, cancelled
    rotated_deg: float = 0.0  # signed progress toward the target (+ = toward)
    ref_deg: float = 0.0      # ROTATE reference (for logging)

    @property
    def stop(self):
        return self.status in ("DONE", "FAILED", "IDLE")


@dataclass
class _State:
    direction: int = 0        # +1 right, -1 left
    start_heading: float = 0.0
    t_start: float = 0.0
    last_t: float = None
    ref: float = 0.0          # ROTATE heading reference (deg toward target)
    lag_i: float = 0.0        # ROTATE catch-up integral (turn units, >= 0)
    arc_done: bool = False    # ROTATE finished (reached TARGET - ROTATE_END_DEG)
    turn_cmd: int = 0
    settle: int = 0
    hold_since: float = None
    stall_ref: tuple = None   # (time, rotated) at the start of the stall window
    out: TurnOutput = field(default_factory=TurnOutput)


class TurnService:
    def __init__(self):
        self._s = None

    @property
    def active(self):
        return self._s is not None and self._s.out.status == "RUNNING"

    def start(self, direction, heading, now=None):
        """Activate a turn. direction 'LEFT'/'RIGHT'. heading = current IMU heading (must be valid)."""
        now = time.time() if now is None else now
        d = {"RIGHT": +1, "LEFT": -1}[direction.upper()]
        self._s = _State(direction=d, t_start=now, last_t=now)
        if heading is None:
            return self._fail("imu_stale")
        self._s.start_heading = heading
        self._s.stall_ref = (now, 0.0)
        self._s.out = TurnOutput(status="RUNNING", phase="ROTATE")
        return self._s.out

    def cancel(self):
        if self._s is not None and self._s.out.status == "RUNNING":
            return self._fail("cancelled")
        return TurnOutput()

    def update(self, heading, heading_time, offset_px, confident, now=None):
        """One control step. Returns TurnOutput (motion recommendation + status)."""
        s = self._s
        if s is None or s.out.status != "RUNNING":
            return s.out if s else TurnOutput()
        now = time.time() if now is None else now
        dt = max(0.0, now - s.last_t)
        s.last_t = now

        # --- faults that block completion ---
        if heading is None or heading_time is None or now - heading_time > IMU_STALE_S:
            return self._fail("imu_stale")
        if now - s.t_start > TIMEOUT_S:
            return self._fail("timeout")

        rotated = s.direction * IMU_SIGN * wrap180(heading - s.start_heading)
        err = TARGET_DEG - rotated                     # + = still to go
        s.out.rotated_deg = rotated
        if -err > OVERSHOOT_MAX_DEG:
            return self._fail("overshoot")

        if not s.arc_done and rotated >= TARGET_DEG - ROTATE_END_DEG:
            s.arc_done = True                          # arc over: from here only gentle holding

        lane_ok = (confident and offset_px is not None and abs(offset_px) <= ACQUIRE_MAX_PX
                   and rotated >= ACQUIRE_FROM_DEG and abs(err) <= 20)

        if not s.arc_done:
            # ROTATE: follow a heading reference that sweeps toward the target
            t0, r0 = s.stall_ref
            if rotated - r0 >= STALL_MIN_DEG:
                s.stall_ref = (now, rotated)
            elif now - t0 > STALL_S and now - s.t_start > STALL_GRACE_S:
                return self._fail("stalled")
            speed = ARC_SPEED if err > SLOWDOWN_DEG else ARC_SPEED_SLOW
            sweep = ARC_RATE_DPS * abs(speed) / abs(ARC_SPEED)
            s.ref = min(TARGET_DEG, s.ref + sweep * dt, rotated + LEAD_MAX_DEG)
            lag = s.ref - rotated
            s.lag_i = clamp(s.lag_i + HEAD_KI * lag * dt, 0, HEAD_I_MAX)
            turn = s.direction * clamp(TURN_FF + HEAD_KP * lag + s.lag_i, 0, TURN_MAX)   # never reverses
            phase = "ROTATE"
            s.settle = 0
        elif lane_ok:
            # FINISH: hold ~90 deg, nudged toward the lane so lane following can take over
            s.hold_since = None
            corr = clamp(FINISH_DEG_PER_PX * offset_px * s.direction, -FINISH_CORR_MAX, FINISH_CORR_MAX)
            turn = s.direction * self._hold_turn(err + corr)
            speed, phase = HOLD_SPEED, "FINISH"
            good = abs(err) <= DONE_HEAD_TOL and abs(offset_px) <= DONE_OFFSET_PX
            s.settle = s.settle + 1 if good else 0
            if s.settle >= SETTLE_UPDATES:
                return self._finish()
        else:
            # HOLD: arc done, no usable lane yet -> hold the target heading and creep (bounded)
            s.settle = 0
            if s.hold_since is None:
                s.hold_since = now
            if now - s.hold_since > NO_LANE_HOLD_S:
                return self._fail("no_lane")
            turn = s.direction * self._hold_turn(err)
            speed, phase = HOLD_SPEED, "HOLD"

        # slew-limit the turn command (no sudden kicks in any phase)
        turn = int(round(turn))
        s.turn_cmd += int(clamp(turn - s.turn_cmd, -TURN_SLEW, TURN_SLEW))
        if phase == "ROTATE" and s.turn_cmd * s.direction < 0:
            s.turn_cmd = 0                             # ROTATE never turns the wrong way
        s.out = TurnOutput(speed=speed, turn=s.turn_cmd, status="RUNNING", phase=phase,
                           rotated_deg=rotated, ref_deg=s.ref)
        return s.out

    @staticmethod
    def _hold_turn(err):
        """Gentle heading hold: |turn| toward closing err (+ = rotate further toward the target)."""
        if abs(err) < HOLD_TOL_DEG:
            return 0.0
        mag = min(HOLD_TURN_MAX, HOLD_FF + HOLD_KP * (abs(err) - HOLD_TOL_DEG))
        return mag if err > 0 else -mag

    def _finish(self):
        self._s.out = TurnOutput(status="DONE", phase="SETTLED", rotated_deg=self._s.out.rotated_deg)
        return self._s.out

    def _fail(self, reason):
        self._s.out = TurnOutput(status="FAILED", phase="STOPPED", reason=reason,
                                 rotated_deg=self._s.out.rotated_deg)
        return self._s.out


# ---- Offline self-test: sim with stick-slip, lag and IMU noise, no hardware ----
class _Plant:
    """Rotation only. Stuck until |turn| > BREAKAWAY, then slides with a smaller deadband
    (stick-slip like captures/20261210_132502); rate follows the command with a lag."""
    BREAKAWAY, SLIDE_DB, GAIN, TAU = 30, 10, 0.45, 0.25

    def __init__(self, stuck=False):
        self.h, self.w, self.stuck = 0.0, 0.0, stuck

    def step(self, turn, speed, dt):
        moving = abs(self.w) > 2
        db = self.SLIDE_DB if moving else self.BREAKAWAY
        want = 0.0 if (self.stuck or speed == 0 or abs(turn) <= db) else \
            self.GAIN * (abs(turn) - self.SLIDE_DB) * (1 if turn > 0 else -1)
        self.w += (want - self.w) * min(1.0, dt / self.TAU)
        self.h = (self.h + IMU_SIGN * self.w * dt) % 360


def _simulate(direction, lane=True, imu_dies_at=None, stuck=False, dt=0.04, seed=1, trace=False):
    rnd = random.Random(seed)
    svc, p, t = TurnService(), _Plant(stuck), 0.0
    p.h = 10.0                                      # start heading 10 deg (LEFT exercises the wrap)
    out = svc.start(direction, p.h, now=t)
    sgn = 1 if direction == "RIGHT" else -1
    reversals, max_rot = 0, 0.0
    while out.status == "RUNNING" and t < 15:
        t += dt
        rot = sgn * IMU_SIGN * wrap180(p.h - 10.0)
        vis = lane and 70 <= rot <= 115
        offset = (90 - rot) * 8 * sgn + rnd.uniform(-5, 5) if vis else None
        heading_time = t if imu_dies_at is None or t < imu_dies_at else imu_dies_at
        out = svc.update((p.h + rnd.uniform(-1, 1)) % 360, heading_time, offset, vis, now=t)
        if out.phase == "ROTATE" and out.turn * sgn < 0:
            reversals += 1
        p.step(out.turn, out.speed, dt)
        max_rot = max(max_rot, sgn * IMU_SIGN * wrap180(p.h - 10.0))
        if trace and round(t / dt) % 10 == 0:
            print(f"  t {t:4.2f} {out.phase:6s} ref {out.ref_deg:5.1f} rot {out.rotated_deg:5.1f} "
                  f"cmd {out.speed:+d},{out.turn:+d}  rate {sgn * p.w:5.1f}")
    return out, t, reversals, max_rot


if __name__ == "__main__":
    import sys
    if "--trace" in sys.argv:
        _simulate("RIGHT", trace=True)
    cases = [
        ("RIGHT normal",       dict(direction="RIGHT"),                     "DONE"),
        ("LEFT normal (wrap)", dict(direction="LEFT"),                      "DONE"),
        ("RIGHT no lane",      dict(direction="RIGHT", lane=False),         "FAILED:no_lane"),
        ("RIGHT IMU dies",     dict(direction="RIGHT", imu_dies_at=1.0),    "FAILED:imu_stale"),
        ("RIGHT stuck wheels", dict(direction="RIGHT", stuck=True),         "FAILED:stalled"),
    ]
    ok = True
    for name, kw, expect in cases:
        out, t, rev, max_rot = _simulate(**kw)
        got = out.status + (":" + out.reason if out.reason else "")
        passed = got == expect and rev == 0 and max_rot <= TARGET_DEG + 10
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  {name:20s} -> {got:18s} final {out.rotated_deg:5.1f} "
              f"max {max_rot:5.1f} deg, {t:4.2f} s, reverse turns in ROTATE: {rev}")
    svc = TurnService(); svc.start("RIGHT", 0.0, now=0.0)
    c = svc.cancel(); passed = c.reason == "cancelled"; ok &= passed
    print(f"{'PASS' if passed else 'FAIL'}  cancel               -> {c.status}:{c.reason}")
    raise SystemExit(0 if ok else 1)
