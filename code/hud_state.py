"""
hud_state.py

Robot state -> HUD payload for the blocky screen. Pure: no pygame, no cameras, no robot imports,
so it can be tested with fake state (tests/test_hud_state.py).

    hud = build_hud_state(robot_state, now)        # small picklable dict, sent as SET_HUD
    chat = ChatLog(); watcher = ChatWatcher(chat)  # watcher.update(robot_state, now) pushes events
    xp = XpTracker(); frac = xp.update(junction_count, est_d)

robot_state keys (all optional; missing = unknown):
  mode            "AUTO" | "MANUAL" | "PRECISION"
  mission         TRAVEL | READING | BACKUP | STOPPED | TURNING | CROSSING
  realigning      bool
  sign_action     LEFT | RIGHT | STRAIGHT | STOP | None
  sign_how        "read" | "read early" | "read moving" | "read (streak)" | "not read" | "road end" | ""
  keep_reading    bool
  sign_raw        raw reader line ("raw X | state | box Npx (need 70)")
  exec_action     LEFT | RIGHT | STRAIGHT | None   (what the robot is executing now)
  paused_s        seconds left in a stop pause, or None
  speed_mode, drive_speed
  lane_ok         a lane line was fitted this frame
  lane_lost_s     seconds since the last fitted line
  err_px, turn    lane error / steering command
  center_tol_px   Center/Off-Center threshold
  loc_status      OK | STALE | STARTING | OFFLINE | OFF | DISABLED
  loc_age_s, loc_stale_s
  zone            CONTINUE_TRAVEL | READ_SIGN | STOP_POINT | None
  sign_cue, stop_cue, crossroad   bools from the location result
  junction        course junction count;  xp_frac  0..1 or None
  course_line     full COURSE line;  loc_line, corner_line  debug strings
  snap_lit        snapshot taken within the last 0.5 s;  snapshot_count
  rec_on          burst recording on
  fps_front, fps_side
  debug, view_mode ("cover" | "fit"), flash_until, chat (list from ChatLog.recent)
"""

from collections import deque

LANE_LOST_GRACE_S = 0.3      # no lane fit for longer than this -> 0 hearts, flashing
HEART_ERR_FACTOR = 3.0       # hearts reach 0 at this many times the Center threshold
HUNGER_STALE_FACTOR = 3.0    # hunger falls from 20 at the stale threshold to 0 at this many times it
SNAP_LIT_S = 0.5             # hotbar camera slot lit this long after a snapshot
CHAT_TTL_S = 8.0             # chat lines fade after this
CHAT_MAX = 4                 # lines shown

ORANGE = (255, 165, 40)      # RGB (pygame side)
TITLE_COLORS = {"LEFT": (126, 200, 255), "RIGHT": (126, 200, 255), "STRAIGHT": (80, 230, 80),
                "STOP": (255, 60, 60), "READING": (255, 235, 60)}
RUN_MODE_LABELS = {"LANE_CENTERING": "LANE CENTERING", "SIGN_READING": "SIGN READING", "FULL_COURSE": "FULL COURSE"}
SLOT_ICONS = ["arrow_left", "arrow_right", "arrow_up", "stop", "eye", "crossroad", "map_pin", "camera", "rec"]


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def hearts_for(state):
    """(hearts 0..20 or None to hide, flash)."""
    lost_s = state.get("lane_lost_s")
    if not state.get("lane_ok") and lost_s is not None and lost_s > LANE_LOST_GRACE_S:
        return 0, True
    err = state.get("err_px")
    if err is None:
        return (None, False) if lost_s is None else (0, True)
    err_max = HEART_ERR_FACTOR * float(state.get("center_tol_px") or 20)
    return int(round(20 * _clamp(1 - abs(err) / err_max, 0.0, 1.0))), False


def hunger_for(state):
    st = state.get("loc_status")
    if st in (None, "DISABLED", "OFF"):
        return None
    if st == "OFFLINE":
        return 0
    if st == "OK":
        return 20
    if st == "STARTING":
        return 10
    stale = float(state.get("loc_stale_s") or 0.5)
    age = float(state.get("loc_age_s") or stale)
    frac = 1 - (age - stale) / (stale * (HUNGER_STALE_FACTOR - 1))
    return int(round(20 * _clamp(frac, 0.0, 1.0)))


def slots_for(state):
    """9 slot dicts and the selected slot index (first matching rule) or None."""
    sign = state.get("sign_action")
    mission = state.get("mission")
    ex = state.get("exec_action")
    auto = state.get("mode") == "AUTO"
    reading = auto and (mission == "READING" or bool(state.get("keep_reading")))
    active = [
        sign == "LEFT",
        sign == "RIGHT",
        sign == "STRAIGHT",
        bool(state.get("stop_cue")) or sign == "STOP",
        bool(state.get("sign_cue")) or reading,
        bool(state.get("crossroad")),
        state.get("loc_status") == "OK",
        bool(state.get("snap_lit")),
        bool(state.get("rec_on")),
    ]
    selected = None
    if auto:
        rules = [
            (0, mission == "TURNING" and ex == "LEFT"),
            (1, mission == "TURNING" and ex == "RIGHT"),
            (2, mission == "CROSSING" or (ex == "STRAIGHT" and mission != "STOPPED")),
            (3, mission in ("STOPPED", "BACKUP") or bool(state.get("paused_s"))),
            (4, mission == "READING"),
            (5, bool(state.get("realigning"))),
        ]
        selected = next((i for i, on in rules if on), None)
    slots = [{"icon": SLOT_ICONS[i], "active": active[i], "blink": i == 8} for i in range(9)]
    return slots, selected


def title_for(state):
    """Centre banner (same cases as the old big banner) or None. AUTO only, except an explicit
    title_override (menu countdown, Sign Reading demo) and the FINISH banner."""
    if state.get("title_override"):
        return state["title_override"]
    if state.get("finished"):
        return {"text": "FINISH!", "color": (255, 215, 0), "sub": "course complete"}
    if state.get("mode") != "AUTO":
        return None
    if state.get("mission") == "FINISHING":
        return {"text": "FINISH LINE", "color": (255, 215, 0), "sub": "driving onto the mat"}
    debug = bool(state.get("debug"))
    raw = state.get("sign_raw") if debug else None
    sign, how = state.get("sign_action"), state.get("sign_how") or ""
    if state.get("mission") == "READING":
        return {"text": "READING SIGN...", "color": TITLE_COLORS["READING"], "sub": raw}
    if state.get("keep_reading") and sign is None:
        return {"text": "READING (moving)", "color": TITLE_COLORS["READING"], "sub": raw}
    if sign is None:
        return None
    if how == "not read":
        return {"text": f"FALLBACK {sign}", "color": ORANGE, "sub": "no sign read"}
    if how == "road end":
        return {"text": f"ROAD END {sign}", "color": ORANGE, "sub": None}
    return {"text": sign, "color": TITLE_COLORS.get(sign, (255, 255, 255)), "sub": raw}


def debug_lines_for(state):
    mode = state.get("mode") or "MANUAL"
    if mode == "AUTO":
        line1 = f"AUTO {state.get('mission') or 'TRAVEL'}{' REALIGN' if state.get('realigning') else ''}"
        if state.get("paused_s"):
            line1 += f"  PAUSED {state['paused_s']:.0f}s"
        elif state.get("speed_mode") == "SLOW":
            line1 += f"  SLOW {state.get('drive_speed')}"
    else:
        line1 = mode
    run = RUN_MODE_LABELS.get(state.get("run_mode"))
    if run:
        line1 = f"{run} | {line1}"
    zone = (state.get("zone") or "--").replace("_", " ")
    loc_ok = state.get("loc_status") == "OK"
    fps = f"FPS F{state.get('fps_front') or 0:.0f} S{state.get('fps_side') or 0:.0f}"
    lines = [{"text": line1, "grey": False},
             {"text": zone if loc_ok else f"{zone} (LOC {state.get('loc_status') or '--'})", "grey": not loc_ok},
             {"text": fps, "grey": False}]
    if state.get("debug"):
        err = state.get("err_px")
        lines += [
            {"text": f"SIGN {state.get('sign_action') or '--'} ({state.get('sign_how') or '-'})"
                     f" | {state.get('speed_mode') or '-'} {state.get('drive_speed') or ''}", "grey": False},
            {"text": f"err {'--' if err is None else f'{err:+.0f}'} px | turn {state.get('turn') or 0:+d}"
                     f" | snaps {state.get('snapshot_count') or 0}", "grey": False},
            {"text": state.get("loc_line") or "d~--", "grey": False},
            {"text": state.get("corner_line") or "corner d~--", "grey": False},
            {"text": state.get("course_line") or "COURSE --", "grey": False},
            {"text": f"view {state.get('view_mode') or 'cover'} (R1 / F4)", "grey": True},
        ]
    return lines


def build_hud_state(state, now):
    hearts, flash = hearts_for(state)
    slots, selected = slots_for(state)
    return {
        "mode": state.get("mode") or "MANUAL",
        "debug": bool(state.get("debug")),
        "debug_lines": debug_lines_for(state),
        "hearts": hearts,
        "hearts_flash": flash,
        "hunger": hunger_for(state),
        "xp_level": int(state.get("junction") or 0),
        "xp_frac": state.get("xp_frac"),
        "slots": slots,
        "selected_slot": selected,
        "rec_on": bool(state.get("rec_on")),
        "title": title_for(state),
        "chat": list(state.get("chat") or []),
        "flash_until": float(state.get("flash_until") or 0.0),
        "t": float(now),
    }


class XpTracker:
    """Progress to the next junction: 1 - d_now / d_at_segment_start (None without a distance)."""

    def __init__(self):
        self.junction, self.d0 = None, None

    def update(self, junction, est_d):
        if junction != self.junction:
            self.junction, self.d0 = junction, None
        if est_d is None or est_d <= 0:
            return None if self.d0 is None else 1.0 if est_d is not None else None
        if self.d0 is None or est_d > self.d0:
            self.d0 = est_d
        return _clamp(1 - est_d / self.d0, 0.0, 1.0)


class ChatLog:
    def __init__(self, maxlen=20):
        self.lines = deque(maxlen=maxlen)

    def push(self, text, now):
        self.lines.append({"text": str(text), "t": float(now)})

    def recent(self, now, ttl=CHAT_TTL_S, n=5):
        return [l for l in self.lines if now - l["t"] <= ttl][-n:]


class ChatWatcher:
    """Turns state changes into chat lines (one place, no hooks in the driving code)."""

    def __init__(self, chat):
        self.chat, self.prev = chat, {}

    def update(self, s, now):
        p, push = self.prev, (lambda t: self.chat.push(t, now))
        if p:
            if s.get("mode") != p.get("mode"):
                push(f"Mode: {s.get('mode')}")
            if s.get("finished") and not p.get("finished"):
                push("FINISH reached: course complete")
            if s.get("rec_on") != p.get("rec_on"):
                push("Recording started" if s.get("rec_on") else "Recording stopped")
            if (s.get("snapshot_count") or 0) > (p.get("snapshot_count") or 0):
                push(f"Snapshot {s.get('snapshot_count')} saved")
            lp, ls = p.get("loc_status"), s.get("loc_status")
            if ls == "OFFLINE" and lp != "OFFLINE":
                push("Location OFFLINE")
            elif lp == "OFFLINE" and ls not in (None, "OFFLINE"):
                push("Location back")
            if s.get("junction_line") and s.get("junction_line") != p.get("junction_line"):
                push(f"junction {s['junction_line']}")
            how, sign = s.get("sign_how"), s.get("sign_action")
            if sign and how in ("not read", "road end") and (how, sign) != (p.get("sign_how"), p.get("sign_action")):
                push(f"FALLBACK {sign}: no sign read" if how == "not read" else f"ROAD END: turning {sign}")
        self.prev = dict(s)
