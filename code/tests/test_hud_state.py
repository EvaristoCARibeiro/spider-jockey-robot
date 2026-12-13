"""Tests for hud_state.  Run: python3 tests/test_hud_state.py  (pytest also works)"""
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import hud_state as H  # noqa: E402

BASE = {"mode": "AUTO", "mission": "TRAVEL", "lane_ok": True, "lane_lost_s": 0.0, "err_px": 0.0,
        "center_tol_px": 20, "loc_status": "OK", "loc_stale_s": 0.5, "fps_front": 30, "fps_side": 28}


def st(**kw):
    s = dict(BASE)
    s.update(kw)
    return s


def test_hearts_centered_and_off():
    assert H.build_hud_state(st(), 0)["hearts"] == 20
    assert H.build_hud_state(st(err_px=30), 0)["hearts"] == 10      # 30 / (3*20) -> half
    assert H.build_hud_state(st(err_px=-200), 0)["hearts"] == 0


def test_lane_lost_flashes_after_grace():
    h = H.build_hud_state(st(lane_ok=False, lane_lost_s=0.1, err_px=5), 0)
    assert h["hearts"] > 0 and not h["hearts_flash"]                  # within grace
    h = H.build_hud_state(st(lane_ok=False, lane_lost_s=0.5, err_px=None), 0)
    assert h["hearts"] == 0 and h["hearts_flash"]


def test_location_states():
    assert H.build_hud_state(st(loc_status="OK"), 0)["hunger"] == 20
    assert H.build_hud_state(st(loc_status="OFFLINE"), 0)["hunger"] == 0
    assert H.build_hud_state(st(loc_status="DISABLED"), 0)["hunger"] is None
    assert H.build_hud_state(st(loc_status="OFF"), 0)["hunger"] is None
    assert H.build_hud_state(st(loc_status="STALE", loc_age_s=0.5), 0)["hunger"] == 20
    assert H.build_hud_state(st(loc_status="STALE", loc_age_s=1.0), 0)["hunger"] == 10
    assert H.build_hud_state(st(loc_status="STALE", loc_age_s=2.0), 0)["hunger"] == 0


def test_mission_selection():
    sel = lambda **kw: H.build_hud_state(st(**kw), 0)["selected_slot"]  # noqa: E731
    assert sel() is None
    assert sel(mission="TURNING", exec_action="LEFT", sign_action="LEFT") == 0
    assert sel(mission="TURNING", exec_action="RIGHT") == 1
    assert sel(mission="CROSSING", exec_action="STRAIGHT") == 2
    assert sel(mission="STOPPED", sign_action="STOP") == 3
    assert sel(mission="BACKUP") == 3
    assert sel(mission="READING") == 4
    assert sel(realigning=True) == 5
    assert sel(mode="MANUAL", mission="TURNING", exec_action="LEFT") is None


def test_slots_active():
    h = H.build_hud_state(st(sign_action="RIGHT", rec_on=True, snap_lit=True, crossroad=True), 0)
    act = [s["active"] for s in h["slots"]]
    assert act == [False, True, False, False, False, True, True, True, True]


def test_titles():
    t = lambda **kw: H.build_hud_state(st(**kw), 0)["title"]  # noqa: E731
    assert t(mission="READING")["text"] == "READING SIGN..."
    assert t(keep_reading=True)["text"] == "READING (moving)"
    assert t(sign_action="RIGHT", sign_how="read")["color"] == (126, 200, 255)
    assert t(sign_action="STRAIGHT", sign_how="read")["text"] == "STRAIGHT"
    assert t(sign_action="STOP", sign_how="read")["color"] == (255, 60, 60)
    fb = t(sign_action="STRAIGHT", sign_how="not read")
    assert fb["text"] == "FALLBACK STRAIGHT" and fb["sub"] == "no sign read"
    assert t(sign_action="RIGHT", sign_how="road end")["text"] == "ROAD END RIGHT"
    assert t(mode="MANUAL", sign_action="RIGHT") is None
    assert t(mode="MANUAL", finished=True)["text"] == "FINISH!"
    assert t(mode="MANUAL", title_override={"text": "3", "color": (255, 255, 255), "sub": None})["text"] == "3"
    assert t(sign_action="RIGHT", sign_raw="raw RIGHT")["sub"] is None          # raw only in debug
    assert t(sign_action="RIGHT", sign_raw="raw RIGHT", debug=True)["sub"] == "raw RIGHT"


def test_debug_lines():
    short = H.build_hud_state(st(), 0)["debug_lines"]
    full = H.build_hud_state(st(debug=True, course_line="COURSE (0,0) N"), 0)["debug_lines"]
    assert len(short) == 3 and short[0]["text"] == "AUTO TRAVEL"
    lane = H.build_hud_state(st(run_mode="LANE_CENTERING"), 0)["debug_lines"]
    assert lane[0]["text"].startswith("LANE CENTERING")
    assert any("COURSE (0,0) N" in l["text"] for l in full)
    grey = H.build_hud_state(st(loc_status="STALE"), 0)["debug_lines"][1]
    assert grey["grey"]


def test_payload_picklable_and_small():
    h = H.build_hud_state(st(debug=True), 0)
    assert len(pickle.dumps(h)) < 4000


def test_xp_tracker():
    x = H.XpTracker()
    assert x.update(1, None) is None
    assert x.update(1, 40.0) == 0.0
    assert abs(x.update(1, 20.0) - 0.5) < 1e-9
    assert x.update(2, 30.0) == 0.0                     # new junction: new segment


def test_chat_watcher_events_and_fade():
    c = H.ChatLog()
    w = H.ChatWatcher(c)
    w.update(st(mode="MANUAL", snapshot_count=0), 0)
    w.update(st(mode="AUTO", snapshot_count=1, rec_on=True), 1)
    w.update(st(mode="AUTO", snapshot_count=1, rec_on=True, loc_status="OFFLINE",
                sign_action="RIGHT", sign_how="road end", junction_line="#1 RIGHT"), 2)
    texts = [l["text"] for l in c.recent(2)]
    for want in ("Mode: AUTO", "Recording started", "Snapshot 1 saved", "Location OFFLINE",
                 "ROAD END: turning RIGHT", "junction #1 RIGHT"):
        assert any(want in l["text"] for l in c.lines), want
    assert len(texts) <= 5
    assert c.recent(100) == []                          # faded after 8 s


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)
