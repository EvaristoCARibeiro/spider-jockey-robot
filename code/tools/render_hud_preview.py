"""
Offline preview of the blocky screen: a saved front/side frame pair (real lane detection and
location overlays) + fake robot states -> PNGs of exactly what the display would show.

    SDL_VIDEODRIVER=dummy python3 tools/render_hud_preview.py [capture_dir] [frame_index] [out_dir]

Uses the real compose_blocky_canvas (main process) and ui_hud's HUD drawing (UI process).
"""
import glob
import os
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

import dash_detector_light as DD  # noqa: E402
import hud_canvas  # noqa: E402
import hud_state  # noqa: E402
import location_detect_stop as L  # noqa: E402
import ui_hud  # noqa: E402
from display_view import ViewCache  # noqa: E402

CAP = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("/home/ndrobotics/captures/2026*"))[-1]
IDX = int(sys.argv[2]) if len(sys.argv) > 2 else 20
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hud_preview")


def load(i):
    f = glob.glob(f"{CAP}/{i:04d}_*_front_raw.png")
    s = glob.glob(f"{CAP}/{i:04d}_*_side_raw.png")
    return (cv2.imread(f[0]) if f else None), (cv2.imread(s[0]) if s else None)


def main():
    os.makedirs(OUT, exist_ok=True)
    front, side = load(IDX)
    assert front is not None, f"no frame {IDX} in {CAP}"
    centers, line, off, ang = DD.find_dash_line(front)
    rej = DD.last_rejected()
    res = L.analyze_pair(front, side, L.SignTracker(), L.ZoneMachine(now=0), now=0.0)
    sr = res.side.get("side_road_clean")

    pygame.init()
    screen = pygame.display.set_mode((800, 480))
    view_hud = ui_hud._HudView(800, 480)
    fv = ViewCache(800, 480, "cover")
    sv = ViewCache(192, 144, "fit")
    now = time.time()
    chat = [{"text": "Mode: AUTO", "t": now - 6}, {"text": "junction #1 (0, 0) N: RIGHT | stop lost+odo d27.4", "t": now - 3},
            {"text": "Snapshot 12 saved", "t": now - 1}]
    base = {"mode": "AUTO", "mission": "TRAVEL", "lane_ok": line is not None, "lane_lost_s": 0.0, "err_px": off,
            "turn": 3, "center_tol_px": 20, "loc_status": "OK", "loc_stale_s": 0.5, "zone": res.zone,
            "fps_front": 20, "fps_side": 19, "junction": 2, "xp_frac": 0.62, "rec_on": True, "chat": chat,
            "crossroad": bool(res.front.get("crossroad_visible")),
            "course_line": "COURSE (1, 0) E | #2 (1, 0) E: STRAIGHT | stop lost+odo d27.4 rest -- | 4.1 s",
            "loc_line": f"d~{res.est_d_in}in  {res.processing_ms:.0f}ms  age 40ms",
            "corner_line": f"corner d~{res.corner.get('corner_d_est')} | by: {res.zone_trigger}",
            "sign_raw": "raw RIGHT | LOCKED | box 82px (need 70)", "snapshot_count": 12}
    cases = {
        "01_travel": {},
        "02_reading": {"mission": "READING", "sign_cue": True},
        "03_right_banner": {"sign_action": "RIGHT", "sign_how": "read"},
        "04_stop": {"sign_action": "STOP", "sign_how": "read", "mission": "STOPPED", "paused_s": 3.2, "stop_cue": True},
        "05_fallback": {"sign_action": "STRAIGHT", "sign_how": "not read", "mission": "CROSSING", "exec_action": "STRAIGHT"},
        "06_lane_lost": {"lane_ok": False, "lane_lost_s": 1.0, "err_px": None},
        "07_location_offline": {"loc_status": "OFFLINE", "zone": None},
        "08_debug_cover": {"debug": True, "mission": "READING", "sign_cue": True},
        "09_debug_fit": {"debug": True, "view_mode": "fit"},
        "10_turning_right": {"mission": "TURNING", "exec_action": "RIGHT", "sign_action": "RIGHT", "sign_how": "read"},
        "11_manual": {"mode": "MANUAL", "loc_status": "OFF"},
    }
    timings = []
    for name, kw in cases.items():
        st = dict(base, **kw)
        fv.mode = st.get("view_mode", "cover")
        reading = st["mission"] == "READING"
        ov = {"line": line, "centers": centers, "rejected": rej, "center_x": DD.CENTER_X, "lookahead_y": 400,
              "roi_top": int(DD.ROI_TOP * 480), "frame_h": 480,
              "search_area": [tuple(p) for p in np.asarray(DD.SEARCH_AREA).reshape(-1, 2)],
              "loc_annotations": res.annotations if st["loc_status"] == "OK" else None,
              "sign_box": (40, 120, 150, 210) if reading else None, "sign_label": "SIGN" if reading else None,
              "side_text": None if sr is None else f"side road {sr:.2f}"}
        t0 = time.perf_counter()
        canvas = hud_canvas.compose_blocky_canvas(front, side, ov, fv.get(front.shape), sv,
                                                  {"debug": st.get("debug"), "side_live": True})
        t1 = time.perf_counter()
        hud = hud_state.build_hud_state(st, now)
        view_hud.last_title = None              # each case on its own (no title fading in from the last)
        screen.blit(ui_hud._bgr_canvas_to_surface(canvas), (0, 0))
        view_hud.draw(screen, hud, now)
        t2 = time.perf_counter()
        timings.append((t1 - t0, t2 - t1))
        pygame.image.save(screen, os.path.join(OUT, f"{name}.png"))
    pygame.quit()
    c = sorted(t[0] for t in timings)
    u = sorted(t[1] for t in timings)
    print(f"wrote {len(cases)} PNGs to {os.path.abspath(OUT)}  (capture {os.path.basename(CAP)} frame {IDX})")
    print(f"compose_blocky_canvas median {c[len(c)//2]*1000:.1f} ms | HUD draw (incl. canvas->surface) median {u[len(u)//2]*1000:.1f} ms")


if __name__ == "__main__":
    main()
