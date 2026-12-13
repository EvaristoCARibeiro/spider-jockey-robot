"""
Offline preview of the title menu (no robot, no cameras):

    SDL_VIDEODRIVER=dummy python3 tools/render_menu_preview.py [out_dir]

Writes menu_sel0.png, menu_sel1.png, menu_sel2.png and menu_no_background.png, and prints the
menu draw time (what the UI process spends per frame while the menu is open).
"""
import os
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pygame  # noqa: E402

import menu_screen  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hud_preview")
ITEMS = ["Full Course", "Manual", "Lane", "End", "Intersection"]


def main():
    os.makedirs(OUT, exist_ok=True)
    pygame.init()
    screen = pygame.display.set_mode((800, 480))
    t0 = time.perf_counter()
    view = menu_screen.MenuView(800, 480)
    print(f"menu assets prepared in {(time.perf_counter() - t0) * 1000:.0f} ms (once, at first open)")
    menu = {"items": ITEMS, "footer_left": "Robot v1.4 (preview)", "footer_right": "X select   O back"}
    times = []
    for i in range(3):
        menu["index"] = i
        for k in range(30):                      # several frames: pan + splash pulse
            t = time.perf_counter()
            view.draw(screen, menu, 3.0 + k / 30)
            times.append(time.perf_counter() - t)
        pygame.image.save(screen, os.path.join(OUT, f"menu_sel{i}.png"))
    # missing background
    real = menu_screen.BG_PATH
    menu_screen.BG_PATH = "/nonexistent/menu_background.png"
    view2 = menu_screen.MenuView(800, 480)
    menu_screen.BG_PATH = real
    menu["index"] = 0
    view2.draw(screen, menu, 1.0)
    pygame.image.save(screen, os.path.join(OUT, "menu_no_background.png"))
    print(f"touch hit test: {[view.hit_test(r.center) for r in view.rects]} (expect [0, 1, 2]),"
          f" outside -> {view.hit_test((10, 10))}")
    times.sort()
    print(f"wrote 4 PNGs to {os.path.abspath(OUT)} | menu draw median {times[len(times) // 2] * 1000:.1f} ms,"
          f" max {times[-1] * 1000:.1f} ms")
    pygame.quit()


if __name__ == "__main__":
    main()
