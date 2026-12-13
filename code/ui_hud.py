"""
ui_hud.py - UI renderer process (pygame) with the blocky game-style HUD.

Copy of ui.py (unchanged there) plus:
- SET_HUD command: {"type": "SET_HUD", "hud": {...}} from hud_state.build_hud_state (~12 Hz)
- draw_hud(): hearts, hunger, XP bar, hotbar, title, chat, debug text, snapshot flash
- input: F3 or a tap / long-press in the top-left 120x80 corner -> event "TOGGLE_DEBUG";
         F4 -> event "TOGGLE_VIEW" (cover <-> fit, the controller only honours it in debug mode)
Without SET_HUD it behaves exactly like ui.py (classic layout).

Original ui.py notes:

Simple renderer:
- Attaches to shared memory BGR canvas (display-sized, e.g. 800x480).
- Blits latest canvas when frame_counter changes.
- Draws overlays (status + buttons) on top.
- Emits button press events via event_queue (strings: handle).
- Handles only:
    - SET_OVERLAYS (layout/buttons/status/style update)
    - QUIT
"""

from __future__ import annotations

import queue
import signal
import time
from multiprocessing import shared_memory
from typing import Dict, Optional, Tuple

import os

import cv2
import numpy as np
import pygame

import hud_icons
import menu_screen

FONT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts", "VT323-Regular.ttf")
DEBUG_CORNER = (0, 0, 120, 80)          # tap / long-press here toggles debug
SHADOW = (63, 63, 63)                   # #3F3F3F
SLOT_FILL, SLOT_DARK, SLOT_LIGHT = (139, 139, 139), (55, 55, 55), (255, 255, 255)
TITLE_FADE_S = 1.5
CHAT_TTL_S, CHAT_FADE_S = 8.0, 1.5

RGB = Tuple[int, int, int]
Rect = Tuple[int, int, int, int]


def _truncate_with_ellipsis(font: pygame.font.Font, text: str, max_width_px: int) -> str:
    """Single-line truncation with '...' if needed."""
    if max_width_px <= 0:
        return ""
    s = str(text)
    w, _ = font.size(s)
    if w <= max_width_px:
        return s

    ell = "..."
    ell_w, _ = font.size(ell)
    if ell_w >= max_width_px:
        return ell

    lo, hi = 0, len(s)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = s[:mid] + ell
        cw, _ = font.size(cand)
        if cw <= max_width_px:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best if best else ell


def _bgr_canvas_to_surface(canvas_bgr: np.ndarray) -> pygame.Surface:
    """
    Convert (H,W,3) BGR uint8 to pygame Surface.
    Use a tightly packed RGB buffer to avoid surfarray stride/orientation issues.
    """
    rgb = np.ascontiguousarray(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB))
    return pygame.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB").copy()


def run_ui(
    shm_name: str,
    frame_counter,
    size: Tuple[int, int],
    fps: int,
    fullscreen: bool,
    cmd_queue,
    event_queue,
    initial_state: dict,
    canvas_lock,
) -> None:
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass

    W, H = int(size[0]), int(size[1])
    fps = int(fps) if int(fps) > 0 else 30

    shm = shared_memory.SharedMemory(name=shm_name, create=False)
    canvas = np.ndarray((H, W, 3), dtype=np.uint8, buffer=shm.buf)

    pygame.init()
    flags = pygame.FULLSCREEN if fullscreen else 0
    screen = pygame.display.set_mode((W, H), flags)
    pygame.display.set_caption("Robot Display")
    clock = pygame.time.Clock()

    # -------------------------
    # State (overlays/layout)
    # -------------------------
    layout = (initial_state or {}).get("layout", {}) or {}
    buttons = (initial_state or {}).get("buttons", []) or []
    status = (initial_state or {}).get("status", None)
    style = (initial_state or {}).get("style", {}) or {}

    button_font_size = int(style.get("button_font_size", 26))
    status_font_size = int(style.get("status_font_size", 24))
    pressed_highlight_ms = int(style.get("pressed_highlight_ms", 140))
    padding = int(style.get("padding", 10))

    button_font = pygame.font.Font(None, button_font_size)
    status_font = pygame.font.Font(None, status_font_size)

    hud: Optional[dict] = None
    hud_view = _HudView(W, H)
    ui_screen = "HUD"                   # "HUD" | "MENU" (SET_SCREEN)
    menu: dict = {}
    menu_view: Optional[menu_screen.MenuView] = None
    corner_down_t: Optional[float] = None

    status_rect: Optional[Rect] = layout.get("status_rect", None)
    button_rects: Dict[str, Rect] = layout.get("button_rects", {}) or {}

    # Pressed feedback
    pressed_handle: Optional[str] = None
    pressed_until: float = 0.0

    last_frame_id = -1
    base_surface: Optional[pygame.Surface] = None

    def update_overlays(payload: dict) -> None:
        nonlocal layout, buttons, status, style
        nonlocal button_font_size, status_font_size, pressed_highlight_ms, padding
        nonlocal button_font, status_font
        nonlocal status_rect, button_rects

        layout = payload.get("layout", layout) or {}
        buttons = payload.get("buttons", buttons) or []
        status = payload.get("status", status)
        style = payload.get("style", style) or style

        button_font_size = int(style.get("button_font_size", button_font_size))
        status_font_size = int(style.get("status_font_size", status_font_size))
        pressed_highlight_ms = int(style.get("pressed_highlight_ms", pressed_highlight_ms))
        padding = int(style.get("padding", padding))

        button_font = pygame.font.Font(None, button_font_size)
        status_font = pygame.font.Font(None, status_font_size)

        status_rect = layout.get("status_rect", None)
        button_rects = layout.get("button_rects", {}) or {}

    def handle_command(cmd: dict) -> bool:
        """Return True if should quit."""
        t = cmd.get("type")
        if t == "QUIT":
            return True
        if t == "SET_OVERLAYS":
            update_overlays(cmd)
        if t == "SET_HUD":
            nonlocal hud
            hud = cmd.get("hud")
        if t == "SET_SCREEN":
            nonlocal ui_screen, menu, menu_view
            ui_screen = cmd.get("screen", "HUD")
            menu = cmd.get("menu") or {}
            if ui_screen == "MENU" and menu_view is None:
                menu_view = menu_screen.MenuView(W, H)    # one-time asset pre-processing
        return False

    # -------------------------
    # Overlay drawing
    # -------------------------
    def draw_status_overlay() -> None:
        if not status_rect or not status:
            return
        x, y, w, h = map(int, status_rect)
        bg = tuple(status.get("bg_color", (0, 0, 0)))
        tc = tuple(status.get("text_color", (255, 255, 255)))
        text = str(status.get("text", ""))

        pygame.draw.rect(screen, bg, pygame.Rect(x, y, w, h), 0)

        max_text_w = max(0, w - 2 * padding)
        line = _truncate_with_ellipsis(status_font, text, max_text_w)
        surf = status_font.render(line, True, tc)

        tx = x + padding
        ty = y + (h - surf.get_height()) // 2
        screen.blit(surf, (tx, ty))

    def draw_buttons_overlay(now: float) -> None:
        nonlocal pressed_handle, pressed_until
        if not button_rects or not buttons:
            return

        spec_by_handle = {b["handle"]: b for b in buttons if "handle" in b}

        for handle, r in button_rects.items():
            b = spec_by_handle.get(handle)
            if not b:
                continue

            x, y, w, h = map(int, r)
            bg = tuple(b.get("bg_color", (40, 40, 40)))
            tc = tuple(b.get("text_color", (255, 255, 255)))
            label = str(b.get("text", handle))

            rect = pygame.Rect(x, y, w, h)

            pygame.draw.rect(screen, bg, rect, 0)
            pygame.draw.rect(screen, (0, 0, 0), rect, 2)

            label_s = _truncate_with_ellipsis(button_font, label, max(0, w - 2 * padding))
            surf = button_font.render(label_s, True, tc)
            tx = x + (w - surf.get_width()) // 2
            ty = y + (h - surf.get_height()) // 2
            screen.blit(surf, (tx, ty))

            if pressed_handle == handle and now < pressed_until:
                overlay = pygame.Surface((w, h), pygame.SRCALPHA)
                overlay.fill((255, 255, 255, 70))
                screen.blit(overlay, (x, y))
                pygame.draw.rect(screen, (255, 255, 255), rect, 3)

        if pressed_handle is not None and now >= pressed_until:
            pressed_handle = None

    def hit_test_button(pos: Tuple[int, int]) -> Optional[str]:
        px, py = pos
        for handle, r in button_rects.items():
            x, y, w, h = r
            if px >= x and px < x + w and py >= y and py < y + h:
                return handle
        return None

    try:
        while True:
            now = time.time()

            # -------------------------
            # Pygame window events
            # -------------------------
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    return
                if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                    return
                if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_F3, pygame.K_F4):
                    try:
                        event_queue.put_nowait("TOGGLE_DEBUG" if ev.key == pygame.K_F3 else "TOGGLE_VIEW")
                    except Exception:
                        pass
                if (ev.type == pygame.MOUSEBUTTONDOWN and ui_screen == "HUD" and _in_rect(ev.pos, DEBUG_CORNER)
                        and not hit_test_button(ev.pos)):
                    corner_down_t = now
                if ev.type == pygame.MOUSEBUTTONDOWN and ui_screen == "MENU" and menu_view is not None:
                    i = menu_view.hit_test(ev.pos)
                    if i is not None:
                        try:
                            event_queue.put_nowait(f"MENU_SELECT:{i}")
                        except Exception:
                            pass
                    continue                      # no HUD / button taps under the menu
                if ev.type == pygame.MOUSEBUTTONDOWN and hud is not None and hud_view.eye_slot_hit(ev.pos):
                    try:
                        event_queue.put_nowait("TOGGLE_AUTO")      # eye slot: MANUAL <-> AUTO
                    except Exception:
                        pass
                if ev.type == pygame.MOUSEBUTTONUP and corner_down_t is not None:
                    corner_down_t = None          # tap or long-press (>= 0.6 s) both toggle
                    try:
                        event_queue.put_nowait("TOGGLE_DEBUG")
                    except Exception:
                        pass
                if ev.type == pygame.MOUSEBUTTONDOWN:
                    handle = hit_test_button(ev.pos)
                    if handle:
                        try:
                            event_queue.put_nowait(handle)
                        except Exception:
                            pass
                        pressed_handle = handle
                        pressed_until = now + (pressed_highlight_ms / 1000.0)

            # -------------------------
            # Drain commands
            # -------------------------
            should_quit = False
            while True:
                try:
                    cmd = cmd_queue.get_nowait()
                except queue.Empty:
                    break
                except Exception:
                    break
                if isinstance(cmd, dict) and handle_command(cmd):
                    should_quit = True
                    break
            if should_quit:
                return

            # -------------------------
            # Update base frame if changed
            # -------------------------
            if ui_screen == "MENU" and menu_view is not None:
                # title menu: no camera canvas, no HUD
                menu_view.draw(screen, menu, now)
                pygame.display.flip()
                clock.tick(fps)
                continue
            fid = frame_counter.value
            if fid != last_frame_id:
                last_frame_id = fid
                with canvas_lock:
                    base_bgr = canvas.copy()  # avoid tearing
                base_surface = _bgr_canvas_to_surface(base_bgr)

            # If we never received a frame yet, just clear to black
            if base_surface is None:
                screen.fill((0, 0, 0))
            else:
                screen.blit(base_surface, (0, 0))

            # -------------------------
            # Overlays
            # -------------------------
            if hud is not None:
                hud_view.draw(screen, hud, now)
            draw_status_overlay()
            draw_buttons_overlay(now)

            pygame.display.flip()
            clock.tick(fps)

    except KeyboardInterrupt:
        return
    finally:
        try:
            base_surface = None
            screen = None
            pygame.event.clear()
        except Exception:
            pass
        try:
            if pygame.display.get_init():
                pygame.display.quit()
        except Exception:
            pass
        try:
            pygame.font.quit()
        except Exception:
            pass
        try:
            pygame.quit()
        except Exception:
            pass
        try:
            shm.close()
        except Exception:
            pass
        time.sleep(0.05)


# ============================================================================
# HUD
# ============================================================================

def _in_rect(pos, r):
    x, y, w, h = r
    return x <= pos[0] < x + w and y <= pos[1] < y + h


class _HudView:
    """Draws the HUD payload. Fonts, icons and rendered text are cached."""

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.icons = hud_icons.make_icons(scale=3)
        self.small = hud_icons.make_icons(scale=2)
        self._fonts = {}
        self._text_cache = {}
        self.last_title, self.last_title_t = None, 0.0
        self.debug_bottom = 0                   # bottom of the debug text block (title goes below it)
        # layout (screen px)
        self.slot = 40
        self.bar_w = 9 * self.slot
        self.bar_x = (W - self.bar_w) // 2
        self.bar_y = H - 6 - self.slot
        self.xp_y = self.bar_y - 3 - 6
        self.row_y = self.xp_y - 3 - 14
        self.icon_step = 17

    def eye_slot_hit(self, pos):
        """Tap on hotbar slot 5 (eye), with a few px of slack for fingers."""
        x = self.bar_x + 4 * self.slot
        return x - 4 <= pos[0] < x + self.slot + 4 and self.bar_y - 6 <= pos[1] < self.H

    # --- text ---
    def font(self, size):
        f = self._fonts.get(size)
        if f is None:
            try:
                f = pygame.font.Font(FONT_PATH, size)
            except Exception:
                f = pygame.font.Font(None, size)
            self._fonts[size] = f
        return f

    def text(self, s, size, color):
        key = (s, size, color)
        surf = self._text_cache.get(key)
        if surf is None:
            if len(self._text_cache) > 400:
                self._text_cache.clear()
            f = self.font(size)
            fg = f.render(s, False, color)
            sh = f.render(s, False, SHADOW)
            surf = pygame.Surface((fg.get_width() + 2, fg.get_height() + 2), pygame.SRCALPHA)
            surf.blit(sh, (2, 2))
            surf.blit(fg, (0, 0))
            self._text_cache[key] = surf
        return surf

    def blit_alpha(self, screen, surf, pos, alpha):
        if alpha >= 255:
            screen.blit(surf, pos)
        elif alpha > 0:
            s = surf.copy()
            s.set_alpha(int(alpha))
            screen.blit(s, pos)

    def backing(self, screen, rect, alpha=90):
        x, y, w, h = rect
        if w <= 0 or h <= 0:
            return
        b = pygame.Surface((w, h), pygame.SRCALPHA)
        b.fill((0, 0, 0, alpha))
        screen.blit(b, (x, y))

    # --- elements ---
    def draw(self, screen, hud, now):
        self.draw_debug(screen, hud)
        self.draw_title(screen, hud, now)
        self.draw_chat(screen, hud, now)
        self.draw_stats(screen, hud, now)
        self.draw_hotbar(screen, hud, now)
        if now < float(hud.get("flash_until") or 0.0):
            pygame.draw.rect(screen, (255, 255, 255), pygame.Rect(0, 0, self.W, self.H), 10)

    def draw_debug(self, screen, hud):
        lines = hud.get("debug_lines") or []
        size = 18 if not hud.get("debug") else 17
        maxw = int(self.W * (0.70 if hud.get("debug") else 0.40))
        surfs = []
        for ln in lines:
            col = (150, 150, 150) if ln.get("grey") else (255, 255, 255)
            txt = _truncate_with_ellipsis(self.font(size), ln.get("text", ""), maxw)
            surfs.append(self.text(txt, size, col))
        if not surfs:
            self.debug_bottom = 0
            return
        w = max(s.get_width() for s in surfs) + 8
        h = sum(s.get_height() for s in surfs) + 4
        self.backing(screen, (8, 8, w, h))
        y = 10
        for s in surfs:
            screen.blit(s, (12, y))
            y += s.get_height()
        self.debug_bottom = 8 + h

    def draw_title(self, screen, hud, now):
        title = hud.get("title")
        if title:
            self.last_title, self.last_title_t = title, now
            alpha = 255
        elif self.last_title is not None and now - self.last_title_t < TITLE_FADE_S:
            title = self.last_title
            alpha = 255 * (1 - (now - self.last_title_t) / TITLE_FADE_S)
        else:
            return
        color = tuple(int(c) for c in title.get("color", (255, 255, 255)))
        main = self.text(str(title.get("text", "")), 48, color)
        y = max(int(self.H * 0.26), self.debug_bottom + 8)     # never under the debug text
        self.blit_alpha(screen, main, ((self.W - main.get_width()) // 2, y), alpha)
        sub = title.get("sub")
        if sub:
            s = self.text(_truncate_with_ellipsis(self.font(18), str(sub), self.W - 40), 18, (230, 230, 230))
            self.blit_alpha(screen, s, ((self.W - s.get_width()) // 2, y + main.get_height() + 2), alpha)

    def draw_chat(self, screen, hud, now):
        lines = [l for l in (hud.get("chat") or []) if now - float(l.get("t", 0)) <= CHAT_TTL_S][-4:]
        if not lines:
            return
        size, maxw = 20, int(self.W * 0.46)
        surfs = []
        for l in lines:
            age = now - float(l.get("t", 0))
            alpha = 255 if age < CHAT_TTL_S - CHAT_FADE_S else 255 * (CHAT_TTL_S - age) / CHAT_FADE_S
            txt = _truncate_with_ellipsis(self.font(size), str(l.get("text", "")), maxw - 8)
            surfs.append((self.text(txt, size, (255, 255, 255)), alpha))
        lh = surfs[0][0].get_height()
        bottom = self.row_y - 6
        y = bottom - lh * len(surfs)
        w = max(s.get_width() for s, _ in surfs) + 8
        self.backing(screen, (6, y - 2, min(w, maxw), lh * len(surfs) + 4))
        for s, a in surfs:
            self.blit_alpha(screen, s, (10, y), a)
            y += lh

    def draw_stats(self, screen, hud, now):
        # hearts (left, filling left -> right)
        hearts = hud.get("hearts")
        if hearts is not None:
            blink_off = hud.get("hearts_flash") and int(now * 8) % 2 == 1      # 4 Hz
            if not blink_off:
                for i in range(10):
                    v = hearts - 2 * i
                    name = "heart_full" if v >= 2 else "heart_half" if v == 1 else "heart_empty"
                    screen.blit(self.small[name], (self.bar_x + i * self.icon_step, self.row_y + 1))
        # hunger (right, filling right -> left)
        hunger = hud.get("hunger")
        if hunger is not None:
            right = self.bar_x + self.bar_w
            for i in range(10):
                v = hunger - 2 * i
                name = "drum_full" if v >= 2 else "drum_half" if v == 1 else "drum_empty"
                ic = self.small[name]
                screen.blit(ic, (right - (i + 1) * self.icon_step + (self.icon_step - ic.get_width()), self.row_y))
        # XP bar + level
        x, y, w = self.bar_x, self.xp_y, self.bar_w
        pygame.draw.rect(screen, (20, 20, 20), pygame.Rect(x, y, w, 6))
        frac = hud.get("xp_frac")
        if frac is not None:
            pygame.draw.rect(screen, (128, 255, 32), pygame.Rect(x + 1, y + 1, int((w - 2) * max(0.0, min(1.0, frac))), 4))
        lvl = self.text(str(int(hud.get("xp_level") or 0)), 20, (128, 255, 32))
        screen.blit(lvl, ((self.W - lvl.get_width()) // 2, y - lvl.get_height() + 2))

    def draw_hotbar(self, screen, hud, now):
        slots = hud.get("slots") or []
        sel = hud.get("selected_slot")
        S = self.slot
        for i in range(9):
            x, y = self.bar_x + i * S, self.bar_y
            r = pygame.Rect(x, y, S, S)
            pygame.draw.rect(screen, SLOT_FILL, r)
            for k in range(3):     # bevel: top/left dark, bottom/right light
                pygame.draw.line(screen, SLOT_DARK, (x + k, y + k), (x + S - 1 - k, y + k))
                pygame.draw.line(screen, SLOT_DARK, (x + k, y + k), (x + k, y + S - 1 - k))
                pygame.draw.line(screen, SLOT_LIGHT, (x + k, y + S - 1 - k), (x + S - 1 - k, y + S - 1 - k))
                pygame.draw.line(screen, SLOT_LIGHT, (x + S - 1 - k, y + k), (x + S - 1 - k, y + S - 1 - k))
            if i < len(slots):
                sl = slots[i]
                on = bool(sl.get("active"))
                if on and sl.get("blink") and int(now) % 2 == 1:
                    on = False                                                     # 1 Hz blink
                name = sl.get("icon")
                if name in self.icons:
                    ic = self.icons[name] if on else self.icons.dim(name)
                    screen.blit(ic, (x + (S - ic.get_width()) // 2, y + (S - ic.get_height()) // 2 - 1))
            n = self.text(str(i + 1), 14, (255, 255, 255))
            screen.blit(n, (x + S - n.get_width() - 3, y + S - n.get_height() - 1))
        if sel is not None and 0 <= sel < 9:
            x = self.bar_x + sel * S
            pygame.draw.rect(screen, (255, 255, 255), pygame.Rect(x - 3, self.bar_y - 3, S + 6, S + 6), 3)
