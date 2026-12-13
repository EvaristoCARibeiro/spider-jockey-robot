"""
menu_screen.py

Game-style title menu for the robot screen (800x480), drawn by the UI process (ui_hud.py).
Pure pygame drawing; everything expensive is rendered once and cached.

    view = MenuView(800, 480)
    view.draw(screen, menu, now)     # menu = {"index": 0, "items": [...], "footer_left": ..., "footer_right": ...}
    i = view.hit_test(pos)           # touched button index or None

No game assets: the title is the OFL pixel font (assets/fonts) styled in code; the background
is our own screenshot (assets/menu_background.png).
"""

import math
import os

import pygame

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_PATH = os.path.join(HERE, "assets", "fonts", "VT323-Regular.ttf")
BG_PATH = os.path.join(HERE, "assets", "menu_background.png")
# Drop-in files (used when present, else the built-in look): the logo image and the game font
LOGO_PATH = os.path.join(HERE, "assets", "minecraft_logo.png")
MC_FONT_PATH = os.path.join(HERE, "assets", "fonts", "Minecraft.ttf")
LOGO_W = 460

TITLE = "OPEN VISION ROBOT"
EDITION = "CSE40883 EDITION"
SPLASH = "Where there is not light, there can spider!"

PAN_PERIOD_S = 40.0
SPLASH_ANCHOR = (605, 138)     # tucked under the right end of the logo, like the game
SPLASH_MAX_W = 390
SPLASH_ANGLE = 20
SPLASH_STEPS = 16
SPLASH_PULSE_S = 0.5

BTN_W, BTN_H = 400, 40
BTN_YS = (230, 280, 330)     # row 0: one full-width button; rows 1-2: two half buttons each
BTN_GAP = 8

EXTRUDE, STONE_MID, STONE_FACE, STONE_TOP = (43, 43, 43), (138, 138, 138), (208, 208, 208), (237, 237, 237)
BTN_FILL, BTN_FILL_SEL = (111, 111, 111), (127, 134, 181)
BEVEL_LIGHT, BEVEL_DARK = (160, 160, 160), (58, 58, 58)
SHADOW = (63, 63, 63)


def _font(size):
    try:
        return pygame.font.Font(MC_FONT_PATH if os.path.exists(MC_FONT_PATH) else FONT_PATH, size)
    except Exception:
        return pygame.font.Font(None, size)


def _shadow_text(font, text, color, shadow=SHADOW, off=2):
    fg = font.render(text, False, color)
    sh = font.render(text, False, shadow)
    s = pygame.Surface((fg.get_width() + off, fg.get_height() + off), pygame.SRCALPHA)
    s.blit(sh, (off, off))
    s.blit(fg, (0, 0))
    return s


class MenuView:
    def __init__(self, W=800, H=480):
        self.W, self.H = W, H
        self.bg = self._load_background()
        self.title = self._render_title()
        self.edition = self._render_edition()
        self.splash = self._render_splash()
        self.font_btn = _font(22)
        self.font_foot = _font(16)
        self._labels = {}
        self._footer = {}
        x0, half = (W - BTN_W) // 2, (BTN_W - BTN_GAP) // 2
        self.rects = [pygame.Rect(x0, BTN_YS[0], BTN_W, BTN_H)]
        for y in BTN_YS[1:]:
            self.rects += [pygame.Rect(x0, y, half, BTN_H), pygame.Rect(x0 + half + BTN_GAP, y, half, BTN_H)]

    # --- one-time renders ---
    def _load_background(self):
        try:
            img = pygame.image.load(BG_PATH)
            w = int(round(img.get_width() * self.H / img.get_height()))
            img = pygame.transform.smoothscale(img.convert() if pygame.display.get_surface() else img, (w, self.H))
            dark = pygame.Surface(img.get_size(), pygame.SRCALPHA)
            dark.fill((0, 0, 0, 75))                      # ~70 % brightness: text stays readable
            img.blit(dark, (0, 0))
            return img
        except Exception as e:
            print(f"Menu: background {BG_PATH} not usable ({e}); using dark grey")
            return None

    def _render_title(self):
        if os.path.exists(LOGO_PATH):
            try:
                img = pygame.image.load(LOGO_PATH)
                h = int(round(img.get_height() * LOGO_W / img.get_width()))
                return pygame.transform.smoothscale(img.convert_alpha() if pygame.display.get_surface() else img, (LOGO_W, h))
            except Exception as e:
                print(f"Menu: logo {LOGO_PATH} not usable ({e}); using text title")
        size = 64
        font = _font(size)
        lines = [TITLE]
        if font.size(TITLE)[0] > self.W - 40:
            lines = ["OPEN VISION", "ROBOT"]
        parts = []
        for line in lines:
            face = font.render(line, False, STONE_FACE)
            w, h = face.get_size()
            s = pygame.Surface((w + 4, h + 4), pygame.SRCALPHA)
            s.blit(font.render(line, False, EXTRUDE), (4, 4))       # extrusion
            s.blit(font.render(line, False, STONE_MID), (2, 2))     # mid layer
            s.blit(face, (0, 0))                                    # face
            top = font.render(line, False, STONE_TOP)               # lighter top ~40 % of each glyph
            asc = font.get_ascent()
            clip_h = int(asc * 0.40) + (h - asc) // 2
            s.blit(top, (0, 0), pygame.Rect(0, 0, w, max(1, clip_h)))
            parts.append(s)
        W = max(p.get_width() for p in parts)
        H = sum(p.get_height() for p in parts) - 8 * (len(parts) - 1)
        out = pygame.Surface((W, H), pygame.SRCALPHA)
        y = 0
        for p in parts:
            out.blit(p, ((W - p.get_width()) // 2, y))
            y += p.get_height() - 8
        return out

    def _render_edition(self):
        """Like the game's 'JAVA EDITION': caps, letter-spaced, light face with a dark outline."""
        font = _font(22)
        glyphs = [font.render(ch, False, (232, 232, 232)) for ch in EDITION]
        outl = [font.render(ch, False, (40, 40, 40)) for ch in EDITION]
        sp = 2
        w = sum(g.get_width() + 1 for g in glyphs) + sp * (len(glyphs) - 1) + 6
        h = glyphs[0].get_height() + 4
        out = pygame.Surface((w, h), pygame.SRCALPHA)
        x = 2
        for g, o in zip(glyphs, outl):
            for dx in range(-2, 4):           # outline around a 2 px-thick (bold) face
                for dy in range(-2, 3):
                    out.blit(o, (x + dx, 2 + dy))
            out.blit(g, (x, 2))
            out.blit(g, (x + 1, 2))
            x += g.get_width() + sp + 1
        return out

    def _render_splash(self):
        size = 22
        while True:
            base = _shadow_text(_font(size), SPLASH, (255, 255, 0), (63, 63, 0))
            frames = []
            for k in range(SPLASH_STEPS):
                sc = 1.0 + 0.08 * k / (SPLASH_STEPS - 1)
                frames.append(pygame.transform.rotozoom(base, SPLASH_ANGLE, sc))
            big = frames[-1]
            fits = (SPLASH_ANCHOR[0] + big.get_width() // 2 <= self.W - 2 and big.get_width() <= SPLASH_MAX_W)
            if fits or size <= 12:
                return frames
            size -= 1                                               # too wide: smaller font

    # --- per-frame ---
    def _label(self, text, selected, max_w):
        key = (text, selected, max_w)
        s = self._labels.get(key)
        if s is None:
            size, font = 22, self.font_btn
            while font.size(text)[0] > max_w and size > 12:     # long labels in half buttons: shrink
                size -= 1
                font = _font(size)
            s = _shadow_text(font, text, (255, 255, 160) if selected else (255, 255, 255))
            self._labels[key] = s
        return s

    def _foot(self, text):
        s = self._footer.get(text)
        if s is None:
            s = _shadow_text(self.font_foot, text, (255, 255, 255), (20, 20, 20))
            self._footer[text] = s
        return s

    def hit_test(self, pos):
        for i, r in enumerate(self.rects):
            if r.collidepoint(pos):
                return i
        return None

    def draw(self, screen, menu, now):
        # background with a slow sine pan
        if self.bg is None:
            screen.fill((40, 40, 40))
        else:
            span = max(0, self.bg.get_width() - self.W)
            x = int(span * 0.5 * (1 - math.cos(2 * math.pi * now / PAN_PERIOD_S)))
            screen.blit(self.bg, (-x, 0))
        # title, edition, splash
        ty = 95 - self.title.get_height() // 2
        screen.blit(self.title, ((self.W - self.title.get_width()) // 2, ty))
        ey = ty + self.title.get_height() - self.edition.get_height() // 2 - 4   # overlaps the logo's base
        screen.blit(self.edition, ((self.W - self.edition.get_width()) // 2, ey))
        k = int(round(abs(math.sin(2 * math.pi * now / SPLASH_PULSE_S)) * (SPLASH_STEPS - 1)))
        sp = self.splash[k]
        screen.blit(sp, (SPLASH_ANCHOR[0] - sp.get_width() // 2, SPLASH_ANCHOR[1] - sp.get_height() // 2))
        # buttons
        items = menu.get("items") or []
        sel = menu.get("index", 0)
        for i, r in enumerate(self.rects[:len(items)]):
            on = i == sel
            pygame.draw.rect(screen, BTN_FILL_SEL if on else BTN_FILL, r)
            inner = r.inflate(-4, -4)
            for k2 in range(2):     # bevel: top/left light, bottom/right dark
                pygame.draw.line(screen, BEVEL_LIGHT, (inner.left + k2, inner.top + k2), (inner.right - 1 - k2, inner.top + k2))
                pygame.draw.line(screen, BEVEL_LIGHT, (inner.left + k2, inner.top + k2), (inner.left + k2, inner.bottom - 1 - k2))
                pygame.draw.line(screen, BEVEL_DARK, (inner.left + k2, inner.bottom - 1 - k2), (inner.right - 1 - k2, inner.bottom - 1 - k2))
                pygame.draw.line(screen, BEVEL_DARK, (inner.right - 1 - k2, inner.top + k2), (inner.right - 1 - k2, inner.bottom - 1 - k2))
            pygame.draw.rect(screen, (255, 255, 255) if on else (0, 0, 0), r, 2)
            lab = self._label(str(items[i]), on, r.width - 12)
            screen.blit(lab, (r.centerx - lab.get_width() // 2, r.centery - lab.get_height() // 2))
        # footer
        fl = self._foot(menu.get("footer_left") or "dev")
        screen.blit(fl, (6, self.H - 6 - fl.get_height()))
        self._draw_footer_right(screen)

    def _draw_footer_right(self, screen):
        """'(x) select  (o) back' with the button icons drawn in code (the font has no x/o glyphs)."""
        sel, back = self._foot("select"), self._foot("back")
        h = sel.get_height()
        y = self.H - 6 - h
        icon = 12
        x = self.W - 6 - back.get_width()
        screen.blit(back, (x, y))
        x -= icon + 5
        cy = y + h // 2
        pygame.draw.circle(screen, (20, 20, 20), (x + icon // 2 + 1, cy + 1), icon // 2, 2)
        pygame.draw.circle(screen, (255, 255, 255), (x + icon // 2, cy), icon // 2, 2)
        x -= 16 + sel.get_width()
        screen.blit(sel, (x, y))
        x -= icon + 5
        for col, o in (((20, 20, 20), 1), ((255, 255, 255), 0)):
            pygame.draw.line(screen, col, (x + o, cy - icon // 2 + o), (x + icon + o, cy + icon // 2 + o), 2)
            pygame.draw.line(screen, col, (x + o, cy + icon // 2 + o), (x + icon + o, cy - icon // 2 + o), 2)
