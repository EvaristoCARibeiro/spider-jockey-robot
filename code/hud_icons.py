"""
hud_icons.py

Small pixel-art icons defined in code (original designs, no game assets). Each bitmap is a list of
equal-length strings; each character is a palette key ("." = transparent). make_icons() turns them
into pygame Surfaces once, scaled up with nearest-neighbour (pygame.transform.scale).

    icons = make_icons(scale=3)          # after pygame.init()
    screen.blit(icons["heart_full"], (x, y))
    dim = icons.dim("arrow_left")        # reduced-brightness copy for inactive hotbar slots
"""

PALETTE = {
    "K": (40, 20, 20),       # dark outline
    "R": (220, 30, 40),      # heart red
    "r": (255, 120, 120),    # heart highlight
    "B": (150, 90, 40),      # drumstick meat
    "b": (205, 135, 70),     # meat highlight
    "W": (245, 245, 245),    # white / bone
    "w": (190, 190, 190),    # light grey
    "G": (90, 90, 90),       # grey
    "D": (55, 55, 55),       # dark grey (empty fill)
    "Y": (250, 220, 60),     # yellow
    "C": (126, 200, 255),    # light blue (turn arrows)
    "g": (60, 210, 70),      # green (straight)
    "S": (210, 35, 35),      # stop red
    "P": (230, 60, 90),      # map pin
    "E": (30, 30, 30),       # eye pupil
}

BITMAPS = {
    "heart_full": [
        ".KK.KK.",
        "KrRKRRK",
        "KRRRRRK",
        ".KRRRK.",
        "..KRK..",
        "...K...",
    ],
    "heart_half": [
        ".KK.KK.",
        "KrRKDDK",
        "KRRRDDK",
        ".KRRDK.",
        "..KRK..",
        "...K...",
    ],
    "heart_empty": [
        ".KK.KK.",
        "KDDKDDK",
        "KDDDDDK",
        ".KDDDK.",
        "..KDK..",
        "...K...",
    ],
    "drum_full": [
        "...KKK.",
        "..KbBBK",
        ".KbBBBK",
        ".KBBBBK",
        "..KBBK.",
        ".WKKK..",
        "WW.....",
    ],
    "drum_half": [
        "...KKK.",
        "..KbBDK",
        ".KbBDDK",
        ".KBBDDK",
        "..KBDK.",
        ".WKKK..",
        "WW.....",
    ],
    "drum_empty": [
        "...KKK.",
        "..KDDDK",
        ".KDDDDK",
        ".KDDDDK",
        "..KDDK.",
        ".wKKK..",
        "ww.....",
    ],
    "arrow_left": [
        "...K.....",
        "..KCK....",
        ".KCCKKKKK",
        "KCCCCCCCK",
        ".KCCKKKKK",
        "..KCK....",
        "...K.....",
    ],
    "arrow_right": [
        ".....K...",
        "....KCK..",
        "KKKKKCCK.",
        "KCCCCCCCK",
        "KKKKKCCK.",
        "....KCK..",
        ".....K...",
    ],
    "arrow_up": [
        "...K...",
        "..KgK..",
        ".KgggK.",
        "KgggggK",
        "KKKgKKK",
        "..KgK..",
        "..KgK..",
        "..KgK..",
        "..KKK..",
    ],
    "stop": [
        "..KKKKK..",
        ".KSSSSSK.",
        "KSSSSSSSK",
        "KSWWWWWSK",
        "KSWWWWWSK",
        "KSSSSSSSK",
        "KSSSSSSSK",
        ".KSSSSSK.",
        "..KKKKK..",
    ],
    "eye": [
        "..KKKKK..",
        ".KWWWWWK.",
        "KWWKEKWWK",
        "KWWEEEWWK",
        "KWWKEKWWK",
        ".KWWWWWK.",
        "..KKKKK..",
    ],
    "crossroad": [
        "...KGK...",
        "...KYK...",
        "...KGK...",
        "KKKKGKKKK",
        "GYGGGGGYG",
        "KKKKGKKKK",
        "...KGK...",
        "...KYK...",
        "...KGK...",
    ],
    "map_pin": [
        "..KKK..",
        ".KPPPK.",
        "KPPWPPK",
        "KPWWWPK",
        "KPPWPPK",
        ".KPPPK.",
        "..KPK..",
        "..KPK..",
        "...K...",
    ],
    "camera": [
        "..KKK....",
        "KKwwwKKKK",
        "KwwKKKwwK",
        "KwKEEEKwK",
        "KwKEWEKwK",
        "KwKEEEKwK",
        "KwwKKKwwK",
        "KKKKKKKKK",
    ],
    "rec": [
        "..KKK..",
        ".KSSSK.",
        "KSSrSSK",
        "KSSSSSK",
        "KSSSSSK",
        ".KSSSK.",
        "..KKK..",
    ],
}


def validate():
    """Bitmaps are rectangular and use only palette keys (no pygame needed)."""
    for name, rows in BITMAPS.items():
        w = len(rows[0])
        assert all(len(r) == w for r in rows), f"{name}: ragged rows"
        assert len(rows) <= 9 and w <= 9, f"{name}: larger than 9x9"
        for r in rows:
            for ch in r:
                assert ch == "." or ch in PALETTE, f"{name}: unknown color {ch!r}"
    return True


class Icons(dict):
    """name -> Surface, plus dimmed copies for inactive hotbar slots."""

    def __init__(self, surfaces, dimmed):
        super().__init__(surfaces)
        self._dimmed = dimmed

    def dim(self, name):
        return self._dimmed[name]


def _surface(pygame, rows, scale, factor=1.0):
    h, w = len(rows), len(rows[0])
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch != ".":
                r, g, b = PALETTE[ch]
                s.set_at((x, y), (int(r * factor), int(g * factor), int(b * factor), 255))
    return pygame.transform.scale(s, (w * scale, h * scale))     # nearest-neighbour, never smooth


def make_icons(scale=3, dim_factor=0.35):
    import pygame
    validate()
    surfaces = {n: _surface(pygame, rows, scale) for n, rows in BITMAPS.items()}
    dimmed = {n: _surface(pygame, rows, scale, dim_factor) for n, rows in BITMAPS.items()}
    return Icons(surfaces, dimmed)


if __name__ == "__main__":
    print("bitmaps ok:", validate(), sorted(BITMAPS))
