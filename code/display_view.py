"""
display_view.py

Display-only view transform: maps a full camera frame onto the screen. Nothing here touches the
frames perception uses: render() reads its input and returns a new image.

    view = ViewTransform(640, 480, 800, 480, "cover")      # crop to fill (front camera)
    screen = view.render(frame)                             # (480, 800, 3), frame unchanged
    sx, sy = view.src_to_dst(x, y)                          # draw overlays in screen space
    view.is_visible(x, y)                                   # inside the crop window?

cover: scale = max(dst/src); the crop window (dst/scale) is centred horizontally and placed
       vertically by anchor_y (0 = keep the top, 0.5 = centre, 1 = keep the bottom).
fit:   scale = min(dst/src); letterbox bars, nothing cropped.

Pure (numpy + cv2 only) so it is easy to test: tests/test_display_view.py
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

CROP_ANCHOR_Y = 0.5     # vertical crop bias for "cover" (0 top .. 1 bottom)


@dataclass(frozen=True)
class ViewTransform:
    src_w: int
    src_h: int
    dst_w: int
    dst_h: int
    mode: str = "cover"         # "cover" (crop to fill) or "fit" (letterbox)
    anchor_y: float = CROP_ANCHOR_Y
    # derived (filled in __post_init__)
    scale: float = field(init=False)
    crop_x0: float = field(init=False)
    crop_y0: float = field(init=False)
    crop_w: float = field(init=False)
    crop_h: float = field(init=False)
    off_x: float = field(init=False)
    off_y: float = field(init=False)

    def __post_init__(self):
        if self.mode not in ("cover", "fit"):
            raise ValueError(f"mode must be 'cover' or 'fit', got {self.mode!r}")
        sx, sy = self.dst_w / self.src_w, self.dst_h / self.src_h
        if self.mode == "cover":
            s = max(sx, sy)
            cw, ch = self.dst_w / s, self.dst_h / s
            x0 = (self.src_w - cw) / 2.0
            y0 = (self.src_h - ch) * min(1.0, max(0.0, self.anchor_y))
            ox = oy = 0.0
        else:
            s = min(sx, sy)
            cw, ch = float(self.src_w), float(self.src_h)
            x0 = y0 = 0.0
            ox, oy = (self.dst_w - self.src_w * s) / 2.0, (self.dst_h - self.src_h * s) / 2.0
        for k, v in (("scale", s), ("crop_x0", x0), ("crop_y0", y0), ("crop_w", cw), ("crop_h", ch),
                     ("off_x", ox), ("off_y", oy)):
            object.__setattr__(self, k, float(v))

    # --- coordinates ---
    def src_to_dst(self, x, y):
        return ((x - self.crop_x0) * self.scale + self.off_x, (y - self.crop_y0) * self.scale + self.off_y)

    def dst_to_src(self, x, y):
        return ((x - self.off_x) / self.scale + self.crop_x0, (y - self.off_y) / self.scale + self.crop_y0)

    def is_visible(self, x, y):
        return (self.crop_x0 <= x <= self.crop_x0 + self.crop_w and
                self.crop_y0 <= y <= self.crop_y0 + self.crop_h)

    # --- image ---
    def render(self, frame_bgr):
        """New (dst_h, dst_w, 3) image. Slices the crop window first, then resizes. Input unchanged."""
        out = np.zeros((self.dst_h, self.dst_w, 3), np.uint8)
        if frame_bgr is None:
            return out
        x0, y0 = int(round(self.crop_x0)), int(round(self.crop_y0))
        x1, y1 = int(round(self.crop_x0 + self.crop_w)), int(round(self.crop_y0 + self.crop_h))
        crop = frame_bgr[y0:y1, x0:x1]                   # a view: no copy, input untouched
        if self.mode == "cover":
            dw, dh, dx, dy = self.dst_w, self.dst_h, 0, 0
        else:
            dw = max(1, int(round(self.src_w * self.scale)))
            dh = max(1, int(round(self.src_h * self.scale)))
            dx, dy = int(round(self.off_x)), int(round(self.off_y))
        interp = cv2.INTER_AREA if self.scale < 1.0 else cv2.INTER_LINEAR
        out[dy:dy + dh, dx:dx + dw] = cv2.resize(crop, (dw, dh), interpolation=interp)
        return out


class ViewCache:
    """Keeps one ViewTransform per (source shape, mode); rebuilt only when either changes."""

    def __init__(self, dst_w, dst_h, mode="cover", anchor_y=CROP_ANCHOR_Y):
        self.dst_w, self.dst_h, self.mode, self.anchor_y = dst_w, dst_h, mode, anchor_y
        self._view = None

    def get(self, frame_or_shape):
        shape = frame_or_shape.shape if hasattr(frame_or_shape, "shape") else frame_or_shape
        h, w = int(shape[0]), int(shape[1])
        v = self._view
        if v is None or (v.src_w, v.src_h, v.mode) != (w, h, self.mode):
            v = self._view = ViewTransform(w, h, self.dst_w, self.dst_h, self.mode, self.anchor_y)
        return v
