"""Tests for display_view.ViewTransform.  Run: python3 tests/test_display_view.py  (pytest also works)"""
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from display_view import ViewCache, ViewTransform  # noqa: E402


def _close(a, b, tol=1e-6):
    return abs(a - b) <= tol


def test_cover_wide_source_crops_sides_only():
    v = ViewTransform(1280, 720, 800, 480, "cover")
    assert _close(v.scale, 2 / 3)                    # max(800/1280, 480/720) = 0.6667
    assert _close(v.crop_w, 1200) and _close(v.crop_h, 720)
    assert _close(v.crop_x0, 40) and _close(v.crop_y0, 0)


def test_cover_4x3_source_crops_top_bottom():
    v = ViewTransform(640, 480, 800, 480, "cover")   # the robot's cameras
    assert _close(v.scale, 1.25)
    assert _close(v.crop_w, 640) and _close(v.crop_h, 384)
    assert _close(v.crop_x0, 0) and _close(v.crop_y0, 48)
    v_bottom = ViewTransform(640, 480, 800, 480, "cover", anchor_y=1.0)
    assert _close(v_bottom.crop_y0, 96)


def test_round_trip_within_half_pixel():
    for mode in ("cover", "fit"):
        v = ViewTransform(1280, 720, 800, 480, mode)
        for x, y in [(0, 0), (40, 0), (640, 360), (1239.5, 719), (100.25, 33.75)]:
            dx, dy = v.src_to_dst(x, y)
            bx, by = v.dst_to_src(dx, dy)
            assert abs(bx - x) <= 0.5 and abs(by - y) <= 0.5, (mode, x, y, bx, by)


def test_fit_crops_nothing():
    v = ViewTransform(1280, 720, 800, 480, "fit")
    assert _close(v.crop_x0, 0) and _close(v.crop_y0, 0)
    assert _close(v.crop_w, 1280) and _close(v.crop_h, 720)
    for x, y in [(0, 0), (1279, 719), (0, 719), (1279, 0)]:
        assert v.is_visible(x, y)
        dx, dy = v.src_to_dst(x, y)
        assert 0 <= dx <= 800 and 0 <= dy <= 480


def test_render_shape_and_input_untouched():
    rng = np.random.default_rng(0)
    for shape in [(720, 1280, 3), (480, 640, 3)]:
        frame = rng.integers(0, 255, shape, dtype=np.uint8)
        h0 = hashlib.sha256(frame.tobytes()).hexdigest()
        for mode in ("cover", "fit"):
            out = ViewTransform(shape[1], shape[0], 800, 480, mode).render(frame)
            assert out.shape == (480, 800, 3) and out.dtype == np.uint8
            assert hashlib.sha256(frame.tobytes()).hexdigest() == h0
            assert out.base is not frame


def test_is_visible_false_in_cropped_strips():
    v = ViewTransform(1280, 720, 800, 480, "cover")
    assert not v.is_visible(10, 360) and not v.is_visible(1270, 360)
    assert v.is_visible(640, 360)
    v43 = ViewTransform(640, 480, 800, 480, "cover")
    assert not v43.is_visible(320, 10) and not v43.is_visible(320, 470)


def test_cache_rebuilds_only_on_change():
    c = ViewCache(800, 480, "cover")
    a = c.get((480, 640, 3))
    assert c.get((480, 640, 3)) is a
    assert c.get((720, 1280, 3)) is not a
    c.mode = "fit"
    assert c.get((720, 1280, 3)).mode == "fit"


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
