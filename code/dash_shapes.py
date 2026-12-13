"""
dash_shapes.py

Shared yellow-dash shape classification, used by the lane detector
(dash_detector_filtered.py) and the location service (location_detect.py),
so both always agree on what is a crossroad dash.

    blobs = classify_contours(contours, y_offset=0)
    each blob: dict(kind="center"|"crossroad", area, cx, cy, w, h, long, short,
                    long_angle (deg of the long side from horizontal, 0..90), box)
Thresholds live in location_config.py.
"""

import cv2

import location_config as C


def shape(contour, y_offset=0):
    """Area, centroid and normalized minAreaRect of one contour."""
    area = cv2.contourArea(contour)
    m = cv2.moments(contour)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    else:
        (cx, cy), _, _ = cv2.minAreaRect(contour)
    (_, _), (w, h), ang = cv2.minAreaRect(contour)
    long_, short = max(w, h), max(1.0, min(w, h))
    # orientation of the long side, folded to 0 (horizontal) .. 90 (vertical)
    a = ang if w >= h else ang + 90.0
    a = abs(((a + 90.0) % 180.0) - 90.0)
    x, y, bw, bh = cv2.boundingRect(contour)
    return {"area": float(area), "cx": float(cx), "cy": float(cy + y_offset), "w": float(w), "h": float(h),
            "long": float(long_), "short": float(short), "long_angle": float(a),
            "box": (int(x), int(y + y_offset), int(bw), int(bh))}


def is_crossroad(s):
    """Long side >= CROSS_ASPECT_MIN x short, within CROSS_ANGLE_MAX of horizontal,
    and big enough to judge (tiny far blobs count as center)."""
    return (s["long"] >= C.CROSS_ASPECT_MIN * s["short"] and s["long_angle"] <= C.CROSS_ANGLE_MAX
            and s["long"] >= C.CROSS_MIN_LEN)


def classify_contours(contours, min_area, y_offset=0):
    """Shape + kind for every contour with area >= min_area."""
    out = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        s = shape(c, y_offset)
        s["kind"] = "crossroad" if is_crossroad(s) else "center"
        out.append(s)
    return out


def rescue_on_line(blobs, line, frame_h=480):
    """Re-label crossroad-shaped blobs as center when they sit on the center line
    x = m*y + b (always within CROSS_RESCUE_TIGHT_PX; within CROSS_RESCUE_PX when they look like a center-dash fragment: stubby
    (long/short <= CROSS_RESCUE_ASPECT_MAX, e.g. a dash cut by a tile seam) or cut by
    the bottom image edge). A real crossroad dash on the center line is longer and
    thinner, so it stays rejected. Returns the number rescued."""
    if line is None:
        return 0
    m, b = line
    n = 0
    for d in blobs:
        dist = abs(d["cx"] - (m * d["cy"] + b))
        if d["kind"] != "crossroad" or dist > C.CROSS_RESCUE_PX:
            continue
        x, y, w, h = d["box"]
        fragment = d["long"] <= C.CROSS_RESCUE_ASPECT_MAX * d["short"] or y + h >= frame_h - 2
        if dist <= C.CROSS_RESCUE_TIGHT_PX or fragment:
            d["kind"] = "center"
            n += 1
    return n
