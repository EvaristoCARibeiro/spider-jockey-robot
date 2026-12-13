"""
front_camera_fullfov.py

Opens the front CSI camera like dash_detector.open_csi_camera(), but in the
full-sensor 2304x1296 mode, so the 640x480 image covers the full sensor
height (the width is trimmed to 4:3). Used by robot_controller_dualcam_fullfov.py.
"""

import dash_detector

# Sensor mode for the front camera: (2304, 1296) reads the whole 4608x2592 sensor.
# Set to None to go back to the default mode (1536x864, central crop only).
FRONT_SENSOR_MODE = (2304, 1296)
FRONT_SENSOR_BIT_DEPTH = 10
FRONT_FRAME_DURATION_US = 33333   # 30 FPS


def open_csi_camera_fullfov():
    """Open and start the Pi ribbon-cable camera in FRONT_SENSOR_MODE at 30 FPS."""
    from picamera2 import Picamera2

    csi_num = None
    for idx, info in enumerate(Picamera2.global_camera_info()):
        text = " ".join(str(v).lower() for v in info.values())
        if "usb" not in text and "uvc" not in text:
            csi_num = idx
            break
    if csi_num is None:
        raise RuntimeError("No Raspberry Pi CSI camera found")

    camera = Picamera2(csi_num)
    try:
        options = {
            "main": {"size": (dash_detector.FRAME_W, dash_detector.FRAME_H), "format": "XRGB8888"},
            "controls": {"FrameDurationLimits": (FRONT_FRAME_DURATION_US, FRONT_FRAME_DURATION_US)},
        }
        if FRONT_SENSOR_MODE is not None:
            options["sensor"] = {"output_size": FRONT_SENSOR_MODE, "bit_depth": FRONT_SENSOR_BIT_DEPTH}
        camera.configure(camera.create_video_configuration(**options))
        camera.start()
        print_front_camera_info(camera)
    except BaseException:
        camera.close()
        raise
    return camera


def print_front_camera_info(camera):
    """Print the sensor mode in use, ScalerCrop from frame metadata and ScalerCropMaximum."""
    config = camera.camera_configuration()
    sensor_h = camera.camera_properties["PixelArraySize"][1]
    crop_max = camera.camera_properties.get("ScalerCropMaximum")
    meta = camera.capture_metadata()
    crop = meta.get("ScalerCrop")
    print(f"Front camera sensor mode: {config['sensor']}, raw {config['raw']['size']}")
    print(f"Front camera ScalerCropMaximum: {crop_max}")
    print(f"Front camera ScalerCrop: {crop}, FrameDuration {meta.get('FrameDuration')} us")
    if crop is not None:
        full = crop[3] == sensor_h
        print(f"Front camera crop height {crop[3]} of {sensor_h} sensor rows: "
              f"{'full sensor height' if full else 'NOT full sensor height'}")
