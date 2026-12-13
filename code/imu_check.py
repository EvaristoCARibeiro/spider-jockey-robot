"""
imu_check.py

Prints the IMU heading 5 times a second. Rotate the robot slowly CLOCKWISE
(to the right, seen from above) by hand and watch whether the heading goes
UP or DOWN. Ctrl+C to stop.

Run: ./python3/bin/python3 imu_check.py
"""

import time

from imu_controller import IMUDevice

imu = IMUDevice()
time.sleep(0.5)  # first reading after startup can be 0.0
start = imu.heading()
print(f"Start heading: {start}. Now rotate the robot slowly CLOCKWISE...")
try:
    while True:
        h = imu.heading()
        if h is not None and start is not None:
            change = ((h - start + 180) % 360) - 180
            print(f"heading {h:6.1f} deg   change from start {change:+6.1f} deg")
        else:
            print("heading: no reading")
        time.sleep(0.2)
except KeyboardInterrupt:
    pass
finally:
    imu.close()
