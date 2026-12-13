"""
drive_tests.py

Standalone drive measurements with the same TrimmedDrive as the controller and
the IMU. The PS5 controller is ONLY an emergency stop: any button stops the
motors at once and ends the test. Speeds are magnitudes (forward unless --reverse).

  ./python3/bin/python3 drive_tests.py straight --speed 50 --seconds 4 [--reverse] [--k-trim -0.04]
  ./python3/bin/python3 drive_tests.py ktrim --speed 50 --seconds 4 --k-values 0,-0.02,-0.04
  ./python3/bin/python3 drive_tests.py sweep
  ./python3/bin/python3 drive_tests.py stopdist --speed 50 --seconds 3

straight : drive, stop; prints heading change (deg) and deg/s. Measure distance and sideways drift.
           With --k-trim, also prints how many turn units the trim adds (deadband check:
           try a K that adds only 1-3 units and see whether the drift changes).
ktrim    : one straight run per K (Enter between runs to re-position), then fits deg/s vs K
           and prints the K_TRIM that interpolates to zero drift.
sweep    : forward 2 s at 15, 20, 25, 30, 35, 40 with pauses; heading change per speed.
           Note which speeds move smoothly and which stall or jerk -> AUTO_SLOW_SPEED.
stopdist : drive, then stop; prints the exact time the stop was sent (and the IMU settle).

IMU heading sign (imu_check.py): clockwise -> heading goes up. A LEFT curve gives a negative change.
"""

import argparse
import datetime
import sys
import time

import pygame

import drive_config as DC
from drive_trim import TrimmedDrive
from imu_controller import IMUDevice
from ps5_controller import PS5_Controller
from sabertooth import Sabertooth

CMD_INTERVAL = 0.04         # s between drive commands (controller's motor interval)
SWEEP_SPEEDS = [15, 20, 25, 30, 35, 40]
SWEEP_SECONDS = 2.0
SWEEP_PAUSE = 2.0
SETTLE_S = 1.0              # s to keep reading the IMU after a stop


class EStop(Exception):
    pass


def wrap180(d):
    return ((d + 180) % 360) - 180


class Rig:
    def __init__(self, k_trim=None):
        self.imu = IMUDevice()
        self.ps5 = PS5_Controller()
        self.ps5.initialize_controller()
        self.saber = TrimmedDrive(Sabertooth(), k_trim)
        self.saber.set_ramping(8)          # same as the controller
        self.n_buttons = self.ps5.joystick.get_numbuttons()
        print(f"K_TRIM = {self.saber.k_trim:+.4f}  (any PS5 button = emergency stop)")

    def check_estop(self):
        pygame.event.pump()
        if any(self.ps5.joystick.get_button(i) for i in range(self.n_buttons)):
            self.saber.stop()
            raise EStop()

    def heading(self):
        for _ in range(20):
            h = self.imu.heading()
            if h is not None:
                return h
            time.sleep(0.01)
        raise RuntimeError("IMU gives no heading")

    def wait(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check_estop()
            time.sleep(0.01)

    def run(self, speed, seconds, turn=0):
        """Drive (speed, turn) for seconds; returns (heading change deg, trim units sent, stop wall time)."""
        h0 = self.heading()
        units = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check_estop()
            self.saber.drive(speed, turn)
            units.append(self.saber.last[1] - turn)
            time.sleep(CMD_INTERVAL)
        self.saber.stop()
        stop_wall = datetime.datetime.now()
        stop_mono = time.monotonic()
        h_stop = self.heading()
        self.wait(SETTLE_S)
        h1 = self.heading()
        avg_units = sum(units) / len(units) if units else 0.0
        return wrap180(h_stop - h0), wrap180(h1 - h0), avg_units, stop_wall, stop_mono

    def close(self):
        try:
            self.saber.stop()
            self.saber.close()
        finally:
            self.imu.close()
            pygame.quit()


def signed(speed, reverse):
    return abs(speed) if reverse else -abs(speed)      # negative = forward on this robot


def do_straight(rig, a):
    sp = signed(a.speed, a.reverse)
    print(f"straight: speed {sp} ({'reverse' if a.reverse else 'forward'}) for {a.seconds:.1f} s")
    dh, dh_settled, units, _, _ = rig.run(sp, a.seconds)
    print(f"  heading change {dh:+.1f} deg ({dh / a.seconds:+.2f} deg/s), after settling {dh_settled:+.1f} deg")
    print(f"  trim added {units:+.2f} turn units on average (K_TRIM {rig.saber.k_trim:+.4f} x speed {sp})")
    print("  -> measure distance traveled and sideways drift")
    return dh / a.seconds


def do_ktrim(rig, a):
    ks = [float(k) for k in a.k_values.split(",")]
    rates = []
    for i, k in enumerate(ks):
        rig.saber.k_trim = k
        input(f"[{i + 1}/{len(ks)}] K_TRIM {k:+.4f}: place the robot, press Enter to drive...")
        rates.append(do_straight(rig, a))
    print("\nK_TRIM   deg/s")
    for k, r in zip(ks, rates):
        print(f"{k:+.4f}  {r:+.2f}")
    if len(ks) >= 2:
        # least-squares line rate = m*k + c -> zero at k = -c/m
        n = len(ks); mk = sum(ks) / n; mr = sum(rates) / n
        sxx = sum((k - mk) ** 2 for k in ks)
        if sxx > 0:
            m = sum((k - mk) * (r - mr) for k, r in zip(ks, rates)) / sxx
            if abs(m) > 1e-9:
                k0 = mk - mr / m
                print(f"Suggested K_TRIM = {k0:+.4f} (zero heading drift at speed {signed(a.speed, a.reverse)}); "
                      f"put it in drive_config.py and re-check with 'straight'")
                return
        print("No suggestion: the drift did not change with K_TRIM (deadband swallowing small turns?)")


def do_sweep(rig, a):
    rows = []
    for s in SWEEP_SPEEDS:
        print(f"sweep: speed {-s} for {SWEEP_SECONDS:.0f} s -- watch: smooth, jerky or stalled?")
        dh, _, _, _, _ = rig.run(-s, SWEEP_SECONDS)
        rows.append((s, dh))
        rig.wait(SWEEP_PAUSE)
    print("\nspeed  heading change")
    for s, dh in rows:
        print(f"{-s:5d}  {dh:+6.1f} deg ({dh / SWEEP_SECONDS:+.2f} deg/s)")
    print("AUTO_SLOW_SPEED = the lowest speed that moved smoothly (negative = forward)")


def do_stopdist(rig, a):
    sp = signed(a.speed, a.reverse)
    print(f"stopdist: speed {sp} for {a.seconds:.1f} s, then stop")
    dh, _, _, stop_wall, stop_mono = rig.run(sp, a.seconds)
    print(f"  STOP sent at {stop_wall.strftime('%H:%M:%S.%f')[:-3]} (monotonic {stop_mono:.3f}); heading change {dh:+.1f} deg")
    print("  -> measure from the robot's position at that moment to where it stopped")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["straight", "ktrim", "sweep", "stopdist"])
    ap.add_argument("--speed", type=int, default=50)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--k-trim", type=float, default=None, help="override drive_config.K_TRIM")
    ap.add_argument("--k-values", default="0,-0.02,-0.04", help="ktrim mode: K values to try")
    a = ap.parse_args()
    if not 0 < a.speed <= 127:
        sys.exit("--speed must be 1..127 (magnitude)")

    rig = Rig(a.k_trim)
    try:
        {"straight": do_straight, "ktrim": do_ktrim, "sweep": do_sweep, "stopdist": do_stopdist}[a.mode](rig, a)
    except EStop:
        print("EMERGENCY STOP (PS5 button)")
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        rig.close()


if __name__ == "__main__":
    main()
