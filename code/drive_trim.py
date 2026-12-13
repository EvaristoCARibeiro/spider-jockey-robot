"""
drive_trim.py

TrimmedDrive: wraps the Sabertooth with the same drive(speed, turn) / stop()
interface and adds a speed-proportional trim:

    turn_out = turn + K_TRIM * speed

Zero at speed 0 (no creep or spin of its own), flips sign in reverse. The
fractional part of the trim is carried to the next command so low speeds get
the right average trim; it resets whenever speed is 0. Every other attribute
(set_ramping, close, ...) passes through to the Sabertooth.
"""

import drive_config as DC


class TrimmedDrive:
    def __init__(self, saber, k_trim=None):
        self._saber = saber
        self.k_trim = DC.K_TRIM if k_trim is None else k_trim
        self._acc = 0.0
        self.last = (0, 0)          # (speed, turn) actually sent

    def drive(self, speed, turn):
        speed, turn = int(speed), int(turn)
        if speed == 0:
            self._acc = 0.0
            out = turn
        else:
            want = self.k_trim * speed + self._acc
            add = int(round(want))
            self._acc = want - add
            out = turn + add
        if abs(out) > DC.TURN_MAX:
            out = DC.TURN_MAX if out > 0 else -DC.TURN_MAX
            self._acc = 0.0
        self.last = (speed, out)
        self._saber.drive(speed, out)

    def stop(self):
        self._acc = 0.0
        self.last = (0, 0)
        self._saber.stop()

    def __getattr__(self, name):
        return getattr(self._saber, name)
