"""
location_service_stop.py: copy of location_service.py that runs location_detect_stop
(stop-point flow). location_service.py is unchanged.

location_service.py

Intersection location worker process + the controller-side plumbing.

  SharedFrames   latest 640x480 BGR frame per camera in multiprocessing.shared_memory,
                 with frame id + time.monotonic() timestamp, guarded by a lock
                 (latest-frame only, no queue).
  FramePublisher thread in the controller: copies each new camera frame into SharedFrames.
  worker_main    the spawned process: copy newest frames -> location_detect.analyze_pair
                 -> one LocationResult on a maxsize-1 queue (old result replaced).
                 Never touches motors, drawing or sound.
  LocationClient controller handle: start(), poll() (non-blocking), reset(), shutdown().
"""

import multiprocessing as mp
import queue
import threading
import time
from multiprocessing import shared_memory

import numpy as np

import location_config as C

CAMERAS = ("front", "side")
FRAME_SHAPE = (C.FRAME_H, C.FRAME_W, 3)
FRAME_BYTES = C.FRAME_H * C.FRAME_W * 3
HEADER_BYTES = 16          # int64 frame id, float64 timestamp


class SharedFrames:
    """One shared-memory block per camera: [frame_id, ts][frame bytes]; one lock per camera."""

    def __init__(self, names=None, locks=None, create=False):
        self.shm, self.locks, self.header, self.frame = {}, {}, {}, {}
        for i, cam in enumerate(CAMERAS):
            if create:
                shm = shared_memory.SharedMemory(create=True, size=HEADER_BYTES + FRAME_BYTES)
            else:
                shm = shared_memory.SharedMemory(name=names[cam])
            self.shm[cam] = shm
            self.locks[cam] = locks[cam]
            self.header[cam] = np.ndarray((2,), np.float64, buffer=shm.buf[:HEADER_BYTES])
            self.frame[cam] = np.ndarray(FRAME_SHAPE, np.uint8, buffer=shm.buf[HEADER_BYTES:])
            if create:
                self.header[cam][:] = 0

    def names(self):
        return {cam: self.shm[cam].name for cam in CAMERAS}

    def write(self, cam, frame, frame_id, ts):
        with self.locks[cam]:
            np.copyto(self.frame[cam], frame)
            self.header[cam][0] = frame_id
            self.header[cam][1] = ts

    def frame_id(self, cam):
        return int(self.header[cam][0])    # a racy peek is fine: only used to see "new frame?"

    def read(self, cam, out):
        """Copy the newest frame into out; returns (frame_id, ts)."""
        with self.locks[cam]:
            np.copyto(out, self.frame[cam])
            return int(self.header[cam][0]), float(self.header[cam][1])

    def close(self, unlink=False):
        self.header.clear(); self.frame.clear()      # drop the numpy views before closing
        for shm in self.shm.values():
            try:
                shm.close()
                if unlink:
                    shm.unlink()
            except Exception:
                pass


class FramePublisher(threading.Thread):
    """Controller-side thread: copy each new camera frame into shared memory (off the main loop)."""

    def __init__(self, frames, streams):
        super().__init__(daemon=True, name="frame-publisher")
        self.frames = frames
        self.streams = streams            # {"front": CameraStream, "side": CameraStream}
        self._stop_flag = threading.Event()
        self.published = {cam: 0 for cam in CAMERAS}
        self.active = False                # only copy frames while the worker is enabled

    def run(self):
        last = {cam: 0 for cam in CAMERAS}
        while not self._stop_flag.is_set():
            if not self.active:
                time.sleep(0.05)
                continue
            for cam, stream in self.streams.items():
                frame, fid = stream.latest()
                if frame is None or fid == last[cam]:
                    continue
                last[cam] = fid
                ts = getattr(stream, "_frame_time", None) or time.monotonic()
                try:
                    self.frames.write(cam, frame, fid, ts)
                    self.published[cam] += 1
                except Exception as e:
                    print(f"Frame publish error ({cam}): {e}")
            time.sleep(C.PUBLISH_POLL_S)

    def stop(self):
        self._stop_flag.set()
        self.join(1.0)


def _put_latest(q, item):
    """maxsize-1 queue: replace an unread result instead of blocking."""
    while True:
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass


def worker_main(names, locks, result_q, cmd_q):
    """Spawned worker process. Imports detection only (no hardware)."""
    from location_detect_stop import SignTracker, ZoneMachine, analyze_pair

    frames = SharedFrames(names, locks)
    bufs = {cam: np.empty(FRAME_SHAPE, np.uint8) for cam in CAMERAS}
    tracker, machine = SignTracker(), ZoneMachine()
    last_front = 0
    log, seq = [], 0
    last_run = 0.0
    enabled_at = 0.0
    session = None          # None = disabled: block on the command queue, no CPU use
    try:
        while True:
            if session is None:
                cmd = cmd_q.get()                    # idle until a command arrives
            else:
                try:
                    cmd = cmd_q.get_nowait()
                except queue.Empty:
                    cmd = None
            name, arg = (cmd if isinstance(cmd, tuple) else (cmd, None))
            if name == "shutdown":
                return
            if name == "stopped":
                machine.robot_stopped = bool(arg)   # judging/pause stops don't count as driving
                continue
            if name in ("reset", "enable"):
                # fresh temporal state: sign tracking, crossroad tracking, counters, timeouts
                tracker.reset()
                machine.reset()
                last_front = 0
                if name == "enable":
                    session = arg
                    enabled_at = time.monotonic()   # frames captured before this belong to no session
                    log, seq = [], 0
                    continue
            if name == "disable":
                session = None
                continue
            if session is None:
                continue

            if frames.frame_id("front") == last_front or time.monotonic() - last_run < C.WORKER_MIN_PERIOD_S:
                time.sleep(C.WORKER_IDLE_SLEEP)
                continue
            last_run = time.monotonic()
            fid, fts = frames.read("front", bufs["front"])
            if fts < enabled_at:
                last_front = fid
                continue
            sid, sts = frames.read("side", bufs["side"])
            last_front = fid
            front = bufs["front"] if fid > 0 else None
            side = bufs["side"] if sid > 0 and time.monotonic() - sts < 0.5 else None
            result = analyze_pair(front, side, tracker, machine, fid, sid, fts, sts)
            result.session_id = session
            if name == "reset":
                result.events.append("reset")
            for e in result.events:
                seq += 1
                log.append((seq, time.monotonic(), e))
            del log[:-20]
            result.event_log = list(log)
            _put_latest(result_q, result)
    except KeyboardInterrupt:
        pass
    finally:
        frames.close()


class LocationClient:
    """Controller handle for the worker. All calls are non-blocking."""

    def __init__(self):
        self.ctx = mp.get_context("spawn")    # cameras/IMU/pygame are open in the parent: don't fork
        self.locks = {cam: self.ctx.Lock() for cam in CAMERAS}
        self.frames = SharedFrames(locks=self.locks, create=True)
        self.result_q = self.ctx.Queue(maxsize=1)
        self.cmd_q = self.ctx.Queue(maxsize=8)
        self.proc = None
        self.publisher = None
        self.latest = None

    def start(self, streams):
        self.proc = self.ctx.Process(target=worker_main, name="location-worker", daemon=True,
                                     args=(self.frames.names(), self.locks, self.result_q, self.cmd_q))
        self.proc.start()
        self.publisher = FramePublisher(self.frames, streams)
        self.publisher.start()

    def alive(self):
        return self.proc is not None and self.proc.is_alive()

    def poll(self):
        """Newest result if one arrived since the last poll, else None."""
        try:
            self.latest = self.result_q.get_nowait()
            return self.latest
        except (queue.Empty, OSError, EOFError):
            return None

    def _cmd(self, cmd):
        try:
            self.cmd_q.put_nowait(cmd)
        except queue.Full:
            pass

    def reset(self):
        self._cmd("reset")

    def enable(self, session_id):
        """Reset to CONTINUE_TRAVEL and start processing; results carry session_id."""
        if self.publisher is not None:
            self.publisher.active = True
        self.latest = None
        self._cmd(("enable", session_id))

    def set_stopped(self, stopped):
        """Tell the zone machine whether the controller is holding the robot stopped."""
        self._cmd(("stopped", bool(stopped)))

    def disable(self):
        """Stop processing; the worker blocks idle until the next enable."""
        if self.publisher is not None:
            self.publisher.active = False
        self.latest = None
        self._cmd("disable")
        self.poll()                 # drop a result that is already waiting

    def shutdown(self):
        if self.publisher is not None:
            self.publisher.stop()
        if self.proc is not None:
            self._cmd("shutdown")
            self.proc.join(2.0)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(1.0)
        for q in (self.result_q, self.cmd_q):
            try:
                q.cancel_join_thread()
                q.close()
            except Exception:
                pass
        self.frames.close(unlink=True)
