"""Where frames come from.

  camera  a webcam pointed at the screen, or an HDMI capture card (both are "cameras" to the PC)
  video   a recorded file, for working on recognition without the console
  sim     the simulated console (switchlink.sim), optionally through its simulated camera

``Grabber`` reads a source on its own thread and keeps only the newest frame, so the rest of the
program never works on a stale image.
"""
from __future__ import annotations

import threading
import time

import cv2

from .sim import SimGame, Camera

BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}


class FrameSource:
    name = "source"
    live = True                 # False: frames come as fast as they are asked for (files)

    def read(self):
        """(frame BGR or None, timestamp in seconds). None when no new frame is available."""
        raise NotImplementedError

    def close(self):
        pass


class CameraSource(FrameSource):
    def __init__(self, device=0, width=1280, height=720, fps=60, backend="dshow"):
        self.name = f"camera {device}"
        self.cap = cv2.VideoCapture(int(device), BACKENDS.get(backend, cv2.CAP_ANY))
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {device} (backend {backend})")
        # MJPG lets most capture cards deliver 60 fps at 720p/1080p over USB
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.name += f" {self.size[0]}x{self.size[1]} @ {self.fps:.0f}"

    def read(self):
        ok, frame = self.cap.read()
        return (frame if ok else None), time.perf_counter()

    def close(self):
        self.cap.release()


class VideoSource(FrameSource):
    live = False

    def __init__(self, path, loop=True, realtime=True):
        self.name = f"video {path}"
        self.path = path
        self.loop = loop
        self.realtime = realtime
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = 0
        self.t0 = time.perf_counter()

    def read(self):
        if self.realtime:
            due = self.t0 + self.n / self.fps
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        ok, frame = self.cap.read()
        if not ok and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            self.n = 0
            self.t0 = time.perf_counter()
        self.n += 1
        return (frame if ok else None), (time.perf_counter() if self.realtime else self.n / self.fps)

    def close(self):
        self.cap.release()


class SimSource(FrameSource):
    """The simulated console, running in real time at 60 frames a second."""

    def __init__(self, seed=None, opponent=None, camera: Camera | None = None, solo=False, button_map=None):
        self.name = "simulated console" + (" through a simulated camera" if camera else "")
        self.opponent = opponent
        self.camera = camera
        self.solo = solo
        self.map = button_map
        self.seed = seed
        self.restart()

    def restart(self):
        import random
        seed = self.seed if self.seed is not None else random.randrange(1 << 30)
        self.game = SimGame(seed=seed, opponent=self.opponent, solo=self.solo, button_map=self.map)
        self.t0 = time.perf_counter()
        self.ticks = 0
        self.over_at = None

    def backend(self):
        return _SimPort(self)

    def read(self):
        now = time.perf_counter()
        due = int((now - self.t0) * 60)
        if due <= self.ticks:
            time.sleep(0.002)
            return None, now
        for _ in range(min(due - self.ticks, 6)):
            self.game.tick()
        self.ticks = due
        if self.game.match.over:
            self.over_at = self.over_at or now
            if now - self.over_at > 4.0:          # start another match, like pressing "rematch"
                held = self.game.held
                self.restart()
                self.game.held = held
        screen = self.game.render()
        return (self.camera.shoot(screen) if self.camera else screen), now

    def corners(self):
        return self.camera.corners if self.camera else [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


class _SimPort:
    """Controller backend that follows the SimSource through restarts."""
    name = "simulated console"

    def __init__(self, source):
        self.source = source

    def send(self, buttons):
        self.source.game.held = frozenset(buttons)

    def keepalive(self, buttons):
        self.source.game.held = frozenset(buttons)

    def close(self):
        pass

    def status(self):
        return self.name


class Grabber:
    """Reads a source on a thread; ``latest()`` returns the newest unseen frame or None."""

    def __init__(self, source: FrameSource):
        self.source = source
        self._lock = threading.Lock()
        self._frame = None
        self._t = 0.0
        self._fresh = False
        self.error = None
        self.count = 0
        self.fps = 0.0
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="grabber", daemon=True)
        self._thread.start()

    def _run(self):
        t_last = time.perf_counter()
        n_last = 0
        while not self._stop:
            try:
                frame, t = self.source.read()
            except Exception as e:           # a camera unplugged mid-run must not kill the program
                self.error = repr(e)
                time.sleep(0.2)
                continue
            if frame is None:
                if self.source.live:
                    time.sleep(0.001)
                continue
            with self._lock:
                self._frame, self._t, self._fresh = frame, t, True
            self.count += 1
            now = time.perf_counter()
            if now - t_last >= 1.0:
                self.fps = (self.count - n_last) / (now - t_last)
                t_last, n_last = now, self.count

    def latest(self):
        with self._lock:
            if not self._fresh:
                return None, 0.0
            self._fresh = False
            return self._frame, self._t

    def close(self):
        self._stop = True
        self._thread.join(timeout=1.0)
        self.source.close()


def make_source(cfg: dict, opponent=None, sim_camera=False, button_map=None) -> FrameSource:
    kind = cfg.get("kind", "sim")
    if kind == "camera":
        return CameraSource(cfg.get("device", 0), cfg.get("width", 1280), cfg.get("height", 720),
                            cfg.get("fps", 60), cfg.get("backend", "dshow"))
    if kind == "video":
        return VideoSource(cfg["path"], loop=cfg.get("loop_video", True))
    return SimSource(opponent=opponent, camera=Camera() if sim_camera else None, button_map=button_map)
