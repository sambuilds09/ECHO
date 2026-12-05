"""CameraSource — one abstraction over USB index / video file / RTSP URL.

Responsibilities (Phase 2): open, read, auto-reconnect with backoff, release,
report FPS / resolution / connection status. Never raises out of read() —
a dead camera yields None frames and a 'reconnecting' status instead of
crashing the edge agent.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import cv2


def _mask_source(src) -> str:
    s = str(src)
    if "@" in s and "://" in s:
        try:
            p = urlsplit(s)
            if p.username or p.password:
                port = f":{p.port}" if p.port else ""
                return urlunsplit((p.scheme, f"***:***@{p.hostname or ''}{port}",
                                   p.path, p.query, p.fragment))
        except Exception:
            pass
    return s


@dataclass
class CameraStatus:
    connected: bool = False
    status: str = "opening"          # opening|connected|reconnecting|disconnected|ended
    width: int = 0
    height: int = 0
    capture_fps: float = 0.0         # what the device claims
    measured_fps: float = 0.0        # frames actually read per second
    frames_read: int = 0
    reconnect_attempts: int = 0
    last_error: str | None = None


class CameraSource:
    """source: int index ("0"), video file path, or rtsp/http URL."""

    RECONNECT_BACKOFF = [1, 2, 5, 10, 10]   # seconds between attempts

    def __init__(self, source: str | int, loop_file: bool = False,
                 max_reconnects: int | None = None):
        self.raw_source = source
        self.source = int(source) if isinstance(source, str) and source.isdigit() else source
        self.is_file = isinstance(self.source, str) and Path(self.source).suffix.lower() in (
            ".mp4", ".avi", ".mov", ".mkv", ".webm")
        self.is_http_snapshot = (
            isinstance(self.source, str)
            and self.source.startswith(("http://", "https://"))
            and (self.source.lower().endswith((".jpg", ".jpeg", "/capture", "/snapshot"))
                 or "capture" in self.source.lower())
        )
        self.loop_file = loop_file and self.is_file
        self.max_reconnects = max_reconnects
        self.cap: cv2.VideoCapture | None = None
        self.state = CameraStatus()
        self._fps_window: list[float] = []
        self.open()

    # ---------------------------------------------------------------- open --
    def open(self) -> bool:
        try:
            if self.is_http_snapshot:
                # ESP32-CAM HTTP JPEG snapshot endpoint (capture only, heavy AI runs on laptop)
                frame = self._fetch_http_snapshot()
                if frame is None:
                    raise RuntimeError(f"cannot fetch snapshot from {_mask_source(self.raw_source)}")
                h, w = frame.shape[:2]
                self.state.connected = True
                self.state.status = "connected"
                self.state.width, self.state.height = w, h
                self.state.capture_fps = 0.0
                self.state.last_error = None
                return True
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(self.source)
            if not self.cap.isOpened():
                raise RuntimeError(f"cannot open source {_mask_source(self.raw_source)!r}")
            self.state.connected = True
            self.state.status = "connected"
            self.state.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
            self.state.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
            self.state.capture_fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 0.0
            self.state.last_error = None
            return True
        except Exception as exc:
            self.state.connected = False
            self.state.status = "disconnected"
            self.state.last_error = str(exc)
            return False

    def _fetch_http_snapshot(self):
        import numpy as np
        import requests
        r = requests.get(self.source, timeout=5)
        r.raise_for_status()
        arr = np.frombuffer(r.content, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    # ---------------------------------------------------------------- read --
    def read(self):
        """Return a BGR ndarray or None. Handles EOF (files) and dropouts."""
        if self.is_http_snapshot:
            if not self.state.connected:
                return self._attempt_reconnect()
            try:
                frame = self._fetch_http_snapshot()
                if frame is not None:
                    self.state.frames_read += 1
                    now = time.time()
                    self._fps_window.append(now)
                    self._fps_window = [t for t in self._fps_window if now - t <= 3.0]
                    self.state.measured_fps = round(len(self._fps_window) / 3.0, 1)
                    return frame
            except Exception as exc:
                self.state.connected = False
                self.state.status = "reconnecting"
                self.state.last_error = str(exc)
                return None
        if self.cap is None or not self.state.connected:
            return self._attempt_reconnect()
        ok, frame = self.cap.read()
        if ok and frame is not None:
            self.state.frames_read += 1
            now = time.time()
            self._fps_window.append(now)
            self._fps_window = [t for t in self._fps_window if now - t <= 3.0]
            self.state.measured_fps = round(len(self._fps_window) / 3.0, 1)
            return frame
        # read failed: end of file, or live source dropped
        if self.is_file:
            if self.loop_file:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
                if ok:
                    self.state.frames_read += 1
                    return frame
            self.state.connected = False
            self.state.status = "ended"
            return None
        self.state.connected = False
        self.state.status = "reconnecting"
        self.state.last_error = "frame read failed"
        return None

    def _attempt_reconnect(self):
        if self.state.status in ("ended", "disconnected") and self.is_file:
            return None
        if (self.max_reconnects is not None
                and self.state.reconnect_attempts >= self.max_reconnects):
            self.state.status = "disconnected"
            return None
        idx = min(self.state.reconnect_attempts, len(self.RECONNECT_BACKOFF) - 1)
        time.sleep(self.RECONNECT_BACKOFF[idx])
        self.state.reconnect_attempts += 1
        self.state.status = "reconnecting"
        if self.open():
            self.state.reconnect_attempts = 0
            return self.read()
        return None

    # --------------------------------------------------------------- misc ---
    def status_dict(self) -> dict:
        s = self.state
        return {"connected": s.connected, "status": s.status,
                "width": s.width, "height": s.height,
                "capture_fps": s.capture_fps, "measured_fps": s.measured_fps,
                "frames_read": s.frames_read,
                "reconnect_attempts": s.reconnect_attempts,
                "last_error": s.last_error, "source": _mask_source(self.raw_source)}

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.state.connected = False
        if self.state.status != "ended":
            self.state.status = "disconnected"
