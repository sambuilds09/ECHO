"""In-memory registry of the latest live frame + telemetry per camera.

The edge agent POSTs annotated JPEG frames (a few per second) with a small
metadata JSON. The dashboard consumes them as an MJPEG stream — near-live
video without WebRTC complexity. Nothing here touches the database; a camera
is 'online' when its last frame is fresh.

Privacy note (Phase 15): frames stay in process memory on this machine and
are served only by this local API; nothing is sent to external services.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field


@dataclass
class LiveCamera:
    jpeg: bytes | None = None
    frame_ts: float = 0.0
    meta: dict = field(default_factory=dict)   # fps, resolution, detections, status...
    version: int = 0                           # bumped on every new frame


_cameras: dict[str, LiveCamera] = {}

ONLINE_WINDOW_S = 15.0


def put_frame(camera_id: str, jpeg: bytes, meta: dict | None = None) -> None:
    cam = _cameras.setdefault(camera_id, LiveCamera())
    cam.jpeg = jpeg
    cam.frame_ts = time.time()
    if meta:
        cam.meta = meta
    cam.version += 1


def put_meta(camera_id: str, meta: dict) -> None:
    cam = _cameras.setdefault(camera_id, LiveCamera())
    cam.meta = {**cam.meta, **meta}


def get(camera_id: str) -> LiveCamera | None:
    return _cameras.get(camera_id)


def live_info(camera_id: str) -> dict:
    cam = _cameras.get(camera_id)
    if cam is None or cam.frame_ts == 0:
        return {"live": False, "status": "no_signal", "frame_age_s": None, "meta": {}}
    age = time.time() - cam.frame_ts
    edge_status = (cam.meta or {}).get("status", "connected")
    status = edge_status if age <= ONLINE_WINDOW_S else "stale"
    return {"live": age <= ONLINE_WINDOW_S and edge_status == "connected",
            "status": status, "frame_age_s": round(age, 1), "meta": cam.meta or {}}


async def mjpeg_stream(camera_id: str, max_fps: float = 10.0,
                       max_frames: int | None = None):
    """Async generator yielding multipart JPEG parts as frames arrive.
    max_frames bounds the stream (used by tests/debugging); None = endless."""
    boundary = b"--echoframe\r\n"
    last_version = -1
    sent = 0
    min_interval = 1.0 / max_fps
    while max_frames is None or sent < max_frames:
        cam = _cameras.get(camera_id)
        if cam is not None and cam.jpeg is not None and cam.version != last_version:
            last_version = cam.version
            yield (boundary + b"Content-Type: image/jpeg\r\n"
                   + f"Content-Length: {len(cam.jpeg)}\r\n\r\n".encode()
                   + cam.jpeg + b"\r\n")
            sent += 1
        await asyncio.sleep(min_interval)
