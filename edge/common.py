"""Shared primitives for the ECHO edge agent."""
from __future__ import annotations

import os
import time
import random
import string
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader matching backend/app/config.py (real env always wins)."""
    env_path = path or (Path(__file__).resolve().parent.parent / ".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

_B32 = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"  # Crockford


def ulid(ts: float | None = None) -> str:
    """Minimal ULID: 48-bit ms timestamp + 80 bits randomness, Crockford base32."""
    ms = int((ts if ts is not None else time.time()) * 1000)
    t = ""
    for _ in range(10):
        t = _B32[ms & 31] + t
        ms >>= 5
    r = "".join(random.choice(_B32) for _ in range(16))
    return t + r


@dataclass
class Detection:
    cls: str
    conf: float
    bbox: tuple[int, int, int, int]  # x, y, w, h (pixels)

    @property
    def centroid(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return (x + w / 2, y + h / 2)


def position_hint(bbox, frame_w: int, frame_h: int) -> str:
    """Map a bbox centroid to a human phrase: left/center/right x top/middle/bottom."""
    cx = (bbox[0] + bbox[2] / 2) / frame_w
    cy = (bbox[1] + bbox[3] / 2) / frame_h
    horiz = "left side" if cx < 0.34 else ("right side" if cx > 0.66 else "center")
    vert = "far end" if cy < 0.34 else ("near side" if cy > 0.66 else "")
    return f"{horiz} of the view" + (f", {vert}" if vert else "")


@dataclass
class TrackState:
    track_id: int
    camera_id: str
    run_id: str
    cls: str
    first_seen: float
    last_seen: float
    best_conf: float = 0.0
    hit_count: int = 0
    status: str = "TENTATIVE"  # TENTATIVE | CONFIRMED | MISSING | LOST
    missing_since: float | None = None
    last_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    best_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    centroid_history: list[tuple[float, float, float]] = field(default_factory=list)  # (ts,cx,cy)
    best_frame_ts: float | None = None
    attributes: dict = field(default_factory=dict)
    events_emitted: set = field(default_factory=set)

    @property
    def uid(self) -> str:
        return f"{self.camera_id}:{self.run_id}:{self.track_id}"
