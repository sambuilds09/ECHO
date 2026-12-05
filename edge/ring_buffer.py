"""Evidence ring buffer: holds the last ~N seconds of (ts, PIL.Image) frames
so events can retroactively grab the moment they describe (Phase 8.2)."""
from __future__ import annotations

import io
from collections import deque

from PIL import Image, ImageDraw


class RingBuffer:
    def __init__(self, seconds: float = 120.0):
        self.seconds = seconds
        self.frames: deque[tuple[float, Image.Image]] = deque()

    def push(self, ts: float, frame: Image.Image):
        self.frames.append((ts, frame))
        while self.frames and ts - self.frames[0][0] > self.seconds:
            self.frames.popleft()

    def nearest(self, ts: float) -> tuple[float, Image.Image] | None:
        if not self.frames:
            return None
        return min(self.frames, key=lambda f: abs(f[0] - ts))

    def evidence_jpegs(self, event: dict) -> list[tuple[str, bytes, str]]:
        """Return [(kind, bytes, mime)] for an event: annotated best + last frames."""
        out = []
        kinds = ["frame", "frame_last"]
        ts_list = [t for t in event.get("_evidence_ts", []) if t is not None]
        bbox = (event.get("location") or {}).get("bbox")
        for i, ts in enumerate(ts_list[:2]):
            hit = self.nearest(ts)
            if hit is None:
                continue
            _, frame = hit
            img = frame.copy()
            if bbox:
                d = ImageDraw.Draw(img)
                x, y, w, h = bbox
                d.rectangle([x, y, x + w, y + h], outline=(80, 240, 140), width=3)
                label = event["object"]["class"]
                d.rectangle([x, y - 16, x + 8 * len(label) + 8, y], fill=(80, 240, 140))
                d.text((x + 4, y - 15), label, fill=(10, 15, 10))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=82)
            out.append((kinds[i] if i < len(kinds) else f"frame_{i}", buf.getvalue(), "image/jpeg"))
        return out

    def clip(self, event: dict, pre: float = 60.0, post: float = 20.0) -> tuple[str, bytes, str] | None:
        """Build a short evidence clip around the event moment (Phase 8.2).

        MP4 via OpenCV when installed (real deployments); otherwise an animated
        GIF via PIL — same semantics, zero extra dependencies.
        """
        ts = event["timestamp"]
        frames = [(t, f) for t, f in self.frames if ts - pre <= t <= ts + post]
        if len(frames) < 3:
            return None
        frames = frames[-24:]  # cap length
        bbox = (event.get("location") or {}).get("bbox")
        annotated = []
        for t, f in frames:
            img = f.copy()
            d = ImageDraw.Draw(img)
            if bbox and t <= ts:
                x, y, w, h = bbox
                d.rectangle([x, y, x + w, y + h], outline=(80, 240, 140), width=2)
            d.rectangle([0, img.height - 18, img.width, img.height], fill=(0, 0, 0))
            d.text((6, img.height - 16),
                   f"evidence clip  t={t - ts:+.0f}s  {event['event_type']}",
                   fill=(80, 240, 140))
            annotated.append(img)
        try:
            import cv2
            import numpy as np
            import tempfile, os
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                path = tmp.name
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 4,
                                 annotated[0].size)
            for img in annotated:
                vw.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
            vw.release()
            data = open(path, "rb").read()
            os.unlink(path)
            return ("clip", data, "video/mp4")
        except ImportError:
            buf = io.BytesIO()
            annotated[0].save(buf, format="GIF", save_all=True,
                              append_images=annotated[1:], duration=250, loop=0)
            return ("clip", buf.getvalue(), "image/gif")
