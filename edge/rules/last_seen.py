"""object_last_seen: fires when a CONFIRMED track transitions to LOST."""
from __future__ import annotations

from common import ulid, position_hint


class LastSeenRule:
    name = "track_lost_v1"

    def __init__(self, cfg):
        self.cfg = cfg

    def evaluate(self, tracks, newly_lost, ts, ctx):
        events = []
        for tr in newly_lost:
            if "last_seen" in tr.events_emitted:
                continue
            tr.events_emitted.add("last_seen")
            direction = self._last_direction(tr)
            events.append({
                "event_id": ulid(tr.last_seen),
                "event_type": "object_last_seen",
                "object": {"class": tr.cls, "attributes": tr.attributes},
                "track_id": tr.uid,
                "timestamp": tr.last_seen,
                "time_range": {"start": tr.first_seen, "end": tr.last_seen},
                "location": {
                    "camera_id": tr.camera_id,
                    "bbox": list(tr.last_bbox),
                    "position_hint": position_hint(tr.last_bbox, ctx["frame_w"], ctx["frame_h"]),
                },
                "confidence": round(tr.best_conf, 3),
                "metadata": {"hit_count": tr.hit_count, "engine_rule": self.name,
                             "visible_seconds": round(tr.last_seen - tr.first_seen, 1),
                             "last_movement": direction, "schema_version": 1},
                "_evidence_ts": [tr.best_frame_ts, tr.last_seen],
            })
        return events

    @staticmethod
    def _last_direction(tr) -> str:
        h = tr.centroid_history
        if len(h) < 4:
            return "unknown"
        (t0, x0, y0), (t1, x1, y1) = h[-4], h[-1]
        dx = x1 - x0
        if abs(dx) < 15:
            return "stationary"
        return "moving right" if dx > 0 else "moving left"
