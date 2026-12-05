"""object_appeared: fires once when a track reaches CONFIRMED with conf gate passed."""
from __future__ import annotations

from common import ulid, position_hint


class AppearRule:
    name = "appear_v1"
    DEBOUNCE = 60.0  # same (camera,class) appear suppressed within this window

    def __init__(self, cfg):
        self.cfg = cfg
        self._recent: dict[tuple[str, str], float] = {}

    def evaluate(self, tracks, newly_lost, ts, ctx):
        events = []
        for tr in tracks:
            if tr.status != "CONFIRMED" or tr.best_conf < ctx["conf_event"]:
                continue
            if "appeared" in tr.events_emitted:
                continue
            key = (tr.camera_id, tr.cls)
            if ts - self._recent.get(key, -1e18) < self.DEBOUNCE and tr.cls != "person":
                tr.events_emitted.add("appeared")  # merged into previous; don't spam
                continue
            self._recent[key] = ts
            tr.events_emitted.add("appeared")
            events.append({
                "event_id": ulid(tr.first_seen),
                "event_type": "object_appeared",
                "object": {"class": tr.cls, "attributes": tr.attributes},
                "track_id": tr.uid,
                "timestamp": tr.first_seen,
                "time_range": None,
                "location": {
                    "camera_id": tr.camera_id,
                    "bbox": list(tr.best_bbox),
                    "position_hint": position_hint(tr.best_bbox, ctx["frame_w"], ctx["frame_h"]),
                },
                "confidence": round(tr.best_conf, 3),
                "metadata": {"hit_count": tr.hit_count, "engine_rule": self.name,
                             "schema_version": 1},
                "_evidence_ts": [tr.best_frame_ts],
            })
        return events
