"""crowd_formed / crowd_dispersed with hysteresis (Phase 5.2).

Forms at count >= N sustained >= T seconds; disperses at count <= N-2
sustained >= T seconds. Tracks peak count for metadata.
"""
from __future__ import annotations

from common import ulid


class CrowdRule:
    name = "crowd_v1"

    def __init__(self, cfg):
        self.N = cfg.get("crowd_n", 4)
        self.T = cfg.get("crowd_sustain_s", 10.0)
        self.state = "idle"          # idle | pending | active | ending
        self.since = None
        self.formed_at = None
        self.peak = 0
        self.formed_event_id = None

    def evaluate(self, tracks, newly_lost, ts, ctx):
        persons = [t for t in tracks if t.cls == "person" and t.status == "CONFIRMED"]
        n = len(persons)
        events = []

        if self.state == "idle":
            if n >= self.N:
                self.state, self.since = "pending", ts
        elif self.state == "pending":
            if n < self.N:
                self.state = "idle"
            elif ts - self.since >= self.T:
                self.state, self.formed_at, self.peak = "active", self.since, n
                self.formed_event_id = ulid(self.since)
                events.append(self._event("crowd_formed", self.formed_event_id,
                                          self.since, n, ts, ctx))
        elif self.state == "active":
            self.peak = max(self.peak, n)
            if n <= self.N - 2:
                self.state, self.since = "ending", ts
        elif self.state == "ending":
            if n > self.N - 2:
                self.state = "active"
            elif ts - self.since >= self.T:
                self.state = "idle"
                events.append(self._event("crowd_dispersed", ulid(ts), ts, n, ts, ctx,
                                          extra={"crowd_duration_s": round(ts - self.formed_at, 1),
                                                 "formed_event_id": self.formed_event_id}))
        return events

    def _event(self, etype, eid, when, count, now, ctx, extra=None):
        return {
            "event_id": eid,
            "event_type": etype,
            "object": {"class": "person", "attributes": {}},
            "track_id": None,
            "timestamp": when,
            "time_range": {"start": self.formed_at, "end": now} if etype == "crowd_dispersed" else None,
            "location": {"camera_id": ctx["camera_id"], "bbox": None, "position_hint": None},
            "confidence": 0.9,
            "metadata": {"person_count": count, "peak_count": self.peak,
                         "engine_rule": self.name, "schema_version": 1, **(extra or {})},
            "_evidence_ts": [when],
        }
