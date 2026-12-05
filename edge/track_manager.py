"""Track state machine (Phase 4.4).

Consumes per-frame detections that already carry tracker IDs
(from ByteTrack in live mode, or from the simulator) and maintains
TrackState objects with the NEW/TENTATIVE/CONFIRMED/MISSING/LOST lifecycle.
"""
from __future__ import annotations

from common import Detection, TrackState


class TrackManager:
    def __init__(self, camera_id: str, run_id: str,
                 min_hits: int = 5, conf_event: float = 0.55,
                 lost_timeout: float = 30.0):
        self.camera_id = camera_id
        self.run_id = run_id
        self.min_hits = min_hits
        self.conf_event = conf_event
        self.lost_timeout = lost_timeout
        self.tracks: dict[int, TrackState] = {}

    def update(self, dets: list[tuple[int, Detection]], ts: float) -> list[TrackState]:
        """dets: list of (track_id, Detection). Returns tracks that JUST transitioned to LOST."""
        seen_ids = set()
        for tid, det in dets:
            seen_ids.add(tid)
            tr = self.tracks.get(tid)
            if tr is None:
                tr = TrackState(track_id=tid, camera_id=self.camera_id, run_id=self.run_id,
                                cls=det.cls, first_seen=ts, last_seen=ts)
                self.tracks[tid] = tr
            tr.last_seen = ts
            tr.hit_count += 1
            tr.last_bbox = det.bbox
            tr.centroid_history.append((ts, *det.centroid))
            if len(tr.centroid_history) > 300:
                tr.centroid_history = tr.centroid_history[-300:]
            if det.conf > tr.best_conf:
                tr.best_conf = det.conf
                tr.best_bbox = det.bbox
                tr.best_frame_ts = ts
            if tr.status == "MISSING":          # re-acquired within grace: flap suppressed
                tr.status = "CONFIRMED"
                tr.missing_since = None
            elif tr.status == "TENTATIVE" and tr.hit_count >= self.min_hits:
                tr.status = "CONFIRMED"

        newly_lost: list[TrackState] = []
        for tr in self.tracks.values():
            if tr.track_id in seen_ids or tr.status in ("LOST",):
                continue
            if tr.status == "TENTATIVE":
                # unconfirmed tracks die silently
                if ts - tr.last_seen > 3.0:
                    tr.status = "LOST"
                continue
            if tr.status == "CONFIRMED":
                tr.status = "MISSING"
                tr.missing_since = ts
            elif tr.status == "MISSING" and ts - tr.missing_since > self.lost_timeout:
                tr.status = "LOST"
                if tr.best_conf >= self.conf_event:   # confidence gate for events
                    newly_lost.append(tr)
        return newly_lost

    def confirmed(self) -> list[TrackState]:
        return [t for t in self.tracks.values() if t.status in ("CONFIRMED", "MISSING")]

    def active_eventworthy(self) -> list[TrackState]:
        return [t for t in self.confirmed() if t.best_conf >= self.conf_event]
