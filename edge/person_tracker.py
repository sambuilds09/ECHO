"""Session-scoped Person Tracker + Occlusion / ID-Switch Recovery for ECHO.

Reuses detections from the existing YOLO + ByteTrack pipeline (no separate
detector, no facial recognition, no biometric embeddings, no cross-camera
identity claims).

Responsibilities:
- Map camera-local ByteTrack IDs (`person` class) to readable session labels
  (`Person #1`, `Person #2`, ...).
- Maintain trajectories (bbox, centroid, timestamp, confidence, velocity).
- Re-associate brief occlusions or ByteTrack ID switches within a short grace
  window using ONLY non-biometric spatio-temporal continuity (velocity-predicted
  position, box scale similarity, and coarse clothing-region color).
- Emit conservative session lifecycle events: `person_entered`, `person_left`.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from activity_classifier import TemporalActivityClassifier


def _bbox_centroid(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = bbox
    return (round(x + w / 2.0, 1), round(y + h / 2.0, 1))


def _coarse_clothing_rgb(frame, bbox: tuple[int, int, int, int]) -> tuple[float, float, float] | None:
    """Coarse central torso color ONLY (never crops the head/face region)."""
    if frame is None:
        return None
    try:
        x, y, w, h = [int(v) for v in bbox]
        if w < 12 or h < 20:
            return None
        # Strictly lower/mid torso band (30%..70% down from top), skipping head/face
        x1 = max(0, x + w // 4)
        x2 = min(frame.width, x + (3 * w) // 4)
        y1 = max(0, y + int(h * 0.30))
        y2 = min(frame.height, y + int(h * 0.70))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame.crop((x1, y1, x2, y2)).convert("RGB").resize((8, 8))
        px = list(crop.getdata())
        n = len(px) or 1
        return (
            sum(p[0] for p in px) / n,
            sum(p[1] for p in px) / n,
            sum(p[2] for p in px) / n,
        )
    except Exception:
        return None


@dataclass
class TrackedPerson:
    person_num: int
    raw_track_id: int
    first_seen_ts: float
    last_seen_ts: float
    last_bbox: tuple[int, int, int, int]
    last_centroid: tuple[float, float]
    last_conf: float
    hit_count: int = 1
    status: str = "ACTIVE"            # ACTIVE | OCCLUDED | LEFT
    entered_emitted: bool = False
    vx: float = 0.0
    vy: float = 0.0
    torso_rgb: tuple[float, float, float] | None = None
    trajectory: deque = field(default_factory=lambda: deque(maxlen=600))
    activity: str = "unknown"
    activity_confidence: float = 0.0
    activity_model_version: str = "echo-temporal-box-v1"

    @property
    def label(self) -> str:
        return f"Person #{self.person_num}"


class PersonSessionTracker:
    """Assigns session-scoped Person #1, Person #2... IDs and handles brief
    occlusions / ByteTrack ID switches without facial recognition."""

    def __init__(
        self,
        camera_id: str,
        min_hits_enter: int = 2,
        occlusion_grace_s: float = 6.0,
        max_jump_scale: float = 2.4,
    ):
        self.camera_id = camera_id
        self.min_hits_enter = max(1, int(min_hits_enter))
        self.occlusion_grace_s = float(occlusion_grace_s)
        self.max_jump_scale = float(max_jump_scale)
        self._next_num = 1
        self._raw_to_num: dict[int, int] = {}
        self.people: dict[int, TrackedPerson] = {}
        self.activity_classifier = TemporalActivityClassifier()

    def _score_reassociation(
        self,
        cand: TrackedPerson,
        bbox: tuple[int, int, int, int],
        centroid: tuple[float, float],
        torso_rgb: tuple[float, float, float] | None,
        ts: float,
    ) -> float | None:
        dt = ts - cand.last_seen_ts
        if dt <= 0 or dt > self.occlusion_grace_s:
            return None

        # Predict location from recent velocity (capped to 2.5s linear motion)
        dt_pred = min(dt, 2.5)
        pred_x = cand.last_centroid[0] + cand.vx * dt_pred
        pred_y = cand.last_centroid[1] + cand.vy * dt_pred

        cw, ch = cand.last_bbox[2], cand.last_bbox[3]
        nw, nh = bbox[2], bbox[3]
        diag = max(math.hypot(cw, ch), 80.0)
        dist = math.hypot(centroid[0] - pred_x, centroid[1] - pred_y)
        max_dist = self.max_jump_scale * diag * (1.0 + 0.15 * dt)
        if dist > max_dist:
            return None

        area_c = max(cw * ch, 1)
        area_n = max(nw * nh, 1)
        size_ratio = min(area_c, area_n) / max(area_c, area_n)
        if size_ratio < 0.35:
            return None

        dist_score = max(0.0, 1.0 - dist / max_dist)
        score = 0.65 * dist_score + 0.25 * size_ratio

        if cand.torso_rgb is not None and torso_rgb is not None:
            rgb_dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(cand.torso_rgb, torso_rgb)))
            if rgb_dist > 140.0:
                return None
            score += 0.20 * max(0.0, 1.0 - rgb_dist / 140.0)

        return score

    def update(
        self,
        dets: list[tuple[int, object]],
        ts: float,
        frame=None,
        frame_w: int = 640,
        frame_h: int = 360,
    ) -> dict:
        """Process one frame of (track_id, Detection) from YOLO+ByteTrack."""
        person_dets: list[tuple[int, object]] = []
        other_objs: list[dict] = []

        for tid, det in dets:
            bbox = tuple(int(v) for v in det.bbox)
            cx, cy = _bbox_centroid(bbox)
            if det.cls == "person":
                person_dets.append((int(tid), det))
            else:
                other_objs.append({
                    "object_class": det.cls,
                    "raw_track_id": int(tid),
                    "bbox": list(bbox),
                    "centroid": [cx, cy],
                    "confidence": round(float(det.conf), 4),
                })

        seen_nums: set[int] = set()
        # First pass: update detections whose raw ByteTrack ID is already mapped
        unmapped: list[tuple[int, object]] = []
        active_people_payload: list[dict] = []
        lifecycle_events: list[dict] = []

        for tid, det in person_dets:
            pnum = self._raw_to_num.get(tid)
            p = self.people.get(pnum) if pnum is not None else None
            if p is None or p.status == "LEFT":
                unmapped.append((tid, det))
                continue
            seen_nums.add(pnum)
            reassoc = p.status == "OCCLUDED"
            self._advance_person(p, tid, det, ts, frame)
            if not p.entered_emitted and p.hit_count >= self.min_hits_enter:
                p.entered_emitted = True
                lifecycle_events.append(self._make_event("person_entered", p, ts))
            active_people_payload.append(self._person_item(p, reassociated=reassoc))

        # Second pass: attempt occlusion / ID-switch recovery for unmatched raw IDs
        occluded_cands = [
            p for num, p in self.people.items()
            if p.status == "OCCLUDED" and num not in seen_nums
        ]
        used_cands: set[int] = set()

        for tid, det in unmapped:
            bbox = tuple(int(v) for v in det.bbox)
            cx, cy = _bbox_centroid(bbox)
            trgb = _coarse_clothing_rgb(frame, bbox)

            scored: list[tuple[float, TrackedPerson]] = []
            for cand in occluded_cands:
                if cand.person_num in used_cands:
                    continue
                sc = self._score_reassociation(cand, bbox, (cx, cy), trgb, ts)
                if sc is not None and sc >= 0.45:
                    scored.append((sc, cand))

            scored.sort(key=lambda item: -item[0])
            matched: TrackedPerson | None = None
            if len(scored) == 1:
                matched = scored[0][1]
            elif len(scored) >= 2 and (scored[0][0] - scored[1][0]) >= 0.12:
                # Only re-associate when top candidate clearly beats runner-up
                matched = scored[0][1]

            if matched is not None:
                used_cands.add(matched.person_num)
                seen_nums.add(matched.person_num)
                self._raw_to_num.pop(matched.raw_track_id, None)
                self._raw_to_num[tid] = matched.person_num
                self._advance_person(matched, tid, det, ts, frame)
                if not matched.entered_emitted and matched.hit_count >= self.min_hits_enter:
                    matched.entered_emitted = True
                    lifecycle_events.append(self._make_event("person_entered", matched, ts))
                active_people_payload.append(self._person_item(matched, reassociated=True))
            else:
                pnum = self._next_num
                self._next_num += 1
                p = TrackedPerson(
                    person_num=pnum,
                    raw_track_id=tid,
                    first_seen_ts=ts,
                    last_seen_ts=ts,
                    last_bbox=bbox,
                    last_centroid=(cx, cy),
                    last_conf=float(det.conf),
                    hit_count=1,
                    status="ACTIVE",
                    torso_rgb=trgb,
                )
                p.trajectory.append((ts, cx, cy, list(bbox), round(float(det.conf), 4)))
                self.people[pnum] = p
                self._raw_to_num[tid] = pnum
                seen_nums.add(pnum)
                if self.min_hits_enter <= 1:
                    p.entered_emitted = True
                    lifecycle_events.append(self._make_event("person_entered", p, ts))
                active_people_payload.append(self._person_item(p, reassociated=False))

        # Third pass: transition unseen persons to OCCLUDED or LEFT
        for num, p in self.people.items():
            if num in seen_nums or p.status == "LEFT":
                continue
            dt = ts - p.last_seen_ts
            if dt <= self.occlusion_grace_s:
                p.status = "OCCLUDED"
                held = self.activity_classifier.hold(p.person_num)
                p.activity = held["activity"]
                p.activity_confidence = held["confidence"]
                p.activity_model_version = held["model_version"]
            else:
                p.status = "LEFT"
                self._raw_to_num.pop(p.raw_track_id, None)
                held = self.activity_classifier.hold(p.person_num)
                p.activity = held["activity"]
                p.activity_confidence = held["confidence"]
                p.activity_model_version = held["model_version"]
                if p.entered_emitted:
                    lifecycle_events.append(self._make_event("person_left", p, p.last_seen_ts))

        return {
            "camera_id": self.camera_id,
            "ts": ts,
            "frame_w": frame_w,
            "frame_h": frame_h,
            "visible_person_count": len(active_people_payload),
            "people": active_people_payload,
            "objects": other_objs,
            "events": lifecycle_events,
        }

    def finalize(self, ts: float) -> dict:
        """Close an end-of-stream session at the last real frame timestamp.
        It does not invent a future exit timestamp or add detection grace time.
        """
        lifecycle_events: list[dict] = []
        for p in self.people.values():
            if p.status == "LEFT":
                continue
            p.status = "LEFT"
            self._raw_to_num.pop(p.raw_track_id, None)
            if p.entered_emitted:
                lifecycle_events.append(self._make_event("person_left", p, p.last_seen_ts))
        return {
            "camera_id": self.camera_id,
            "ts": ts,
            "frame_w": 0,
            "frame_h": 0,
            "visible_person_count": 0,
            "people": [],
            "objects": [],
            "events": lifecycle_events,
        }

    def _advance_person(self, p: TrackedPerson, raw_tid: int, det, ts: float, frame) -> None:
        bbox = tuple(int(v) for v in det.bbox)
        cx, cy = _bbox_centroid(bbox)
        dt = max(ts - p.last_seen_ts, 1e-3)
        if p.status == "ACTIVE" and dt < 2.0:
            inst_vx = (cx - p.last_centroid[0]) / dt
            inst_vy = (cy - p.last_centroid[1]) / dt
            p.vx = 0.6 * p.vx + 0.4 * inst_vx
            p.vy = 0.6 * p.vy + 0.4 * inst_vy
        p.raw_track_id = raw_tid
        p.last_seen_ts = ts
        p.last_bbox = bbox
        p.last_centroid = (cx, cy)
        p.last_conf = float(det.conf)
        p.hit_count += 1
        p.status = "ACTIVE"
        trgb = _coarse_clothing_rgb(frame, bbox)
        if trgb is not None:
            if p.torso_rgb is None:
                p.torso_rgb = trgb
            else:
                p.torso_rgb = tuple(0.8 * a + 0.2 * b for a, b in zip(p.torso_rgb, trgb))
        p.trajectory.append((ts, cx, cy, list(bbox), round(float(det.conf), 4)))

    def _person_item(self, p: TrackedPerson, reassociated: bool = False) -> dict:
        activity = self.activity_classifier.update(
            p.person_num, p.last_seen_ts, p.last_bbox, p.last_conf,
        )
        p.activity = activity["activity"]
        p.activity_confidence = activity["confidence"]
        p.activity_model_version = activity["model_version"]
        return {
            "person_label": p.label,
            "person_num": p.person_num,
            "raw_track_id": p.raw_track_id,
            "bbox": list(p.last_bbox),
            "centroid": [p.last_centroid[0], p.last_centroid[1]],
            "confidence": round(p.last_conf, 4),
            "hit_count": p.hit_count,
            "reassociated": reassociated,
            "activity": p.activity,
            "activity_confidence": p.activity_confidence,
            "activity_model_version": p.activity_model_version,
        }

    @staticmethod
    def _make_event(event_type: str, p: TrackedPerson, ts: float) -> dict:
        return {
            "event_type": event_type,
            "person_label": p.label,
            "person_num": p.person_num,
            "raw_track_id": p.raw_track_id,
            "ts": ts,
            "first_seen_ts": p.first_seen_ts,
            "last_seen_ts": p.last_seen_ts,
            "bbox": list(p.last_bbox),
            "centroid": [p.last_centroid[0], p.last_centroid[1]],
            "confidence": round(p.last_conf, 4),
        }
