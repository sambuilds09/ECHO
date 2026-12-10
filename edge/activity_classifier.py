"""Conservative CPU-only temporal activity classifier for existing person boxes.

This MVP uses normalized bounding-box and centroid movement features because
no pose/keypoint model or pose weights are present in ECHO. It never reports a
complex action and falls back to UNKNOWN.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math


MODEL_VERSION = "echo-temporal-box-v1"
SUPPORTED = ("standing", "walking", "running", "sitting", "bending", "unknown")


@dataclass
class ActivityState:
    activity: str = "unknown"
    confidence: float = 0.0
    candidate: str = "unknown"
    candidate_hits: int = 0
    start_ts: float | None = None
    points: deque = field(default_factory=lambda: deque(maxlen=30))


class TemporalActivityClassifier:
    def __init__(self, persistence_frames: int = 6, confidence_threshold: float = 0.55,
                 process_stride: int = 1):
        self.persistence_frames = max(2, int(persistence_frames))
        self.confidence_threshold = float(confidence_threshold)
        self.process_stride = max(1, int(process_stride))
        self.states: dict[int, ActivityState] = {}
        self._frame_counts: dict[int, int] = {}

    def update(self, person_num: int, ts: float, bbox: list[int] | tuple,
               detection_confidence: float) -> dict:
        state = self.states.setdefault(person_num, ActivityState())
        count = self._frame_counts.get(person_num, 0) + 1
        self._frame_counts[person_num] = count

        x, y, w, h = [float(v) for v in bbox]
        w = max(w, 1.0)
        h = max(h, 1.0)
        cx = x + w / 2.0
        cy = y + h / 2.0
        state.points.append({
            "ts": float(ts),
            "cx": cx,
            "cy": cy,
            "w": w,
            "h": h,
            "aspect": h / w,
        })

        if count % self.process_stride != 0:
            return self._result(state)
        if len(state.points) < 3:
            state.candidate = "unknown"
            state.candidate_hits = 0
            return self._result(state)

        candidate, confidence = self._classify(state.points, float(detection_confidence))
        if candidate == state.candidate:
            state.candidate_hits += 1
        else:
            state.candidate = candidate
            state.candidate_hits = 1

        if state.candidate_hits >= self.persistence_frames and confidence >= self.confidence_threshold:
            if state.activity != candidate:
                state.activity = candidate
                state.start_ts = float(ts)
            state.confidence = confidence
        else:
            state.activity = "unknown"
            state.confidence = max(0.0, min(confidence, 0.49))

        return self._result(state)

    def hold(self, person_num: int) -> dict:
        state = self.states.setdefault(person_num, ActivityState())
        state.candidate = "unknown"
        state.candidate_hits = 0
        state.activity = "unknown"
        state.confidence = 0.0
        return self._result(state)

    def reset(self, person_num: int | None = None) -> None:
        if person_num is None:
            self.states.clear()
            self._frame_counts.clear()
        else:
            self.states.pop(person_num, None)
            self._frame_counts.pop(person_num, None)

    def _result(self, state: ActivityState) -> dict:
        return {
            "activity": state.activity if state.activity in SUPPORTED else "unknown",
            "confidence": round(max(0.0, min(1.0, state.confidence)), 3),
            "model_version": MODEL_VERSION,
            "start_ts": state.start_ts,
        }

    def _classify(self, points: deque, detection_confidence: float) -> tuple[str, float]:
        recent = list(points)[-min(len(points), 18):]
        first = recent[0]
        last = recent[-1]
        dt = max(float(last["ts"]) - float(first["ts"]), 1e-3)

        speed_samples = []
        height_samples = []
        aspect_samples = []
        for prev, curr in zip(recent, recent[1:]):
            step_dt = max(float(curr["ts"]) - float(prev["ts"]), 1e-3)
            dist = math.hypot(curr["cx"] - prev["cx"], curr["cy"] - prev["cy"])
            median_h = max((curr["h"] + prev["h"]) / 2.0, 1.0)
            speed_samples.append(dist / median_h / step_dt)
            height_samples.append(curr["h"])
            aspect_samples.append(curr["aspect"])

        median_speed = sorted(speed_samples)[len(speed_samples) // 2]
        median_height = sorted(height_samples)[len(height_samples) // 2]
        median_aspect = sorted(aspect_samples)[len(aspect_samples) // 2]
        height_change = (last["h"] - first["h"]) / max(median_height, 1.0)
        vertical_change = (last["cy"] - first["cy"]) / max(median_height, 1.0)
        total_travel = math.hypot(last["cx"] - first["cx"], last["cy"] - first["cy"])
        normalized_travel = total_travel / max(median_height, 1.0)

        det_factor = max(0.0, min(1.0, detection_confidence))
        span_factor = min(1.0, dt / 2.0)

        if len(recent) >= 5 and height_change < -0.18 and vertical_change > 0.08:
            confidence = 0.52 + 0.25 * min(abs(height_change), 0.5) + 0.12 * span_factor
            return "bending", min(0.88, confidence * det_factor)

        if median_speed >= 0.75 and median_aspect >= 1.12 and normalized_travel >= 0.45:
            confidence = 0.58 + 0.22 * min(median_speed, 2.0) + 0.12 * span_factor
            return "running", min(0.92, confidence * det_factor)

        if 0.12 <= median_speed < 0.75 and median_aspect >= 1.12 and normalized_travel >= 0.18:
            confidence = 0.56 + 0.18 * min(median_speed, 0.75) + 0.12 * span_factor
            return "walking", min(0.86, confidence * det_factor)

        if median_speed < 0.12 and 0.78 <= median_aspect < 1.45:
            confidence = 0.55 + 0.16 * (1.45 - median_aspect) + 0.12 * span_factor
            return "sitting", min(0.84, confidence * det_factor)

        if median_speed < 0.12 and median_aspect >= 1.45:
            confidence = 0.58 + 0.12 * min(median_aspect / 2.0, 0.5) + 0.12 * span_factor
            return "standing", min(0.86, confidence * det_factor)

        return "unknown", 0.35
