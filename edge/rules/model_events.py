"""ModelEventRule: the trained ECHO Event Model as ONE MORE RULE inside the
existing EventEngine — not a second pipeline.

Division of labour (no duplication):
- deterministic rules keep owning object_appeared / object_last_seen /
  crowd_formed / crowd_dispersed (proven, explainable);
- the model contributes ONLY the temporal-pattern classes no rule covers:
  object_left_behind, object_picked_up, object_dropped, object_stationary,
  object_moved.

Honesty / safety:
- events carry metadata.source="echo_event_model" so the backend labels them
  MODEL-DERIVED EVENT (never plain OBSERVED);
- predictions below the confidence threshold are dropped (UNKNOWN), never
  forced into a class;
- if the artifact / scikit-learn is unavailable the rule disables itself and
  the engine runs exactly as before (fail-open to deterministic behaviour);
- track IDs stay camera-local; no identity features are used.
"""
from __future__ import annotations

import os
import sys
from collections import deque
from pathlib import Path

from common import ulid, position_hint

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# classes the model is allowed to emit as stored events (lowercase DB types)
EMIT = {
    "OBJECT_LEFT_BEHIND": "object_left_behind",
    "OBJECT_PICKED_UP": "object_picked_up",
    "OBJECT_DROPPED": "object_dropped",
    "OBJECT_STATIONARY": "object_stationary",
    "OBJECT_MOVED": "object_moved",
}


def _load_model():
    """Best-effort model load; any failure -> None (rule becomes a no-op)."""
    if os.environ.get("ECHO_EVENT_MODEL", "1") == "0":
        return None
    try:
        if str(_REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(_REPO_ROOT))
        from ml.inference import EchoEventModel
        return EchoEventModel.load()
    except Exception:
        return None


class ModelEventRule:
    name = "echo_event_model_v1"

    WINDOW_S = 24.0          # observation window fed to the classifier
    EVAL_EVERY_S = 4.0       # stream-time between classifier evaluations
    MIN_OBS = 8              # min observations of the focus object
    MIN_WINDOW_S = 8.0       # min window span before classifying
    TYPE_GAP_S = 15.0        # min gap between different model events per track

    def __init__(self, cfg):
        self.model = _load_model()
        self.enabled = self.model is not None
        self.history: dict[str, dict] = {}   # uid -> {cls, track_id, obs deque}
        self.last_eval = -1e18
        self.emitted: dict[str, dict] = {}   # uid -> {type: ts}
        self.pending: dict[str, tuple] = {}  # uid -> (terminal_type, streak)
        self.lost_tracks: dict[str, dict] = {}
    # ------------------------------------------------------------ helpers --
    def _record(self, tracks, ts):
      for tr in tracks:
        if tr.status != "CONFIRMED":
            continue

        h = self.history.setdefault(tr.uid, {
            "cls": tr.cls,
            "track_id": tr.track_id,
            "obs": deque()
        })

        x, y, w, h_ = tr.last_bbox

        h["obs"].append((
            ts,
            x + w / 2,
            y + h_ / 2,
            w,
            h_
        ))

    def _record_lost(self, newly_lost, ts):
        for tr in newly_lost:
            history = self.history.get(tr.uid)
            observations = history["obs"] if history else None

            self.lost_tracks[tr.uid] = {
                "class": tr.cls,
                "track_id": tr.track_id,
                "last_seen": tr.last_seen,
                "lost_at": ts,
                "last_observation": (
                    observations[-1] if observations else None
                ),
                "last_bbox": tuple(tr.last_bbox),
            }


    def _prune_history(self, ts):
        cutoff = ts - self.WINDOW_S
        stale_before = ts - (
            self.WINDOW_S + self.SETTLE_S + self.ABSENT_S
        )

        for uid, h in list(self.history.items()):
            obs = h["obs"]

            # Keep recent observations and one older anchor.
            while len(obs) > 1 and obs[1][0] < cutoff:
                obs.popleft()

            # Remove histories that have been inactive too long.
            if not obs or obs[-1][0] < stale_before:
                self.history.pop(uid, None)
                self.pending.pop(uid, None)


    def _sequence_for(self, focus_uid, ctx):
        """Window sequence: the focus object + all person context tracks."""
        frames = []
        for uid, h in self.history.items():
            if uid != focus_uid and h["cls"] != "person":
                continue   # one focus object at a time; persons are context
            for (t, cx, cy, w, hh) in h["obs"]:
                frames.append({"timestamp": t, "track_id": h["track_id"],
                               "class": h["cls"], "x": cx - w / 2, "y": cy - hh / 2,
                               "width": w, "height": hh,
                               "center_x": cx, "center_y": cy})
        return {"sequence_id": f"live_{focus_uid}", "camera_id": ctx["camera_id"],
                "session_id": "live", "frame_w": ctx["frame_w"],
                "frame_h": ctx["frame_h"], "frames": frames, "label": None,
                "metadata": {"synthetic": False, "origin": "live_window"}}

    TERMINAL = {"object_left_behind", "object_dropped"}
    MOTION_TYPES = {"object_picked_up", "object_moved"}

    def _may_emit(self, uid, etype, ts) -> bool:
        done = self.emitted.setdefault(uid, {})
        if etype in done:                     # same type once per track
            return False
        if done and ts - max(done.values()) < self.TYPE_GAP_S:
            return False
        # once a track reached a terminal resting state, only renewed MOTION
        # can justify another model event (a parked bag near a passing crowd
        # must not keep generating 'dropped'/'stationary' classifications)
        if (self.TERMINAL & done.keys()) and etype not in self.MOTION_TYPES:
            return False
        if etype in self.MOTION_TYPES and not self._moved_recently(uid, ts):
            return False
        return True

    SETTLE_S = 8.0           # object must be at rest this long before a
                             # terminal classification may be committed
    ABSENT_S = 4.0           # ...and the person either clearly gone this long

    def _episode_complete(self, uid, ts) -> bool:
        """A left-behind/dropped episode is decidable once the object has
        settled AND the person context has resolved (departed, or stayed
        throughout the settled period)."""
        import math
        h = self.history.get(uid)
        if not h or len(h["obs"]) < 2:
            return False
        obs = list(h["obs"])
        # last time the object genuinely moved (>4px between samples)
        t_stop = obs[0][0]
        for a, b in zip(obs, obs[1:]):
            if math.hypot(b[1] - a[1], b[2] - a[2]) > 4.0:
                t_stop = b[0]
        settled = ts - t_stop
        if settled < self.SETTLE_S:
            return False
        person_obs = [(o[0], o[1], o[2]) for hh in self.history.values()
                      if hh["cls"] == "person" for o in hh["obs"]]
        if not person_obs:
            return True                        # nobody around: resolved
        absent_for = ts - max(o[0] for o in person_obs)
        if absent_for >= self.ABSENT_S:
            return True                        # person departed: resolved
        # person still visible: the episode is resolved only when their
        # near/far state relative to the resting object has been STABLE over
        # the last ABSENT_S seconds — a mid-departure person flips near->far
        # and must not trigger a premature commitment either way
        ox, oy = obs[-1][1], obs[-1][2]
        recent = [(t, math.hypot(px - ox, py - oy) < 150)
                  for t, px, py in person_obs if t >= ts - self.ABSENT_S]
        if not recent:
            return True                        # only stale person obs: treat as gone
        states = {near for _, near in recent}
        return len(states) == 1                # all-near (stayed) or all-far (left)

    def _moved_recently(self, uid, ts, lookback: float = 10.0) -> bool:
        obs = self.history.get(uid, {}).get("obs")
        if not obs or len(obs) < 2:
            return False
        import math
        recent = [o for o in obs if o[0] >= ts - lookback]
        if len(recent) < 2:
            return False
        path = sum(math.hypot(b[1] - a[1], b[2] - a[2])
                   for a, b in zip(recent, recent[1:]))
        return path > 20.0    # pixels of genuine recent motion

    # ----------------------------------------------------------- evaluate --
    def evaluate(self, tracks, newly_lost, ts, ctx):
        if not self.enabled:
            return []
        self._record([t for t in tracks if t.status in ("CONFIRMED", "MISSING")], ts)
        self._record_lost(newly_lost, ts)
        self._prune_history(ts)
        if ts - self.last_eval < self.EVAL_EVERY_S:
            return []
        self.last_eval = ts

        events = []
        for uid, h in list(self.history.items()):
            if h["cls"] == "person" or len(h["obs"]) < self.MIN_OBS:
                continue
            span = h["obs"][-1][0] - h["obs"][0][0]
            if span < self.MIN_WINDOW_S:
                continue
            seq = self._sequence_for(uid, ctx)
            try:
                pred = self.model.classify(seq)
            except Exception:
                continue    # inference failure must never break the engine
            etype = EMIT.get(pred["event_type"])
            if etype is None or pred["below_threshold"]:
                continue    # UNKNOWN / non-model class / low confidence
            # terminal classes (left_behind/dropped) differ ONLY in what the
            # person does AFTER the object stops — committing early on a
            # prefix window is guesswork. The rule decides WHEN the episode
            # is complete; the model decides WHAT it was. The verdict must
            # also persist across 2 consecutive completed evaluations.
            if etype in self.TERMINAL:
                if not self._episode_complete(uid, ts):
                    self.pending.pop(uid, None)
                    continue
                prev, n = self.pending.get(uid, (None, 0))
                n = n + 1 if prev == etype else 1
                self.pending[uid] = (etype, n)
                if n < 2:
                    continue
            if not self._may_emit(uid, etype, ts):
                continue
            self.emitted[uid][etype] = ts

            last = h["obs"][-1]
            bbox = [last[1] - last[3] / 2, last[2] - last[4] / 2, last[3], last[4]]
            bbox = [int(v) for v in bbox]
            events.append({
                "event_id": ulid(ts),
                "event_type": etype,
                "object": {"class": h["cls"], "attributes": {}},
                "track_id": uid,
                "timestamp": ts,
                "time_range": {"start": h["obs"][0][0], "end": ts},
                "location": {
                    "camera_id": ctx["camera_id"],
                    "bbox": bbox,
                    "position_hint": position_hint(bbox, ctx["frame_w"], ctx["frame_h"]),
                },
                "confidence": pred["confidence"],
                "metadata": {
                    "engine_rule": self.name,
                    "source": "echo_event_model",
                    "model": pred["model"], "model_version": pred["model_version"],
                    "model_confidence": pred["confidence"],
                    "model_class": pred["event_type"],
                    "window_s": round(span, 1),
                    "context_track_ids": pred["track_ids"],
                    "schema_version": 1,
                },
                "_evidence_ts": [last[0]],
            })
        return events
