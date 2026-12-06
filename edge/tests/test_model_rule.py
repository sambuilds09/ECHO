"""Edge integration tests for the trained ECHO Event Model rule.

Drives ModelEventRule with synthetic TrackState objects replaying an
OBJECT_LEFT_BEHIND storyline. Skips model-dependent tests when the trained
artifact is unavailable (the rule must then be a safe no-op — also tested).
"""
import os
import sys
from pathlib import Path
from collections import deque

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import TrackState
from rules.model_events import ModelEventRule, _load_model

CTX = {"camera_id": "cam_t", "frame_w": 640, "frame_h": 360, "conf_event": 0.55}

MODEL_AVAILABLE = _load_model() is not None


def _track(tid, cls, bbox):
    tr = TrackState(track_id=tid, camera_id="cam_t", run_id="rt", cls=cls,
                    first_seen=0.0, last_seen=0.0, status="CONFIRMED")
    tr.last_bbox = bbox
    return tr


def _replay_left_behind(rule):
    """Person + backpack walk in together, stop, person leaves, bag stays."""
    person = _track(1, "person", (20, 120, 46, 120))
    bag = _track(2, "backpack", (34, 170, 55, 60))
    events = []
    t = 0.0
    while t <= 30.0:
        if t < 8:                                     # co-moving inward
            px = 20 + (300 - 20) * t / 8
        elif t < 12:                                  # paused together
            px = 300
        else:                                         # person exits right
            px = min(635, 300 + (635 - 300) * (t - 12) / 6)
        person.last_bbox = (int(px) - 23, 120, 46, 120)
        bx = 20 + (300 - 20) * min(1.0, t / 8) + 14
        bag.last_bbox = (int(bx) - 27, 170, 55, 60)
        tracks = [bag] if t > 18 else [person, bag]   # person track gone
        events += rule.evaluate(tracks, [], t, CTX)
        t += 0.5
    return events


@pytest.mark.skipif(not MODEL_AVAILABLE, reason="trained artifact not present")
def test_model_rule_emits_left_behind_with_provenance():
    rule = ModelEventRule({})
    assert rule.enabled
    events = _replay_left_behind(rule)
    types = [e["event_type"] for e in events]
    assert "object_left_behind" in types, f"got {types}"
    ev = next(e for e in events if e["event_type"] == "object_left_behind")
    md = ev["metadata"]
    assert md["source"] == "echo_event_model"          # provenance marker
    assert md["engine_rule"] == "echo_event_model_v1"
    assert 0.6 <= ev["confidence"] <= 1.0
    assert ev["object"]["class"] == "backpack"
    assert ev["track_id"].startswith("cam_t:")          # camera-local uid
    assert ev["location"]["bbox"] and ev["_evidence_ts"]


@pytest.mark.skipif(not MODEL_AVAILABLE, reason="trained artifact not present")
def test_model_rule_deduplicates_per_track():
    rule = ModelEventRule({})
    events = _replay_left_behind(rule)
    lb = [e for e in events if e["event_type"] == "object_left_behind"]
    assert len(lb) == 1                                 # emitted exactly once


def test_rule_is_safe_noop_when_disabled(monkeypatch):
    monkeypatch.setenv("ECHO_EVENT_MODEL", "0")
    rule = ModelEventRule({})
    assert rule.enabled is False
    tr = _track(2, "backpack", (100, 100, 55, 60))
    assert rule.evaluate([tr], [], 10.0, CTX) == []     # engine runs rules-only


def test_engine_integrates_model_rule_without_breaking():
    """EventEngine must construct fine with or without the model artifact."""
    from event_engine import EventEngine

    class NoopRing:
        def evidence_jpegs(self, event):
            return []
        def clip(self, event):
            return None
        def nearest(self, ts):
            return None

    class NoopUplink:
        sent = []
        def send(self, event, evidence):
            self.sent.append(event)

    eng = EventEngine("cam_t", {}, NoopRing(), NoopUplink())
    assert len(eng.rules) >= 3                          # deterministic rules intact
    if MODEL_AVAILABLE:
        assert eng.model_rule is not None
    eng.on_frame([], [], 0.0)                           # no crash on empty frame


def test_missing_track_does_not_create_fake_observations(monkeypatch):
    monkeypatch.setenv("ECHO_EVENT_MODEL", "0")
    rule = ModelEventRule({})

    tr = _track(2, "backpack", (100, 100, 55, 60))

    # Genuine observation
    rule._record([tr], 1.0)
    uid = tr.uid
    assert len(rule.history[uid]["obs"]) == 1

    # Tracker says the object is missing.
    tr.status = "MISSING"
    rule._record([tr], 2.0)

    # The old bounding box must not be recorded as a fresh detection.
    assert len(rule.history[uid]["obs"]) == 1

    # Object is detected again.
    tr.status = "CONFIRMED"
    rule._record([tr], 3.0)

    assert len(rule.history[uid]["obs"]) == 2
    assert rule.history[uid]["obs"][-1][0] == 3.0


def test_history_pruning_keeps_recent_window_and_anchor(monkeypatch):
    monkeypatch.setenv("ECHO_EVENT_MODEL", "0")
    rule = ModelEventRule({})

    tr = _track(2, "backpack", (100, 100, 55, 60))
    rule.history[tr.uid] = {
        "cls": "backpack",
        "track_id": tr.track_id,
        "obs": deque([
            (1.0, 100, 100, 55, 60),
            (10.0, 110, 100, 55, 60),
            (20.0, 120, 100, 55, 60),
            (30.0, 130, 100, 55, 60),
        ])
    }

    rule._prune_history(40.0)

    timestamps = [o[0] for o in rule.history[tr.uid]["obs"]]
    assert timestamps == [10.0, 20.0, 30.0]


def test_stale_history_cleanup_also_clears_pending(monkeypatch):
    monkeypatch.setenv("ECHO_EVENT_MODEL", "0")
    rule = ModelEventRule({})

    tr = _track(2, "backpack", (100, 100, 55, 60))
    rule.history[tr.uid] = {
        "cls": "backpack",
        "track_id": tr.track_id,
        "obs": deque([(1.0, 100, 100, 55, 60)])
    }
    rule.pending[tr.uid] = ("object_left_behind", 1)

    rule._prune_history(70.0)

    assert tr.uid not in rule.history
    assert tr.uid not in rule.pending
def test_lost_track_metadata_is_recorded(monkeypatch):
    monkeypatch.setenv("ECHO_EVENT_MODEL", "0")
    rule = ModelEventRule({})

    tr = _track(99, "backpack", (100, 120, 50, 60))
    tr.last_seen = 12.0
    tr.last_bbox = (100, 120, 50, 60)

    rule._record([tr], 12.0)
    rule._record_lost([tr], 15.0)

    lost = rule.lost_tracks[tr.uid]

    assert lost["class"] == "backpack"
    assert lost["track_id"] == tr.track_id
    assert lost["last_seen"] == 12.0
    assert lost["lost_at"] == 15.0
    assert lost["last_observation"] is not None
    assert lost["last_bbox"] == (100, 120, 50, 60)
