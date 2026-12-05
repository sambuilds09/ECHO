"""Unit tests for the edge pipeline: track state machine + event rules
(Phase 13.1 / 13.2 — DT-6, EV-1, EV-2, EV-4). No camera needed: synthetic
detections drive the real code."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import Detection
from track_manager import TrackManager
from rules.appear import AppearRule
from rules.last_seen import LastSeenRule
from rules.crowd import CrowdRule

CTX = {"camera_id": "cam_t", "frame_w": 640, "frame_h": 360, "conf_event": 0.55}
CFG = {"crowd_n": 4, "crowd_sustain_s": 10.0}


def det(cls="laptop", conf=0.8, x=100, y=100):
    return Detection(cls=cls, conf=conf, bbox=(x, y, 60, 40))


def make_tm(**kw):
    return TrackManager("cam_t", "rtest", min_hits=5, conf_event=0.55,
                        lost_timeout=30.0, **kw)


# ---------------------------------------------------------------- lifecycle
def test_track_confirms_after_min_hits():
    tm = make_tm()
    for i in range(4):
        tm.update([(1, det())], ts=i)
    assert tm.tracks[1].status == "TENTATIVE"
    tm.update([(1, det())], ts=4)
    assert tm.tracks[1].status == "CONFIRMED"


def test_ev1_appear_then_last_seen():
    tm = make_tm()
    appear, lost_rule = AppearRule(CFG), LastSeenRule(CFG)
    events = []
    for i in range(10):                      # object visible 10 s
        newly_lost = tm.update([(1, det())], ts=float(i))
        events += appear.evaluate(tm.active_eventworthy(), newly_lost, float(i), CTX)
    assert [e["event_type"] for e in events] == ["object_appeared"]
    # object removed; track goes MISSING then LOST after lost_timeout
    for t in range(10, 45):
        newly_lost = tm.update([], ts=float(t))
        events += lost_rule.evaluate(tm.active_eventworthy(), newly_lost, float(t), CTX)
    types = [e["event_type"] for e in events]
    assert types == ["object_appeared", "object_last_seen"]
    ls = events[-1]
    assert ls["timestamp"] == 9.0            # last matched detection time
    assert ls["object"]["class"] == "laptop"


def test_dt6_confidence_gate_blocks_low_conf_tracks():
    tm = make_tm()
    lost_rule = LastSeenRule(CFG)
    for i in range(10):
        tm.update([(1, det(conf=0.4))], ts=float(i))   # never reaches conf_event
    events = []
    for t in range(10, 45):
        newly_lost = tm.update([], ts=float(t))
        events += lost_rule.evaluate([], newly_lost, float(t), CTX)
    assert events == []                       # gate held


def test_ev2_flap_suppression():
    """Track flickering at frame edge: brief dropouts shorter than lost_timeout
    must not produce last_seen events."""
    tm = make_tm()
    lost_rule = LastSeenRule(CFG)
    events = []
    t = 0.0
    for cycle in range(5):                    # visible 5 s, gone 10 s, repeat
        for _ in range(5):
            nl = tm.update([(1, det())], t); t += 1
            events += lost_rule.evaluate([], nl, t, CTX)
        for _ in range(10):
            nl = tm.update([], t); t += 1
            events += lost_rule.evaluate([], nl, t, CTX)
    assert events == []                       # gaps < 30 s: same track survives
    assert tm.tracks[1].status in ("CONFIRMED", "MISSING")


def test_ev4_crowd_hysteresis():
    crowd = CrowdRule(CFG)

    class T:                                   # minimal track stub
        def __init__(self, i):
            self.cls, self.status, self.track_id = "person", "CONFIRMED", i

    events = []
    # 5 people for 15 s -> one crowd_formed
    for t in range(15):
        events += crowd.evaluate([T(i) for i in range(5)], [], float(t), CTX)
    # oscillate around threshold (4..3..4..) briefly -> no dispersal
    for t in range(15, 23):
        n = 4 if t % 2 else 3
        events += crowd.evaluate([T(i) for i in range(n)], [], float(t), CTX)
    # everyone leaves for 15 s -> one crowd_dispersed
    for t in range(23, 38):
        events += crowd.evaluate([], [], float(t), CTX)
    types = [e["event_type"] for e in events]
    assert types == ["crowd_formed", "crowd_dispersed"]
    assert events[0]["metadata"]["person_count"] == 5


def test_sim_detector_supports_desk_objects_and_colors():
    from detector import SimObject, SimulatedDetector
    from event_engine import dominant_color

    objs = [
        SimObject(1, "backpack", 0, 10, [(0, 100, 150)], color=(190, 45, 45)),
        SimObject(2, "bottle", 0, 10, [(0, 220, 150)], color=(45, 95, 195)),
        SimObject(3, "book", 0, 10, [(0, 320, 160)], color=(220, 205, 165)),
        SimObject(4, "laptop", 0, 10, [(0, 450, 150)], color=(25, 25, 30)),
    ]
    det = SimulatedDetector("DESK CAM", (80, 90, 100), objs, duration=5.0, step=5.0)
    ts, frame, dets = next(det.frames())
    by_cls = {d.cls: d for _, d in dets}
    assert set(by_cls.keys()) == {"backpack", "bottle", "book", "laptop"}
    assert dominant_color(frame, by_cls["backpack"].bbox) == "red"
    assert dominant_color(frame, by_cls["bottle"].bbox) == "blue"
    assert dominant_color(frame, by_cls["laptop"].bbox) == "black"
