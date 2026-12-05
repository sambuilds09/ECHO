"""Tests for the intelligence layer: trends, comparison, fuzzy memory search,
voice-query integration, what-if simulation, provenance labels, and the
no-hallucination guarantees. All data is seeded through the normal ingest
API — no capability bypasses the shared event pipeline.
"""
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_tmp = tempfile.mkdtemp(prefix="echo_inteltest_")
os.environ.setdefault("ECHO_DATA_DIR", _tmp)
os.environ.setdefault("ECHO_DATABASE_URL", f"sqlite:///{_tmp}/test.db")

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import query_parser

client = TestClient(app, raise_server_exceptions=False)
KEY = {"X-Echo-Key": "dev-key"}
NOW = time.time()
CAM = "cam_intel"


def _jpeg() -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (20, 20, 25)).save(buf, format="JPEG")
    return buf.getvalue()


def _event(eid, etype, cls, ts, track=None, attrs=None, meta=None, conf=0.9):
    return {
        "event_id": eid, "event_type": etype,
        "object": {"class": cls, "attributes": attrs or {}},
        "track_id": track, "timestamp": ts, "time_range": None,
        "location": {"camera_id": CAM, "bbox": [20, 20, 80, 60],
                     "position_hint": "center"},
        "confidence": conf,
        "metadata": {"hit_count": 30, "engine_rule": "inteltest",
                     "schema_version": 1, **(meta or {})},
    }


def _ingest(ev):
    r = client.post("/api/ingest/event", data={"event": json.dumps(ev)},
                    files=[("evidence", ("frame.jpg", _jpeg(), "image/jpeg"))],
                    headers=KEY)
    assert r.status_code == 201, r.text


@pytest.fixture(scope="module", autouse=True)
def seed():
    r = client.post("/api/cameras", json={"camera_id": CAM, "name": "Intel Lab",
                                          "mode": "demo"}, headers=KEY)
    assert r.status_code == 200
    H = 3600
    # growing crowd observations: 2 -> 3 -> 5 people over the last 3 hours
    for i, (dt, n) in enumerate([(3 * H, 2), (2 * H, 3), (1 * H, 5)]):
        _ingest(_event(f"EVT_IT_CROWD{i}", "crowd_formed", "person", NOW - dt,
                       meta={"person_count": n, "peak_count": n}))
    # comparison fodder: chair only in the earlier window, laptop only recently
    _ingest(_event("EVT_IT_CHAIR", "object_appeared", "chair", NOW - 3.5 * H,
                   track=f"{CAM}:ri:50"))
    _ingest(_event("EVT_IT_LAPTOP", "object_appeared", "laptop", NOW - 0.5 * H,
                   track=f"{CAM}:ri:51"))
    # the black backpack someone misplaced (honest colour attribute)
    _ingest(_event("EVT_IT_BAG", "object_last_seen", "backpack", NOW - 0.4 * H,
                   track=f"{CAM}:ri:77", attrs={"dominant_color": "black"},
                   conf=0.82))
    # a backpack with NO recorded colour (hallucination guard target)
    _ingest(_event("EVT_IT_BAG2", "object_appeared", "backpack", NOW - 5 * H,
                   track=f"{CAM}:ri:78", conf=0.75))
    yield


# ------------------------------------------------------------- 1. trends ----
def test_trend_calculation_and_forecast_label():
    r = client.get(f"/api/analytics/trends?camera_id={CAM}&window_hours=6")
    assert r.status_code == 200
    body = r.json()
    kinds = {f["kind"]: f for f in body["findings"]}
    # observed trend: +~1.5 people/hour -> increasing
    assert "crowd_trend" in kinds
    assert kinds["crowd_trend"]["provenance"] == "OBSERVED"
    assert "increasing" in kinds["crowd_trend"]["statement"]
    # forecast exists, is labelled PREDICTED, and says so in plain words
    assert "crowd_forecast" in kinds
    assert kinds["crowd_forecast"]["provenance"] == "PREDICTED"
    assert "forecast" in kinds["crowd_forecast"]["statement"].lower()
    # hotspots are observed aggregations
    assert kinds["hotspots"]["provenance"] == "OBSERVED"


# --------------------------------------------------------- 2. comparison ----
def test_comparison_logic():
    H = 3600
    r = client.post("/api/compare", json={
        "camera_id": CAM,
        "period_a": [NOW - 4 * H, NOW - 2 * H],
        "period_b": [NOW - 2 * H, NOW],
    })
    assert r.status_code == 200
    body = r.json()
    assert body["provenance"] == "OBSERVED"
    changes = {c["object_class"]: c for c in body["changes"]}
    assert changes["chair"]["before"] == 1 and changes["chair"]["now"] == 0
    assert changes["laptop"]["before"] == 0 and changes["laptop"]["now"] == 1
    assert "laptop" in body["new_object_classes"]
    # crowd grew from peak 3 (2h bucket edge: events at -3h excluded) to 5
    assert body["now"]["peak_crowd"] == 5
    assert body["crowd_change"] == body["now"]["peak_crowd"] - body["before"]["peak_crowd"]
    assert "→" in body["summary"] or "->" in body["summary"]


def test_comparison_via_search_intent():
    r = client.post("/api/search", json={"query": "What changed since this morning in Intel Lab?"})
    body = r.json()
    assert body["parsed"]["intent"] == "compare_query"
    assert body["provenance"] == "OBSERVED"
    assert "COMPARISON" in body["answer"]
    assert "comparison" in body


# ------------------------------------------------------- 3. fuzzy memory ----
def test_fuzzy_search_matching():
    r = client.post("/api/search", json={
        "query": "I don't remember where I left my black bag"})
    body = r.json()
    assert body["parsed"]["intent"] == "fuzzy_memory"
    assert "black" in body["parsed"]["colors"]
    assert body["provenance"] == "POSSIBLE MATCH"
    assert body["answer"].startswith("POSSIBLE MATCH")
    assert "%" in body["answer"]                       # confidence shown
    top = body["results"][0]
    assert top["event_id"] == "EVT_IT_BAG"             # the black one wins
    assert top["attribute_note"] == "colour matches ('black')"
    assert 0 < top["match_confidence"] <= 1


def test_fuzzy_never_invents_attributes():
    # ask for a RED bag: ECHO has no red bag; it must not claim one
    r = client.post("/api/search", json={"query": "I misplaced my red bag somewhere"})
    body = r.json()
    assert body["parsed"]["intent"] == "fuzzy_memory"
    notes = {res["event_id"]: res["attribute_note"] for res in body["results"]}
    assert notes.get("EVT_IT_BAG") == "colour differs (observed 'black')"
    assert notes.get("EVT_IT_BAG2") == "colour not recorded for this event"
    assert "colour matches" not in (body["answer"] or "")


# ---------------------------------------------- 4. voice-query integration ---
def test_voice_style_query_equals_typed_query():
    """Voice input arrives as lowercase, punctuation-free transcript text and
    feeds the SAME parser/search path as typed queries."""
    cams = [{"camera_id": CAM, "name": "Intel Lab"}]
    typed = query_parser.parse("Where was the backpack last seen?", cams, NOW)
    spoken = query_parser.parse("where was the backpack last seen", cams, NOW)
    assert typed.intent == spoken.intent == "locate_last"
    assert typed.mapped_classes == spoken.mapped_classes
    r1 = client.post("/api/search", json={"query": "Where was the backpack last seen?"})
    r2 = client.post("/api/search", json={"query": "where was the backpack last seen"})
    assert r1.json()["results"][0]["event_id"] == r2.json()["results"][0]["event_id"]


# ------------------------------------------------------------ 5. what-if ----
def test_what_if_calculation():
    r = client.post("/api/whatif", json={
        "query": "What if another 10 people enter?", "camera_id": CAM})
    body = r.json()
    assert body["understood"] is True
    assert body["current"] == 5                        # peak of last crowd obs
    assert body["estimated"] == 15
    assert body["provenance"] == "SIMULATED"
    assert "SIMULATION" in body["answer"]
    assert "not an observation" in body["answer"]
    # threshold context (4-person crowd rule) is mentioned
    assert any("threshold" in c for c in body["context"])

    r2 = client.post("/api/whatif", json={
        "query": "what if the crowd doubles", "camera_id": CAM})
    assert r2.json()["estimated"] == 10


def test_what_if_via_search_and_honest_fallback():
    r = client.post("/api/search", json={"query": "What if 10 more people enter the hall?"})
    body = r.json()
    assert body["parsed"]["intent"] == "what_if"
    assert body["provenance"] == "SIMULATED"
    assert body["results"] == []                       # a simulation is not evidence
    # unparseable scenario -> honest refusal, still SIMULATED-labelled
    r2 = client.post("/api/whatif", json={"query": "what if gravity reverses"})
    b2 = r2.json()
    assert b2["understood"] is False
    assert "Could not parse" in b2["answer"]


# --------------------------------------------------- 6. provenance labels ----
def test_provenance_labels_on_all_paths():
    obs = client.post("/api/search", json={"query": "Where was the laptop last seen in the intel lab?"}).json()
    assert obs["provenance"] == "OBSERVED"
    assert all(res["provenance"] == "OBSERVED" for res in obs["results"])
    sim = client.post("/api/whatif", json={"query": "what if the crowd doubles"}).json()
    assert sim["provenance"] == "SIMULATED"
    trd = client.get(f"/api/analytics/trends?camera_id={CAM}&window_hours=6").json()
    assert {f["provenance"] for f in trd["findings"]} <= {"OBSERVED", "PREDICTED"}
    fuz = client.post("/api/search", json={"query": "I forgot where my black bag is"}).json()
    assert fuz["provenance"] == "POSSIBLE MATCH"


# ------------------------------------------- 7. track queries + grounding ----
def test_track_query_last_activity():
    r = client.post("/api/search", json={"query": "Show the last activity of track #77"})
    body = r.json()
    assert body["parsed"]["intent"] == "track_query"
    assert body["parsed"]["track_number"] == 77
    assert body["provenance"] == "OBSERVED"
    assert body["results"][0]["event_id"] == "EVT_IT_BAG"
    # honesty: no cross-camera identity claims
    assert "per-camera" in body["answer"]


def test_track_query_unknown_track_is_grounded():
    r = client.post("/api/search", json={"query": "show the last activity of track #9999"})
    body = r.json()
    assert body["results"] == []
    assert "No activity found for track #9999" in body["answer"]
    assert body["grounded_on"] == []


def test_grounded_refusal_still_works():
    # regression: the classic honest-miss path must survive the new routing
    r = client.post("/api/search", json={"query": "Where was the unicorn last seen?"})
    body = r.json()
    assert "no memory of a 'unicorn'" in body["answer"]
    assert body["grounded_on"] == []
