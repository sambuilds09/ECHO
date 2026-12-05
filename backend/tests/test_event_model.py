"""Backend integration tests for the trained ECHO Event Model:
adapter loading, classify endpoint, model-derived events flowing through the
EXISTING ingest -> store -> search pipeline with correct provenance, and
regression of the OBSERVED path.
"""
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_tmp = tempfile.mkdtemp(prefix="echo_emtest_")
os.environ.setdefault("ECHO_DATA_DIR", _tmp)
os.environ.setdefault("ECHO_DATABASE_URL", f"sqlite:///{_tmp}/test.db")

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.echo_event_model import get_event_model, model_info

client = TestClient(app, raise_server_exceptions=False)
KEY = {"X-Echo-Key": "dev-key"}
NOW = time.time()
CAM = "cam_em"

MODEL_AVAILABLE = get_event_model() is not None


def _jpeg():
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (25, 25, 30)).save(buf, format="JPEG")
    return buf.getvalue()


def _model_event(eid, etype, cls, ts, conf=0.93):
    """Event exactly as edge/rules/model_events.py emits it."""
    return {
        "event_id": eid, "event_type": etype,
        "object": {"class": cls, "attributes": {}},
        "track_id": f"{CAM}:rt:9", "timestamp": ts,
        "time_range": {"start": ts - 20, "end": ts},
        "location": {"camera_id": CAM, "bbox": [280, 170, 55, 60],
                     "position_hint": "center"},
        "confidence": conf,
        "metadata": {"engine_rule": "echo_event_model_v1",
                     "source": "echo_event_model",
                     "model": "echo_event_model", "model_version": "hgb_v1",
                     "model_confidence": conf, "model_class": etype.upper(),
                     "window_s": 20.0, "schema_version": 1},
    }


@pytest.fixture(scope="module", autouse=True)
def seed():
    r = client.post("/api/cameras", json={"camera_id": CAM, "name": "Entrance Hall",
                                          "mode": "demo"}, headers=KEY)
    assert r.status_code == 200
    ev = _model_event("EVT_EM_LEFTBEHIND", "object_left_behind", "backpack", NOW - 7200)
    r = client.post("/api/ingest/event", data={"event": json.dumps(ev)},
                    files=[("evidence", ("frame.jpg", _jpeg(), "image/jpeg"))],
                    headers=KEY)
    assert r.status_code == 201, r.text
    # a plain deterministic-rule event for the OBSERVED regression
    plain = _model_event("EVT_EM_PLAIN", "object_appeared", "chair", NOW - 9000)
    plain["metadata"] = {"engine_rule": "appear_v1", "schema_version": 1}
    plain["track_id"] = f"{CAM}:rt:3"
    r = client.post("/api/ingest/event", data={"event": json.dumps(plain)},
                    files=[("evidence", ("frame.jpg", _jpeg(), "image/jpeg"))],
                    headers=KEY)
    assert r.status_code == 201, r.text
    yield


# ------------------------------------------------------- adapter loading ----
def test_model_info_endpoint_is_honest():
    info = client.get("/api/model/info").json()
    assert info["available"] == MODEL_AVAILABLE
    if MODEL_AVAILABLE:
        assert info["model"] == "echo_event_model"
        assert 0 < info["threshold"] < 1
        assert "OBJECT_LEFT_BEHIND" in info["classes"]


def test_status_reports_event_model():
    s = client.get("/api/system/status").json()
    assert "event_model" in s
    assert s["event_model"]["available"] == MODEL_AVAILABLE


# ---------------------------------------------------- classify endpoint -----
@pytest.mark.skipif(not MODEL_AVAILABLE, reason="trained artifact not present")
def test_classify_endpoint_runs_real_inference():
    frames = []
    for i in range(30):
        t = i * 0.7
        frames.append({"timestamp": t, "track_id": 2, "class": "suitcase",
                       "x": 300, "y": 180, "width": 60, "height": 70,
                       "center_x": 330, "center_y": 215})
    r = client.post("/api/model/classify", json={"sequence": {
        "sequence_id": "api_test", "camera_id": CAM, "session_id": "s",
        "frame_w": 640, "frame_h": 360, "frames": frames, "label": None,
        "metadata": {"synthetic": True}}})
    assert r.status_code == 200
    out = r.json()
    assert out["provenance"] == "MODEL-DERIVED"
    assert out["event_type"] in ("OBJECT_STATIONARY", "UNKNOWN")  # honest set
    assert out["model"] == "echo_event_model"


# ------------------------------------- search integration + provenance ------
def test_search_finds_model_event_with_model_provenance():
    r = client.post("/api/search", json={"query": "Where was the backpack left in the entrance hall?"})
    body = r.json()
    top = body["results"][0]
    assert top["event_id"] == "EVT_EM_LEFTBEHIND"
    assert top["provenance"] == "MODEL-DERIVED EVENT"       # never plain OBSERVED
    assert body["provenance"] == "MODEL-DERIVED EVENT"
    # classification-framed wording, not observation-framed
    assert "classified by the ECHO Event Model" in body["answer"]
    assert "OBJECT_LEFT_BEHIND" in body["answer"]
    assert top["evidence"], "evidence frame must flow through unchanged"
    assert body["grounded_on"] == ["EVT_EM_LEFTBEHIND"]


def test_observed_provenance_regression():
    r = client.post("/api/search", json={"query": "Where was the chair last seen in the entrance hall?"})
    body = r.json()
    top = body["results"][0]
    assert top["event_id"] == "EVT_EM_PLAIN"
    assert top["provenance"] == "OBSERVED"                  # rules stay OBSERVED
    assert body["provenance"] == "OBSERVED"
    assert "ECHO Event Model" not in body["answer"]


def test_model_events_join_timeline_and_objects():
    evs = client.get(f"/api/events?camera={CAM}").json()
    items = evs if isinstance(evs, list) else evs.get("events", evs.get("items", []))
    types = {e["event_type"] for e in items}
    assert "object_left_behind" in types
    hist = client.get("/api/objects/backpack/history").json()
    hist_items = hist if isinstance(hist, list) else hist.get("events", hist.get("items", []))
    assert any(e.get("event_type") == "object_left_behind" for e in hist_items)
