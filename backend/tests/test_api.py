"""Full-pipeline API tests (Phase 13.3 / 13.5): ingest -> storage -> search ->
evidence, against a throwaway data dir. ST-1, ST-2, SS-1, SS-5, EB-1, E2E-1."""
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_tmp = tempfile.mkdtemp(prefix="echo_test_")
os.environ["ECHO_DATA_DIR"] = _tmp
os.environ["ECHO_DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
KEY = {"X-Echo-Key": "dev-key"}
NOW = time.time()


def _jpeg() -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (40, 40, 60)).save(buf, format="JPEG")
    return buf.getvalue()


def _event(eid, etype="object_last_seen", cls="laptop", ts=NOW - 600,
           track="cam_t1:r1:7"):
    return {
        "event_id": eid, "event_type": etype,
        "object": {"class": cls, "attributes": {}},
        "track_id": track, "timestamp": ts,
        "time_range": {"start": ts - 300, "end": ts},
        "location": {"camera_id": "cam_t1", "bbox": [10, 10, 60, 40],
                     "position_hint": "center"},
        "confidence": 0.82,
        "metadata": {"hit_count": 50, "engine_rule": "test", "schema_version": 1},
    }


def _post(ev, with_evidence=True):
    files = [("evidence", ("frame.jpg", _jpeg(), "image/jpeg"))] if with_evidence else []
    return client.post("/api/ingest/event", data={"event": json.dumps(ev)},
                       files=files, headers=KEY)


@pytest.fixture(scope="module", autouse=True)
def seed():
    client.post("/api/cameras", json={"camera_id": "cam_t1", "name": "Test Lab"},
                headers=KEY)
    assert _post(_event("EVT_TEST_LAPTOP")).status_code == 201
    assert _post(_event("EVT_TEST_CROWD", etype="crowd_formed", cls="person",
                        ts=NOW - 3600, track=None)).status_code == 201
    yield


def test_st1_ingest_persists_event_and_evidence():
    r = client.get("/api/events/EVT_TEST_LAPTOP")
    assert r.status_code == 200
    body = r.json()
    assert body["object_class"] == "laptop"
    assert body["description"]                       # describer ran
    assert len(body["evidence"]) == 1
    ev_url = body["evidence"][0]["url"]
    assert client.get(ev_url).status_code == 200     # file actually served


def test_st2_dedup_merges_duplicate():
    dup = _event("EVT_TEST_DUPLICATE")               # same track+type+ts window
    r = _post(dup)
    assert r.json()["status"] == "merged"
    assert client.get("/api/events/EVT_TEST_DUPLICATE").status_code == 404


def test_auth_required_for_ingest():
    r = client.post("/api/ingest/event", data={"event": "{}"})
    assert r.status_code == 401


def test_ss1_search_finds_laptop_with_evidence():
    r = client.post("/api/search", json={"query": "where was the laptop last seen"})
    body = r.json()
    assert body["grounded_on"] == ["EVT_TEST_LAPTOP"]
    top = body["results"][0]
    assert top["event_type"] == "object_last_seen"
    assert len(top["evidence"]) >= 1                 # EB-1: answer carries proof


def test_ss2_synonym_recovers_class():
    r = client.post("/api/search", json={"query": "where is my computer"})
    assert r.json()["results"][0]["object_class"] == "laptop"


def test_ss5_absent_object_honest_answer():
    r = client.post("/api/search", json={"query": "where was the elephant last seen"})
    body = r.json()
    assert body["grounded_on"] == []
    assert "no memory" in body["answer"].lower() or "no matching" in body["answer"].lower()


def test_crowd_query_routed_to_crowd_events():
    r = client.post("/api/search", json={"query": "when did a crowd form"})
    assert r.json()["results"][0]["event_type"] == "crowd_formed"


def test_object_history_chronological():
    r = client.get("/api/objects/laptop/history")
    evs = r.json()["events"]
    assert evs == sorted(evs, key=lambda e: e["ts"])


def test_system_status_counts():
    s = client.get("/api/system/status").json()
    assert s["counts"]["events"] == 2
    assert s["vector_store"]["vectors"] == 2
