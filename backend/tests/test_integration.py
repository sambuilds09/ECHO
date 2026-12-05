"""Phase 15 integration tests, including the required projector journey:

    Room 101 (10:00) -> Corridor (10:05) -> Auditorium (10:18)
    "Where was the projector last seen?"  =>  Auditorium, 10:18

Also covers: health/docs, evidence endpoint, event filtering/sorting,
search response contract (confidence field), DEMO-mode status reporting.
"""
import io
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# isolate from real data when run standalone; cooperate when run with test_api
_tmp = tempfile.mkdtemp(prefix="echo_itest_")
os.environ.setdefault("ECHO_DATA_DIR", _tmp)
os.environ.setdefault("ECHO_DATABASE_URL", f"sqlite:///{_tmp}/test.db")

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app, raise_server_exceptions=False)
KEY = {"X-Echo-Key": "dev-key"}

IST = timezone(timedelta(hours=5, minutes=30))
TODAY_10 = datetime.now(IST).replace(hour=10, minute=0, second=0, microsecond=0)
T_ROOM101 = TODAY_10.timestamp()                      # 10:00
T_CORRIDOR = (TODAY_10 + timedelta(minutes=5)).timestamp()   # 10:05
T_AUDI = (TODAY_10 + timedelta(minutes=18)).timestamp()      # 10:18


def _jpeg() -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (30, 30, 50)).save(buf, format="JPEG")
    return buf.getvalue()


def _detect_event(eid, camera_id, ts, track):
    return {
        "event_id": eid, "event_type": "object_appeared",
        "object": {"class": "projector", "attributes": {}},
        "track_id": track, "timestamp": ts, "time_range": None,
        "location": {"camera_id": camera_id, "bbox": [20, 20, 80, 60],
                     "position_hint": "center"},
        "confidence": 0.9,
        "metadata": {"hit_count": 30, "engine_rule": "itest", "schema_version": 1},
    }


@pytest.fixture(scope="module", autouse=True)
def seed_journey():
    for cid, name in [("cam_r101", "Room 101"), ("cam_corr", "Corridor"),
                      ("cam_audi", "Auditorium")]:
        r = client.post("/api/cameras",
                        json={"camera_id": cid, "name": name, "mode": "demo"},
                        headers=KEY)
        assert r.status_code == 200
    journey = [
        ("EVT_PROJ_R101", "cam_r101", T_ROOM101, "cam_r101:ri:1"),
        ("EVT_PROJ_CORR", "cam_corr", T_CORRIDOR, "cam_corr:ri:1"),
        ("EVT_PROJ_AUDI", "cam_audi", T_AUDI, "cam_audi:ri:1"),
    ]
    for eid, cam, ts, track in journey:
        r = client.post("/api/ingest/event",
                        data={"event": json.dumps(_detect_event(eid, cam, ts, track))},
                        files=[("evidence", ("frame.jpg", _jpeg(), "image/jpeg"))],
                        headers=KEY)
        assert r.status_code == 201, r.text
    yield


# ------------------------------------------------------------ API health ---
def test_health_docs_and_status():
    assert client.get("/docs").status_code == 200
    s = client.get("/api/system/status").json()
    assert s["db"] == "ok"
    assert s["vector_store"]["status"] == "ok"
    assert s["detector_mode"] == "DEMO"          # all registered cameras are demo
    assert s["demo_mode"] is True


def test_cameras_report_mode_and_counts():
    cams = {c["camera_id"]: c for c in client.get("/api/cameras").json()}
    assert cams["cam_audi"]["mode"] == "demo"
    assert cams["cam_audi"]["event_count"] >= 1
    assert cams["cam_audi"]["last_event_desc"]


# --------------------------------------------------- the core requirement ---
def test_projector_last_seen_is_auditorium_1018():
    r = client.post("/api/search", json={"query": "Where was the projector last seen?"})
    body = r.json()
    top = body["results"][0]
    assert top["event_id"] == "EVT_PROJ_AUDI"            # most recent sighting wins
    assert top["camera"]["name"] == "Auditorium"
    assert abs(top["ts"] - T_AUDI) < 1                   # 10:18
    assert "Auditorium" in body["answer"]
    assert body["grounded_on"] == ["EVT_PROJ_AUDI"]
    assert body["confidence"] == pytest.approx(0.9, abs=0.01)


def test_projector_history_shows_full_journey_in_order():
    evs = client.get("/api/objects/projector/history").json()["events"]
    ids = [e["event_id"] for e in evs if e["event_id"].startswith("EVT_PROJ")]
    assert ids == ["EVT_PROJ_R101", "EVT_PROJ_CORR", "EVT_PROJ_AUDI"]


def test_show_recent_projector_events():
    r = client.post("/api/search", json={"query": "show me the recent events involving a projector"})
    got = {x["event_id"] for x in r.json()["results"]}
    assert {"EVT_PROJ_R101", "EVT_PROJ_CORR", "EVT_PROJ_AUDI"} <= got


# ------------------------------------------------------------- filtering ---
def test_event_filtering_by_object_camera_and_time():
    r = client.get("/api/events", params={
        "object": "projector", "camera": "cam_corr",
        "from": T_ROOM101 + 60, "to": T_AUDI - 60})
    evs = r.json()["events"]
    assert [e["event_id"] for e in evs] == ["EVT_PROJ_CORR"]


def test_events_sorted_newest_first():
    evs = client.get("/api/events", params={"object": "projector"}).json()["events"]
    ts = [e["ts"] for e in evs]
    assert ts == sorted(ts, reverse=True)


# -------------------------------------------------------------- evidence ---
def test_evidence_endpoint_available():
    r = client.get("/api/evidence/EVT_PROJ_AUDI").json()
    assert r["available"] is True
    assert client.get(r["evidence"][0]["url"]).status_code == 200


def test_evidence_endpoint_explicit_when_missing():
    ev = _detect_event("EVT_PROJ_NOEV", "cam_audi", T_AUDI + 7200, "cam_audi:ri:9")
    client.post("/api/ingest/event", data={"event": json.dumps(ev)}, headers=KEY)
    r = client.get("/api/evidence/EVT_PROJ_NOEV").json()
    assert r["available"] is False
    assert "unavailable" in r["note"].lower()
    client.get("/api/evidence/EVT_PROJ_NOEV")  # idempotent
    assert client.get("/api/evidence/DOES_NOT_EXIST").status_code == 404


# ---------------------------------------------------------- error handling --
def test_malformed_search_and_ingest_do_not_crash():
    assert client.post("/api/search", json={}).status_code == 422
    r = client.post("/api/ingest/event", data={"event": "not json"}, headers=KEY)
    assert r.status_code == 422
    r = client.post("/api/search", json={"query": ""})
    assert r.status_code == 200                      # empty query: graceful


def test_unknown_mode_rejected():
    r = client.post("/api/cameras",
                    json={"camera_id": "cam_x", "name": "X", "mode": "banana"},
                    headers=KEY)
    assert r.status_code == 422
