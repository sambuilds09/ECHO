"""Tests for Detection & Media Manager:
- Auth enforcement (401) on mutating endpoints
- Metadata-based origin classification (test/simulated vs real camera)
- Gallery search & filtering
- Individual detection deletion (Event + Observation + VectorStore + Graph + Replay)
- Bulk delete detections
- Shared image reference protection & safe path validation
- Clear testing detections & clear test-generated media without touching real camera data
- Preservation of cameras, credentials, zones, baselines, and unrelated records
"""
import base64
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_tmp = tempfile.mkdtemp(prefix="echo_mmtest_")
os.environ["ECHO_DATA_DIR"] = _tmp
os.environ["ECHO_DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import EVIDENCE_DIR, SNAPSHOT_DIR
from app.db import SessionLocal
from app.models import Camera, Event, Evidence, GraphNode, Observation, Zone
from app.main import app
from app.services import media_manager_service
from app.services.vector_store import get_vector_store

client = TestClient(app, raise_server_exceptions=False)
KEY = {"X-Echo-Key": "dev-key"}
NOW = time.time() - 1000.0


def _jpeg_bytes(color=(30, 80, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format="JPEG")
    return buf.getvalue()


def _jpeg_b64(color=(30, 80, 160)) -> str:
    return base64.b64encode(_jpeg_bytes(color)).decode("ascii")


def _ingest_event(eid, cam_id, cls, ts, track, meta=None):
    ev = {
        "event_id": eid,
        "event_type": "object_appeared",
        "object": {"class": cls, "attributes": {}},
        "track_id": track,
        "timestamp": ts,
        "time_range": None,
        "location": {"camera_id": cam_id, "bbox": [10, 10, 40, 30], "position_hint": "center"},
        "confidence": 0.9,
        "metadata": {"hit_count": 10, "schema_version": 1, **(meta or {})},
    }
    r = client.post(
        "/api/ingest/event",
        data={"event": json.dumps(ev)},
        files=[("evidence", ("frame.jpg", _jpeg_bytes(), "image/jpeg"))],
        headers=KEY,
    )
    assert r.status_code == 201, r.text


@pytest.fixture(scope="module")
def seeded():
    # 1. Real camera with credentials + zone
    assert client.post("/api/cameras", json={
        "camera_id": "cam_real",
        "name": "Front Door Real",
        "stream_url": "rtsp://admin:KeepMeSafe@10.0.0.5/live",
        "mode": "model",
    }, headers=KEY).status_code == 200
    assert client.post("/api/protection/zones", json={
        "camera_id": "cam_real", "name": "entryway", "bbox": [0, 0, 300, 300],
    }).status_code == 201

    # 2. Demo/test camera
    assert client.post("/api/cameras", json={
        "camera_id": "cam_sim",
        "name": "Sim Lab",
        "mode": "demo",
    }, headers=KEY).status_code == 200

    # Real camera events (chronological chain E_R1 -> E_R2 -> E_R3)
    _ingest_event("EVT_REAL_1", "cam_real", "laptop", NOW + 10, "cam_real:r1:1",
                  meta={"engine_rule": "appear_v1"})
    _ingest_event("EVT_REAL_2", "cam_real", "backpack", NOW + 20, "cam_real:r1:2",
                  meta={"engine_rule": "appear_v1"})
    _ingest_event("EVT_REAL_3", "cam_real", "bottle", NOW + 30, "cam_real:r1:3",
                  meta={"engine_rule": "appear_v1"})

    # Test/simulated events (on demo camera AND explicitly synthetic on real camera)
    _ingest_event("EVT_SIM_1", "cam_sim", "chair", NOW + 40, "cam_sim:r1:1",
                  meta={"engine_rule": "appear_v1"})
    _ingest_event("EVT_TEST_2", "cam_real", "book", NOW + 50, "cam_real:r1:4",
                  meta={"engine_rule": "test", "synthetic": True})

    # Real camera observation
    r_real_obs = client.post("/api/memory/observations/ingest", json={
        "camera_id": "cam_real",
        "ts": NOW + 60,
        "source": "camera_snapshot",
        "zone_name": "entryway",
        "objects": [{"object_class": "laptop", "color": "black", "bbox": [10, 10, 50, 40], "confidence": 0.92}],
        "snapshot_b64": _jpeg_b64((20, 20, 25)),
    })
    assert r_real_obs.status_code == 201

    # Test/simulation observations
    r_sim_obs1 = client.post("/api/memory/observations/ingest", json={
        "camera_id": "cam_sim",
        "ts": NOW + 70,
        "source": "simulation",
        "objects": [{"object_class": "backpack", "color": "red", "bbox": [40, 40, 40, 50], "confidence": 0.88}],
        "snapshot_b64": _jpeg_b64((200, 40, 40)),
    })
    assert r_sim_obs1.status_code == 201

    r_sim_obs2 = client.post("/api/memory/observations/ingest", json={
        "camera_id": "cam_sim",
        "ts": NOW + 80,
        "source": "simulation",
        "objects": [{"object_class": "bottle", "color": "blue", "bbox": [90, 40, 20, 45], "confidence": 0.85}],
        "snapshot_b64": _jpeg_b64((40, 90, 200)),
    })
    assert r_sim_obs2.status_code == 201

    # Baseline sharing r_sim_obs1's snapshot (tests shared snapshot protection!)
    r_bl = client.post("/api/memory/baselines/learn", json={
        "camera_id": "cam_sim",
        "name": "Sim Baseline",
        "observation_id": r_sim_obs1.json()["observation"]["observation_id"],
    })
    assert r_bl.status_code == 201

    return {
        "real_obs": r_real_obs.json()["observation"],
        "sim_obs1": r_sim_obs1.json()["observation"],
        "sim_obs2": r_sim_obs2.json()["observation"],
        "sim_baseline": r_bl.json(),
    }


def test_auth_required_on_delete_endpoints():
    assert client.delete("/api/media/detections/event/EVT_REAL_1").status_code == 401
    assert client.post("/api/media/detections/bulk-delete",
                       json={"items": [{"kind": "event", "detection_id": "EVT_REAL_1"}]}).status_code == 401
    assert client.post("/api/media/images/delete", json={"media_ids": ["x"]}).status_code == 401
    assert client.post("/api/media/clear/testing-detections", json={}).status_code == 401
    assert client.post("/api/media/clear/test-media", json={}).status_code == 401


def test_gallery_search_filter_and_metadata_origin(seeded):
    g_all = client.get("/api/media/gallery").json()
    by_id = {d["detection_id"]: d for d in g_all["detections"]}
    assert by_id["EVT_REAL_1"]["origin_category"] == "real_camera"
    assert by_id["EVT_SIM_1"]["origin_category"] == "test_or_simulated"
    assert by_id["EVT_TEST_2"]["origin_category"] == "test_or_simulated"
    assert by_id[seeded["real_obs"]["observation_id"]]["origin_category"] == "real_camera"
    assert by_id[seeded["sim_obs1"]["observation_id"]]["origin_category"] == "test_or_simulated"

    # Filter by query & origin
    g_search = client.get("/api/media/gallery", params={"q": "backpack", "origin": "real_camera"}).json()
    assert [d["detection_id"] for d in g_search["detections"]] == ["EVT_REAL_2"]

    # Shared snapshot flagged on sim_obs1's image
    shared_img = next(
        im for im in g_all["images"]
        if im["file_path"] == seeded["sim_obs1"]["snapshot_path"]
    )
    assert shared_img["is_shared"] is True
    assert shared_img["ref_count"] >= 2


def test_safe_path_validation_rejects_traversal():
    assert media_manager_service.resolve_safe_path(SNAPSHOT_DIR, "../echo.db") is None
    assert media_manager_service.resolve_safe_path(SNAPSHOT_DIR, "../../README.md") is None
    assert media_manager_service.resolve_safe_path(EVIDENCE_DIR, str(Path(_tmp) / "test.db")) is None
    res = client.post("/api/media/images/delete", json={
        "media_ids": ["file:snapshot:../test.db", "file:evidence:../../etc/passwd"],
    }, headers=KEY)
    assert res.status_code == 200
    body = res.json()
    assert body["deleted_files"] == []
    assert len(body["invalid_or_missing"]) == 2
    assert (Path(_tmp) / "test.db").exists()


def test_individual_delete_event_cleans_graph_vectors_and_unshared_file(seeded):
    # Locate EVT_REAL_2's evidence path before deleting
    ev_detail = client.get("/api/events/EVT_REAL_2").json()
    ev_rel = ev_detail["evidence"][0]["url"].replace("/evidence/", "")
    assert (EVIDENCE_DIR / ev_rel).exists()
    vec_count_before = get_vector_store().count()

    r = client.delete("/api/media/detections/event/EVT_REAL_2", headers=KEY)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "deleted"
    assert f"evidence:{ev_rel}" in body["deleted_files"]

    # Event & file removed, vector count decremented
    assert client.get("/api/events/EVT_REAL_2").status_code == 404
    assert not (EVIDENCE_DIR / ev_rel).exists()
    assert get_vector_store().count() == vec_count_before - 1

    # Graph node removed and neighbor chain EVT_REAL_1 -> EVT_REAL_3 bridged
    g = client.get("/api/graph", params={"camera_id": "cam_real"}).json()
    node_ids = {n["node_id"] for n in g["nodes"]}
    assert "event:EVT_REAL_2" not in node_ids
    assert {"event:EVT_REAL_1", "event:EVT_REAL_3"} <= node_ids
    assert any(
        e["src"] == "event:EVT_REAL_1" and e["dst"] == "event:EVT_REAL_3" and e["relation"] == "BEFORE"
        for e in g["edges"]
    )
    # Unrelated real events still intact
    assert client.get("/api/events/EVT_REAL_1").status_code == 200
    assert client.get("/api/events/EVT_REAL_3").status_code == 200


def test_shared_snapshot_preserved_when_deleting_one_observation(seeded):
    sim1_id = seeded["sim_obs1"]["observation_id"]
    sim1_path = seeded["sim_obs1"]["snapshot_path"]
    assert (SNAPSHOT_DIR / sim1_path).exists()

    # Trying to delete the shared image directly must preserve physical file
    r_img = client.post("/api/media/images/delete", json={
        "media_ids": [f"file:snapshot:{sim1_path}"],
    }, headers=KEY)
    assert r_img.status_code == 200
    assert r_img.json()["deleted_files"] == []
    assert len(r_img.json()["preserved_shared"]) == 1
    assert (SNAPSHOT_DIR / sim1_path).exists()

    # Deleting sim_obs1 deletes the Observation and nulls Baseline.observation_id,
    # while preserving the physical snapshot file because Baseline still references it!
    r_del = client.delete(f"/api/media/detections/observation/{sim1_id}", headers=KEY)
    assert r_del.status_code == 200
    assert f"snapshot:{sim1_path}" in r_del.json()["preserved_shared_files"]
    assert (SNAPSHOT_DIR / sim1_path).exists()

    bl = client.get(f"/api/memory/baselines/{seeded['sim_baseline']['baseline_id']}").json()
    assert bl["observation_id"] is None
    assert bl["snapshot_url"] == f"/snapshots/{sim1_path}"


def test_bulk_delete_and_unshared_image_delete(seeded):
    # Create two standalone events sharing one evidence file path and one unshared observation
    db = SessionLocal()
    try:
        shared_rel = "2026-12-04/shared_test.jpg"
        (EVIDENCE_DIR / "2026-12-04").mkdir(parents=True, exist_ok=True)
        (EVIDENCE_DIR / shared_rel).write_bytes(_jpeg_bytes((100, 100, 100)))

        for eid in ("EVT_SH_1", "EVT_SH_2"):
            ev = Event(
                event_id=eid, event_type="object_appeared", object_class="chair",
                camera_id="cam_sim", ts=NOW + 200, confidence=0.8,
                description=f"Shared test {eid}", meta={"engine_rule": "test", "synthetic": True},
            )
            ev.evidence.append(Evidence(kind="frame", file_path=shared_rel, mime_type="image/jpeg"))
            db.add(ev)
        db.commit()
    finally:
        db.close()

    # Delete EVT_SH_1 only -> shared_test.jpg MUST remain because EVT_SH_2 shares it
    r1 = client.delete("/api/media/detections/event/EVT_SH_1", headers=KEY).json()
    assert f"evidence:{shared_rel}" in r1["preserved_shared_files"]
    assert (EVIDENCE_DIR / shared_rel).exists()

    # Bulk delete EVT_SH_2 + sim_obs2 -> both unshared files now safely removed
    sim2_id = seeded["sim_obs2"]["observation_id"]
    sim2_path = seeded["sim_obs2"]["snapshot_path"]
    r_bulk = client.post("/api/media/detections/bulk-delete", json={
        "items": [
            {"kind": "event", "detection_id": "EVT_SH_2"},
            {"kind": "observation", "detection_id": sim2_id},
        ],
    }, headers=KEY).json()
    assert r_bulk["deleted_count"] == 2
    assert not (EVIDENCE_DIR / shared_rel).exists()
    assert not (SNAPSHOT_DIR / sim2_path).exists()


def test_clear_testing_preserves_real_camera_cameras_zones_and_credentials(seeded):
    # Add an unreferenced orphan file and a test-only observation to test clear_test_media
    r_extra = client.post("/api/memory/observations/ingest", json={
        "camera_id": "cam_sim",
        "ts": NOW + 300,
        "source": "simulation",
        "objects": [{"object_class": "book", "bbox": [10, 10, 20, 20], "confidence": 0.8}],
        "snapshot_b64": _jpeg_b64((90, 90, 90)),
    })
    assert r_extra.status_code == 201
    extra_path = r_extra.json()["observation"]["snapshot_path"]

    # Clear test-generated media -> removes extra_path, keeps real_obs snapshot & baseline-shared snapshot
    r_cm = client.post("/api/media/clear/test-media", json={}, headers=KEY).json()
    assert f"snapshot:{extra_path}" in r_cm["deleted_files"]
    assert not (SNAPSHOT_DIR / extra_path).exists()
    assert (SNAPSHOT_DIR / seeded["real_obs"]["snapshot_path"]).exists()

    # Clear testing detections -> removes EVT_SIM_1, EVT_TEST_2, and extra test observation
    r_ct = client.post("/api/media/clear/testing-detections", json={}, headers=KEY).json()
    assert r_ct["deleted_count"] >= 3

    # Verify real camera events & observations are UNTOUCHED
    assert client.get("/api/events/EVT_REAL_1").status_code == 200
    assert client.get("/api/events/EVT_REAL_3").status_code == 200
    g = client.get("/api/media/gallery").json()
    det_ids = {d["detection_id"] for d in g["detections"]}
    assert "EVT_REAL_1" in det_ids
    assert "EVT_REAL_3" in det_ids
    assert seeded["real_obs"]["observation_id"] in det_ids
    assert "EVT_SIM_1" not in det_ids
    assert "EVT_TEST_2" not in det_ids

    # Verify camera configurations, masked credentials, and zones are preserved
    cams = {c["camera_id"]: c for c in client.get("/api/cameras").json()}
    assert "cam_real" in cams and "cam_sim" in cams
    assert "***:***@" in cams["cam_real"]["configured_stream_url"]
    db = SessionLocal()
    try:
        assert db.get(Camera, "cam_real").stream_url == "rtsp://admin:KeepMeSafe@10.0.0.5/live"
        assert len(db.query(Zone).filter(Zone.camera_id == "cam_real").all()) == 1
    finally:
        db.close()
