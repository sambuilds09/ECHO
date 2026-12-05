"""Phase 17 tests: live frame ingest, camera telemetry, MJPEG stream,
heartbeat/disconnect reporting."""
import io
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_tmp = tempfile.mkdtemp(prefix="echo_live_")
os.environ.setdefault("ECHO_DATA_DIR", _tmp)
os.environ.setdefault("ECHO_DATABASE_URL", f"sqlite:///{_tmp}/test.db")

import json

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import live_registry

client = TestClient(app)
KEY = {"X-Echo-Key": "dev-key"}


def _jpeg(color=(10, 200, 10)) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (80, 60), color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def register_cam():
    client.post("/api/cameras", json={"camera_id": "cam_live", "name": "Live Test",
                                      "mode": "model"}, headers=KEY)
    yield


def test_frame_ingest_and_live_telemetry():
    meta = {"mode": "MODEL", "status": "connected", "measured_fps": 4.5,
            "resolution": "1280x720",
            "detections": [{"track_id": 7, "class": "person", "confidence": 0.91}],
            "object_counts": {"person": 1}}
    r = client.post("/api/ingest/snapshot",
                    data={"camera_id": "cam_live", "ts": 123.0,
                          "meta": json.dumps(meta)},
                    files={"file": ("f.jpg", _jpeg(), "image/jpeg")}, headers=KEY)
    assert r.status_code == 200
    live = client.get("/api/cameras/cam_live/live").json()
    assert live["live"] is True
    assert live["meta"]["measured_fps"] == 4.5
    assert live["meta"]["detections"][0]["class"] == "person"
    cams = {c["camera_id"]: c for c in client.get("/api/cameras").json()}
    assert cams["cam_live"]["live"]["live"] is True
    assert cams["cam_live"]["stream_url"]
    # snapshot now serves the in-memory frame
    snap = client.get("/api/cameras/cam_live/snapshot")
    assert snap.status_code == 200 and snap.headers["content-type"] == "image/jpeg"


def test_heartbeat_reports_disconnect():
    client.post("/api/ingest/heartbeat",
                data={"camera_id": "cam_live",
                      "meta": json.dumps({"status": "reconnecting",
                                          "last_error": "frame read failed"})},
                headers=KEY)
    live = client.get("/api/cameras/cam_live/live").json()
    assert live["live"] is False or live["meta"]["status"] == "reconnecting"
    assert live["meta"]["last_error"] == "frame read failed"


def test_mjpeg_stream_yields_frame():
    client.post("/api/ingest/snapshot",
                data={"camera_id": "cam_live", "ts": 124.0,
                      "meta": json.dumps({"status": "connected"})},
                files={"file": ("f.jpg", _jpeg((200, 10, 10)), "image/jpeg")},
                headers=KEY)
    r = client.get("/api/cameras/cam_live/stream", params={"max_frames": 1})
    assert r.status_code == 200
    assert "multipart/x-mixed-replace" in r.headers["content-type"]
    assert b"--echoframe" in r.content and b"image/jpeg" in r.content


def test_unknown_camera_live_is_graceful():
    live = client.get("/api/cameras/cam_ghost/live").json()
    assert live["live"] is False and live["status"] == "no_signal"


def test_malformed_heartbeat_rejected():
    r = client.post("/api/ingest/heartbeat",
                    data={"camera_id": "cam_live", "meta": "not json"}, headers=KEY)
    assert r.status_code == 422
