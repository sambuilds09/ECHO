import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "edge"))

tmp = tempfile.TemporaryDirectory(prefix="echo_activity_")
import os
os.environ["ECHO_DATA_DIR"] = tmp.name
os.environ["ECHO_DATABASE_URL"] = f"sqlite:///{tmp.name}/activity.db"

from app.db import engine, SessionLocal
from app.main import app
from app.migrations import run_migrations
from app.models import ActivityEvent

KEY = {"X-Echo-Key": "dev-key"}
client = TestClient(app, raise_server_exceptions=False)


@pytest.fixture(scope="module", autouse=True)
def schema():
    run_migrations(engine)
    yield
    engine.dispose()


def test_activity_event_ingestion_persists_interval_and_isolated_track():
    camera_id = "activity_cam"
    session_id = "ACTIVITY_SESSION"
    recording_id = "ACTIVITY_RECORDING"
    start = 1700000000.0

    db = SessionLocal()
    try:
        from app.models import Camera, VideoRecording
        db.add(Camera(camera_id=camera_id, name="Activity Cam", mode="model"))
        db.add(VideoRecording(
            recording_id=recording_id,
            camera_id=camera_id,
            session_id=session_id,
            source_type="live",
            status="recording",
            start_ts=start,
            end_ts=start,
            duration_s=0.0,
            fps=5.0,
        ))
        db.commit()
    finally:
        db.close()

    for i in range(8):
        response = client.post(
            "/api/person-tracking/ingest",
            headers=KEY,
            json={
                "camera_id": camera_id,
                "ts": start + i * 0.2,
                "session_id": session_id,
                "recording_id": recording_id,
                "frame_w": 640,
                "frame_h": 360,
                "visible_person_count": 1,
                "people": [{
                    "person_num": 1,
                    "person_label": "Person #1",
                    "raw_track_id": 10,
                    "bbox": [100, 40, 50, 180],
                    "centroid": [125, 130],
                    "confidence": 0.91,
                    "activity": "standing",
                    "activity_confidence": 0.82,
                    "activity_model_version": "echo-temporal-box-v1",
                }],
            },
        )
        assert response.status_code == 200

    db = SessionLocal()
    try:
        rows = db.query(ActivityEvent).filter(
            ActivityEvent.recording_id == recording_id,
            ActivityEvent.person_label == "Person #1",
        ).all()
        assert len(rows) == 1
        assert rows[0].activity == "standing"
        assert rows[0].confidence == 0.82
        assert rows[0].session_id == session_id
        assert rows[0].video_offset_s is not None
    finally:
        db.close()
