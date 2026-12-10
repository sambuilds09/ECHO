import io
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "edge"))

tmp = tempfile.TemporaryDirectory(prefix="echo_appearance_")
os.environ["ECHO_DATA_DIR"] = tmp.name
os.environ["ECHO_DATABASE_URL"] = f"sqlite:///{tmp.name}/appearance.db"

from app.db import engine, SessionLocal
from app.main import app
from app.migrations import run_migrations
from app.models import Camera, Observation, PersonSessionTrack, PersonTrackPoint, VideoRecording
from app.services import appearance_search_service

KEY = {"X-Echo-Key": "dev-key"}
client = TestClient(app, raise_server_exceptions=False)


@pytest.fixture(scope="module", autouse=True)
def schema():
    run_migrations(engine)
    yield
    engine.dispose()


def _save_snapshot(db, recording_id, session_id, camera_id, ts, persons):
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    for bbox, color in persons:
        x, y, w, h = bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
    rel = f"appearance_test_{recording_id}_{int(ts)}.jpg"
    from app.config import SNAPSHOT_DIR
    path = SNAPSHOT_DIR / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), frame)

    db.add(Observation(
        observation_id=f"OBS_{recording_id}_{int(ts)}",
        camera_id=camera_id,
        session_id=session_id,
        recording_id=recording_id,
        video_offset_s=max(0.0, ts - 1700000000.0),
        ts=ts,
        source="imported_video",
        snapshot_path=rel,
        frame_w=320,
        frame_h=240,
        objects_json=[
            {
                "object_class": "person",
                "label": f"Person #{i + 1}",
                "bbox": bbox,
                "confidence": 0.9,
            }
            for i, (bbox, _color) in enumerate(persons)
        ],
    ))


def test_upload_rejects_invalid_and_unreadable_images():
    bad_type = client.post(
        "/api/appearance/search/upload",
        headers=KEY,
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert bad_type.status_code == 422

    unreadable = client.post(
        "/api/appearance/search/upload",
        headers=KEY,
        files={"file": ("broken.jpg", b"not-a-jpeg", "image/jpeg")},
    )
    assert unreadable.status_code == 422


def test_upload_accepts_a_valid_reference_with_a_detected_person():
    try:
        import ultralytics
    except ImportError:
        pytest.skip("Ultralytics is not installed")
    image_path = Path(ultralytics.__file__).parent / "assets" / "zidane.jpg"
    if not image_path.exists():
        pytest.skip("Bundled Ultralytics test image is unavailable")
    response = client.post(
        "/api/appearance/search/upload",
        headers=KEY,
        files={"file": ("reference.jpg", image_path.read_bytes(), "image/jpeg")},
        data={"limit": "20", "offset": "0"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["reference"]["source"] == "uploaded_image"
    assert body["reference"]["retained"] is False


def test_ranked_torso_appearance_candidates_and_recording_scope():
    db = SessionLocal()
    try:
        cam_id = "appearance_cam"
        sess = "APPEARANCE_SESSION"
        rec = "APPEARANCE_REC"
        db.add(Camera(camera_id=cam_id, name="Appearance Cam", mode="model"))
        db.add(VideoRecording(
            recording_id=rec,
            camera_id=cam_id,
            session_id=sess,
            source_type="imported",
            status="imported",
            start_ts=1700000000.0,
            end_ts=1700000010.0,
            duration_s=10.0,
            fps=5.0,
            file_path="appearance.mp4",
        ))
        db.commit()

        _save_snapshot(
            db, rec, sess, cam_id, 1700000002.0,
            persons=[
                ([40, 30, 50, 140], (30, 30, 220)),
                ([180, 30, 50, 140], (220, 30, 30)),
            ],
        )
        db.commit()

        obs = db.get(Observation, f"OBS_{rec}_1700000002")
        image = appearance_search_service._safe_snapshot_image(obs.snapshot_path)
        reference = appearance_search_service._descriptor_from_bbox(image, [40, 30, 50, 140])
        result = appearance_search_service.search_observations(
            db,
            reference,
            recording_id=rec,
            session_id=sess,
            limit=20,
        )
        assert result["total"] == 2
        assert result["candidates"][0]["bbox"] == [40, 30, 50, 140]
        assert result["candidates"][0]["visual_similarity"] >= result["candidates"][1]["visual_similarity"]
        assert result["candidates"][0]["recording_id"] == rec
        assert result["candidates"][0]["session_id"] == sess
    finally:
        db.close()


def test_existing_track_search_stays_in_its_recording_and_session():
    db = SessionLocal()
    try:
        cam_id = "appearance_cam"
        sess = "APPEARANCE_SESSION"
        rec = "APPEARANCE_REC"
        track_uid = f"{cam_id}:{sess}:P1"
        db.merge(PersonSessionTrack(
            person_uid=track_uid,
            camera_id=cam_id,
            session_id=sess,
            recording_id=rec,
            person_label="Person #1",
            person_num=1,
            status="ACTIVE",
            first_seen_ts=1700000000.0,
            last_seen_ts=1700000002.0,
            best_confidence=0.9,
            avg_confidence=0.9,
        ))
        db.add(PersonTrackPoint(
            person_uid=track_uid,
            camera_id=cam_id,
            recording_id=rec,
            ts=1700000002.0,
            video_offset_s=2.0,
            bbox=[40, 30, 50, 140],
            centroid=[65, 100],
            confidence=0.9,
        ))
        db.commit()

        descriptor, reference, scope = appearance_search_service.descriptor_from_track(db, track_uid)
        assert reference["person_label"] == "Person #1"
        assert scope["recording_id"] == rec
        assert scope["session_id"] == sess

        result = appearance_search_service.search_observations(
            db,
            descriptor,
            recording_id=scope["recording_id"],
            session_id=scope["session_id"],
            scope_track_uid=track_uid,
            limit=20,
            exclude_observation_id=reference["observation_id"],
        )
        assert all(candidate["recording_id"] == rec for candidate in result["candidates"])
        assert all(candidate["session_id"] == sess for candidate in result["candidates"])
        assert all(candidate["observation_id"] != "OBS_APPEARANCE_REC_1700000002"
                   for candidate in result["candidates"])

        response = client.post(
            "/api/appearance/search/person",
            headers=KEY,
            json={"person_uid": track_uid, "limit": 20, "offset": 0},
        )
        assert response.status_code == 200, response.text
        route_result = response.json()
        assert route_result["reference"]["person_uid"] == track_uid
        assert route_result["reference"]["recording_id"] == rec
        assert all(candidate["recording_id"] == rec
                   for candidate in route_result["candidates"])
    finally:
        db.close()
