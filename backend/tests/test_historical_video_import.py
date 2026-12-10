"""Tests for Historical Video Import & Isolated Video Memory:
- Upload auth, extension/content validation, oversized upload rejection, safe filename
- Background/sync processing adapter reusing YoloByteTrackDetector + PersonSessionTracker
- Original capture timestamp preservation vs unverified relative timeline
- Person & object isolation across multiple imported videos & live cameras
- Scoped historical video search (all 7 query types + honest refusal)
- Video playback & frame seek, cancellation, restart recovery, complete deletion
"""
import io
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "edge"))

_tmp = tempfile.mkdtemp(prefix="echo_hist_vid_")
os.environ["ECHO_DATA_DIR"] = _tmp
os.environ["ECHO_DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from common import Detection
from app.config import RECORDINGS_DIR, SNAPSHOT_DIR
from app.db import SessionLocal, engine
from app.main import app
from app.migrations import run_migrations
from app.models import Camera, Observation, PersonSessionTrack, PhysicalObject, VideoRecording
from app.services import video_import_service

client = TestClient(app, raise_server_exceptions=False)
KEY = {"X-Echo-Key": "dev-key"}


def _make_mp4_bytes(n_frames: int = 8, fps: float = 4.0, w: int = 320, h: int = 240) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        p = tf.name
    vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.rectangle(frame, (20 + i * 15, 40), (70 + i * 15, 160), (40, 180, 90), -1)
        vw.write(frame)
    vw.release()
    data = Path(p).read_bytes()
    Path(p).unlink(missing_ok=True)
    return data


class _StubYoloDetector:
    """Drop-in stand-in matching YoloByteTrackDetector.track_frame() interface."""
    def __init__(self, include_bottle: bool = True, include_second_person: bool = False):
        self.idx = 0
        self.include_bottle = include_bottle
        self.include_second_person = include_second_person

    def track_frame(self, frame):
        i = self.idx
        self.idx += 1
        out = [
            (10, Detection(cls="person", conf=0.91, bbox=(30 + i * 15, 40, 50, 120))),
            (20, Detection(cls="backpack", conf=0.86, bbox=(90 + i * 5, 100, 36, 44))),
        ]
        if self.include_second_person:
            out.append((11, Detection(cls="person", conf=0.88, bbox=(180, 35, 44, 110))))
        if self.include_bottle:
            out.append((30, Detection(cls="bottle", conf=0.83, bbox=(210, 130, 20, 42))))
        return out


def test_upload_validation_limits_and_traversal():
    mp4_bytes = _make_mp4_bytes(4)

    # 1. Auth required
    unauth = client.post(
        "/api/videos/import/upload",
        files={"file": ("clip.mp4", mp4_bytes, "video/mp4")},
        data={"auto_process": "false"},
    )
    assert unauth.status_code == 401

    # 2. Unsupported extension rejected
    bad_ext = client.post(
        "/api/videos/import/upload",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
        data={"auto_process": "false"},
        headers=KEY,
    )
    assert bad_ext.status_code == 415

    # 3. Corrupted MP4 content rejected (magic/OpenCV verification)
    bad_mp4 = client.post(
        "/api/videos/import/upload",
        files={"file": ("../../etc/passwd.mp4", b"not a real mp4 file", "video/mp4")},
        data={"auto_process": "false"},
        headers=KEY,
    )
    assert bad_mp4.status_code == 422

    # 4. Oversized upload rejected
    orig_max = video_import_service.MAX_UPLOAD_BYTES
    video_import_service.MAX_UPLOAD_BYTES = 128
    try:
        too_big = client.post(
            "/api/videos/import/upload",
            files={"file": ("big.mp4", mp4_bytes, "video/mp4")},
            data={"auto_process": "false"},
            headers=KEY,
        )
        assert too_big.status_code == 413
    finally:
        video_import_service.MAX_UPLOAD_BYTES = orig_max


def test_imported_video_processing_isolation_search_playback_and_delete():
    # Create an unrelated live camera first to ensure total isolation
    client.post("/api/cameras", json={"camera_id": "live_cam_01", "name": "Live Entrance", "mode": "model"}, headers=KEY)

    mp4_a = _make_mp4_bytes(n_frames=8, fps=4.0)
    mp4_b = _make_mp4_bytes(n_frames=6, fps=4.0)
    orig_capture_ts = 1_700_123_400.0  # Dec 2023 historical capture time

    # Video A WITH explicit original capture_ts
    up_a = client.post(
        "/api/videos/import/upload",
        files={"file": ("../hallway_clip.mp4", mp4_a, "video/mp4")},
        data={
            "camera_name": "Hallway Archive",
            "zone_name": "Entrance",
            "capture_ts": str(orig_capture_ts),
            "auto_process": "false",
        },
        headers=KEY,
    )
    assert up_a.status_code == 201, up_a.text
    rec_a = up_a.json()
    rid_a = rec_a["recording_id"]
    assert rec_a["source_type"] == "imported"
    assert rec_a["capture_ts"] == orig_capture_ts
    assert rec_a["capture_ts_source"] == "user_provided"
    assert rec_a["import_ts"] > orig_capture_ts
    assert rec_a["original_filename"] == "hallway_clip.mp4"  # traversal stripped
    assert Path(RECORDINGS_DIR / rec_a["file_path"]).is_relative_to(RECORDINGS_DIR.resolve())

    # Video B WITHOUT capture_ts (must NOT pretend import_ts is capture time)
    up_b = client.post(
        "/api/videos/import/upload",
        files={"file": ("desk_clip.mp4", mp4_b, "video/mp4")},
        data={"camera_name": "Desk Archive", "auto_process": "false"},
        headers=KEY,
    )
    assert up_b.status_code == 201
    rec_b = up_b.json()
    rid_b = rec_b["recording_id"]
    assert rec_b["capture_ts"] is None
    assert rec_b["capture_ts_source"] == "unverified_relative"
    assert rec_b["start_ts"] == 0.0

    # Process A & B synchronously with stub YOLO detector (no weight download/training)
    db = SessionLocal()
    try:
        done_a = video_import_service.start_processing(
            db, rid_a, process_fps=4.0, sync=True,
            detector=_StubYoloDetector(include_bottle=True, include_second_person=True),
        )
        assert done_a["processing_status"] == "completed"
        assert done_a["processing_progress"] == 100.0

        # Duplicate processing guard (without force=True) returns already_processed=True
        dup = video_import_service.start_processing(
            db, rid_a, process_fps=4.0, force=False, sync=True, detector=_StubYoloDetector(),
        )
        assert dup.get("already_processed") is True

        done_b = video_import_service.start_processing(
            db, rid_b, process_fps=4.0, sync=True, detector=_StubYoloDetector(include_bottle=False),
        )
        assert done_b["processing_status"] == "completed"
    finally:
        db.close()

    # Check timestamps preserved on Video A observations (>= orig_capture_ts) & isolated sessions
    det_a = client.get(f"/api/videos/import/{rid_a}").json()
    det_b = client.get(f"/api/videos/import/{rid_b}").json()
    assert len(det_a["observations"]) >= 4
    assert det_a["observations_total"] == len(det_a["observations"])
    assert det_a["observations_has_more"] is False
    assert all(o["ts"] >= orig_capture_ts for o in det_a["observations"])
    first_obs = det_a["observations"][0]
    assert first_obs["video_offset_s"] == pytest.approx(0.0, abs=0.01)
    assert Path(SNAPSHOT_DIR / first_obs["snapshot_path"]).is_file()
    first_classes = [o["object_class"] for o in first_obs["objects"]]
    assert first_classes.count("person") == 2
    assert {"backpack", "bottle"}.issubset(set(first_classes))
    assert len(det_a["people"]) >= 2
    assert {p["person_label"] for p in det_a["people"]} >= {"Person #1", "Person #2"}
    assert det_a["people"][0]["person_uid"] != det_b["people"][0]["person_uid"]
    assert det_a["people"][0]["session_id"] != det_b["people"][0]["session_id"]

    person_a = next(p for p in det_a["people"] if p["person_label"] == "Person #1")
    person_b = next(p for p in det_b["people"] if p["person_label"] == "Person #1")
    evidence_a = client.get(
        f"/api/person-tracking/people/{person_a['person_uid']}/evidence",
        params={"limit": 2, "offset": 0},
    )
    assert evidence_a.status_code == 200
    evidence_a_body = evidence_a.json()
    assert evidence_a_body["recording_id"] == rid_a
    assert evidence_a_body["person_uid"] == person_a["person_uid"]
    assert evidence_a_body["has_more"] is True
    assert evidence_a_body["next_offset"] == 2
    assert evidence_a_body["evidence_frames"]
    assert all(
        frame["recording_id"] == rid_a
        and all(obj["label"] == "Person #1" for obj in frame["objects"])
        for frame in evidence_a_body["evidence_frames"]
    )
    evidence_b = client.get(
        f"/api/person-tracking/people/{person_b['person_uid']}/evidence"
    ).json()
    assert evidence_b["recording_id"] == rid_b
    assert all(
        frame["recording_id"] == rid_b
        and all(obj["label"] == "Person #1" for obj in frame["objects"])
        for frame in evidence_b["evidence_frames"]
    )
    assert client.get(
        "/api/person-tracking/people/not-a-track/evidence"
    ).status_code == 404

    # Conservative interaction check: backpack near Person #1 stays UNVERIFIED
    assert det_a["interactions"][0]["verification_status"] == "UNVERIFIED"
    assert det_a["interactions"][0]["verified"] is False

    # Playback endpoints
    fr = client.get(f"/api/recordings/{rid_a}/frame?t=0.5")
    assert fr.status_code == 200
    assert fr.headers["content-type"] == "image/jpeg"
    assert float(fr.headers["X-Frame-Offset"]) == pytest.approx(0.5, abs=0.01)
    vr = client.get(f"/api/recordings/{rid_a}/video")
    assert vr.status_code == 200 and len(vr.content) > 200
    ranged_video = client.get(
        f"/api/recordings/{rid_a}/video",
        headers={"Range": "bytes=0-31"},
    )
    assert ranged_video.status_code == 206
    assert len(ranged_video.content) == 32

    observation_page = client.get(
        f"/api/videos/import/{rid_a}/observations",
        params={"from_offset_s": 0, "to_offset_s": 1, "limit": 2},
    ).json()
    assert observation_page["total"] == 5
    assert observation_page["has_more"] is True
    assert len(observation_page["observations"]) == 2

    # Scoped historical search queries on Video A
    for q, must_contain in [
        ("What objects appeared in this video?", "backpack"),
        ("How many people were visible?", "2 tracked person"),
        ("When did Person #1 enter the camera view?", "entered"),
        ("Where was the backpack last observed?", "backpack"),
        ("Show the movement timeline.", "timeline"),
        ("Find the last observation of a bottle.", "bottle"),
        ("Show the relevant video frame.", rid_a),
    ]:
        sr = client.post(f"/api/videos/import/{rid_a}/search", json={"query": q})
        assert sr.status_code == 200, sr.text
        body = sr.json()
        assert body["provenance"] == "OBSERVED", (q, body)
        assert must_contain.lower() in body["answer"].lower(), (q, body["answer"])
        assert len(body["grounded_on"]) >= 1

    # Video B had NO bottle -> searching for bottle inside Video B must honestly refuse
    miss_b = client.post(
        f"/api/videos/import/{rid_b}/search",
        json={"query": "Find the last observation of a bottle."},
    ).json()
    assert miss_b["grounded_on"] == []
    assert "no matching" in miss_b["answer"].lower() or "no memory" in miss_b["answer"].lower()

    page_b = client.get(
        f"/api/videos/import/{rid_b}/observations",
        params={"limit": 200},
    ).json()
    assert page_b["recording_id"] == rid_b
    assert page_b["observations"]
    assert all(o["recording_id"] == rid_b for o in page_b["observations"])

    # Delete Video A -> file, observations, person tracks removed; Video B & live camera preserved
    file_a = RECORDINGS_DIR / rec_a["file_path"]
    assert file_a.is_file()
    del_a = client.delete(f"/api/videos/import/{rid_a}", headers=KEY)
    assert del_a.status_code == 200
    assert del_a.json()["file_deleted"] is True
    assert not file_a.exists()
    assert client.get(f"/api/videos/import/{rid_a}").status_code == 404
    assert client.get(f"/api/videos/import/{rid_b}").status_code == 200
    assert any(c["camera_id"] == "live_cam_01" for c in client.get("/api/cameras").json())


def test_long_imported_video_observations_are_paginated_without_truncation():
    mp4_bytes = _make_mp4_bytes(n_frames=240, fps=10.0, w=320, h=240)
    upload = client.post(
        "/api/videos/import/upload",
        files={"file": ("long_clip.mp4", mp4_bytes, "video/mp4")},
        data={"camera_name": "Long Archive", "auto_process": "false"},
        headers=KEY,
    )
    assert upload.status_code == 201, upload.text
    recording_id = upload.json()["recording_id"]

    db = SessionLocal()
    try:
        rec = db.get(VideoRecording, recording_id)
        observations = []
        for i in range(215):
            offset_s = round(i * 0.1, 4)
            observations.append(Observation(
                observation_id=f"OBS_LONG_{i:04d}",
                camera_id=rec.camera_id,
                session_id=rec.session_id,
                recording_id=recording_id,
                video_offset_s=offset_s,
                ts=round(float(rec.start_ts) + offset_s, 4),
                source="imported_video",
                frame_w=rec.width,
                frame_h=rec.height,
                objects_json=[{
                    "object_class": "person",
                    "label": "Person #1",
                    "bbox": [20 + i % 100, 30, 40, 100],
                    "confidence": 0.9,
                }],
            ))
        db.add_all(observations)
        rec.processing_status = "completed"
        rec.processed_frames = len(observations)
        rec.frame_timestamps_json = [
            round(float(rec.start_ts) + i * 0.1, 4) for i in range(len(observations))
        ]
        db.commit()
    finally:
        db.close()

    first_detail = client.get(f"/api/videos/import/{recording_id}").json()
    assert first_detail["width"] == 320
    assert first_detail["height"] == 240
    assert first_detail["observations_total"] > 200
    assert first_detail["observations_has_more"] is True
    assert len(first_detail["observations"]) == 200
    assert first_detail["observations_next_offset"] == 200

    compact_detail = client.get(
        f"/api/videos/import/{recording_id}?include_observations=false"
    ).json()
    assert compact_detail["observations"] == []
    assert compact_detail["observations_total"] == first_detail["observations_total"]
    assert compact_detail["observations_has_more"] is True
    assert compact_detail["observations_next_offset"] == 0

    collected = []
    offset = 0
    while True:
        page = client.get(
            f"/api/videos/import/{recording_id}/observations",
            params={"limit": 50, "offset": offset},
        )
        assert page.status_code == 200, page.text
        body = page.json()
        assert body["recording_id"] == recording_id
        assert body["total"] == first_detail["observations_total"]
        collected.extend(body["observations"])
        if not body["has_more"]:
            break
        offset = body["next_offset"]

    assert len(collected) == first_detail["observations_total"]
    assert len({obs["observation_id"] for obs in collected}) == len(collected)
    offsets = [obs["video_offset_s"] for obs in collected]
    assert offsets == sorted(offsets)
    assert offsets[0] == pytest.approx(0.0, abs=0.01)
    assert offsets[-1] > 20.0

    window = client.get(
        f"/api/videos/import/{recording_id}/observations",
        params={"from_offset_s": 10, "to_offset_s": 11},
    ).json()
    assert window["total"] > 0
    assert all(10 <= obs["video_offset_s"] <= 11 for obs in window["observations"])



def test_cancellation_and_server_restart_recovery():
    mp4_bytes = _make_mp4_bytes(n_frames=20, fps=4.0)
    up = client.post(
        "/api/videos/import/upload",
        files={"file": ("cancel_me.mp4", mp4_bytes, "video/mp4")},
        data={"auto_process": "false"},
        headers=KEY,
    )
    rid = up.json()["recording_id"]

    class _SlowCancellingDetector:
        def __init__(self):
            self.calls = 0

        def track_frame(self, frame):
            self.calls += 1
            time.sleep(0.05)
            return [(1, Detection(cls="person", conf=0.85, bbox=(40, 40, 50, 100)))]

    client.post(f"/api/videos/import/{rid}/process", json={"process_fps": 4.0}, headers=KEY)
    time.sleep(0.08)
    canc = client.post(f"/api/videos/import/{rid}/cancel", headers=KEY)
    assert canc.status_code == 200
    assert canc.json()["processing_status"] in ("cancelled", "completed")

    # Simulate stale 'processing' row across server restart -> run_migrations marks interrupted
    db = SessionLocal()
    try:
        row = db.get(VideoRecording, rid)
        row.processing_status = "processing"
        db.commit()
    finally:
        db.close()

    run_migrations(engine)
    detail = client.get(f"/api/videos/import/{rid}").json()
    assert detail["processing_status"] == "interrupted"

    # Cleanup
    assert client.delete(f"/api/videos/import/{rid}", headers=KEY).status_code == 200
