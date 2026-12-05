"""Backend tests for Person Tracking + Synchronized Video Memory:
- Start/Stop local recording & unique recording_id
- Snapshot frame appending + timestamp synchronization + frame seek endpoint
- Recording delete auth + safe path handling
- Person timeline (entry, movement, occlusion, exit, visibility intervals)
- Conservative object interaction (proximity never claims carried/picked up; UNVERIFIED)
- All 6 required natural-language person search queries
- Privacy boundary: no cross-camera identity merging
"""
import io
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_tmp = tempfile.mkdtemp(prefix="echo_person_vid_")
os.environ["ECHO_DATA_DIR"] = _tmp
os.environ["ECHO_DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.config import RECORDINGS_DIR
from app.main import app

client = TestClient(app, raise_server_exceptions=False)
KEY = {"X-Echo-Key": "dev-key"}


def _jpeg_marker(label_x: int, color=(80, 180, 240)) -> bytes:
    img = Image.new("RGB", (320, 240), (15, 18, 25))
    d = ImageDraw.Draw(img)
    d.rectangle([label_x, 50, label_x + 40, 170], fill=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_recording_sync_person_timeline_interactions_and_nl_search():
    cam_id = "cam_vid_01"
    r = client.post("/api/cameras", json={
        "camera_id": cam_id, "name": "Desk Cam", "mode": "model",
    }, headers=KEY)
    assert r.status_code == 200

    # Configure a zone to verify zone visit timeline
    z = client.post("/api/protection/zones", json={
        "camera_id": cam_id, "name": "Desk", "bbox": [80, 40, 200, 180],
    })
    assert z.status_code in (200, 201)

    t0 = 1_700_000_000.0
    # 1. Start Recording
    rec_start = client.post("/api/recordings/start", json={
        "camera_id": cam_id, "fps": 4.0, "ts": t0,
    })
    assert rec_start.status_code == 201
    rec_id = rec_start.json()["recording_id"]
    assert rec_id.startswith("REC_")

    # 2. Stream 6 synchronized frames + person tracking & nearby backpack detections
    for i in range(6):
        ts = t0 + i * 0.5
        px = 40 + i * 24  # moves from outside Desk (40) into Desk zone (88..160)
        snap = client.post(
            "/api/ingest/snapshot",
            data={"camera_id": cam_id, "ts": str(ts), "meta": json.dumps({"mode": "MODEL"})},
            files={"file": ("snap.jpg", _jpeg_marker(px), "image/jpeg")},
            headers=KEY,
        )
        assert snap.status_code == 200
        assert snap.json()["recording_active"] is True
        assert snap.json()["recording_id"] == rec_id

        events = []
        if i == 1:
            events.append({
                "event_type": "person_entered",
                "person_num": 1,
                "person_label": "Person #1",
                "raw_track_id": 7,
                "ts": t0,
                "first_seen_ts": t0,
                "bbox": [px, 50, 50, 120],
                "confidence": 0.91,
            })

        ing = client.post("/api/person-tracking/ingest", json={
            "camera_id": cam_id,
            "ts": ts,
            "frame_w": 320,
            "frame_h": 240,
            "visible_person_count": 2 if i == 3 else 1,
            "people": [
                {
                    "person_num": 1,
                    "person_label": "Person #1",
                    "raw_track_id": 7 if i < 4 else 19,
                    "bbox": [px, 50, 50, 120],
                    "confidence": 0.89,
                    "reassociated": (i == 4),
                },
                *([{
                    "person_num": 2,
                    "person_label": "Person #2",
                    "raw_track_id": 12,
                    "bbox": [240, 60, 45, 110],
                    "confidence": 0.81,
                }] if i == 3 else []),
            ],
            # Backpack co-located right next to Person #1 across frames
            "objects": [
                {
                    "object_class": "backpack",
                    "raw_track_id": 21,
                    "bbox": [px + 25, 110, 40, 50],
                    "confidence": 0.86,
                }
            ],
            "events": events,
        }, headers=KEY)
        assert ing.status_code == 200, ing.text
        assert ing.json()["recording_id"] == rec_id

    # Emit person_left for Person #1 at t0 + 3.0
    left_res = client.post("/api/person-tracking/ingest", json={
        "camera_id": cam_id,
        "ts": t0 + 3.0,
        "people": [],
        "objects": [],
        "events": [{
            "event_type": "person_left",
            "person_num": 1,
            "person_label": "Person #1",
            "ts": t0 + 2.5,
            "last_seen_ts": t0 + 2.5,
        }],
    }, headers=KEY)
    assert left_res.status_code == 200

    # 3. Stop Recording
    rec_stop = client.post("/api/recordings/stop", json={
        "camera_id": cam_id, "recording_id": rec_id, "ts": t0 + 3.0,
    })
    assert rec_stop.status_code == 200
    sbody = rec_stop.json()
    assert sbody["status"] == "stopped"
    assert sbody["frame_count"] == 6
    assert sbody["duration_s"] >= 2.5

    # Verify synchronized frame extraction at t=1.5s & full video download
    f_resp = client.get(f"/api/recordings/{rec_id}/frame?t=1.5")
    assert f_resp.status_code == 200
    assert f_resp.headers["content-type"] == "image/jpeg"
    assert float(f_resp.headers["x-frame-offset"]) == pytest.approx(1.5, abs=0.3)

    v_resp = client.get(f"/api/recordings/{rec_id}/video")
    assert v_resp.status_code == 200
    assert len(v_resp.content) > 200

    # 4. Person Timeline & Conservative Interaction check
    ppl = client.get(f"/api/person-tracking/people?recording_id={rec_id}").json()["people"]
    assert len(ppl) == 2
    p1 = next(p for p in ppl if p["person_num"] == 1)
    assert p1["reassociation_count"] == 1
    assert "Desk" in p1["zones_visited"]
    assert p1["visible_duration_s"] == pytest.approx(2.5, abs=0.1)

    tl = client.get(f"/api/person-tracking/people/{p1['person_uid']}").json()
    kinds = [e["kind"] for e in tl["timeline_events"]]
    assert "person_entered" in kinds
    assert "occlusion_reassociated" in kinds
    assert "zone_visited" in kinds
    assert "person_left" in kinds

    inters = tl["interactions"]
    assert len(inters) >= 1
    assert inters[0]["object_class"] == "backpack"
    assert inters[0]["verification_status"] == "UNVERIFIED"
    assert inters[0]["verified"] is False
    note_l = inters[0]["evidence_note"].lower()
    assert "unverified" in note_l
    assert "does not prove pickup" in note_l or "cannot confirm" in note_l

    # 5. All 6 required Natural-Language Search queries
    for q, expected_sub in [
        ("When did Person #1 enter?", "entered"),
        ("Where did Person #1 move?", "Desk"),
        ("How long was Person #1 visible?", "2.5s"),
        ("How many people appeared?", "2 tracked person"),
        ("When did Person #1 leave?", "left"),
        ("Show Person #1's movement timeline.", "timeline"),
    ]:
        sr = client.post("/api/search", json={"query": q})
        assert sr.status_code == 200, sr.text
        sb = sr.json()
        assert sb["provenance"] == "OBSERVED"
        assert expected_sub.lower() in sb["answer"].lower(), (q, sb["answer"])
        assert len(sb["grounded_on"]) >= 1

    # Honest refusal for non-existent Person #99
    miss = client.post("/api/search", json={"query": "When did Person #99 enter?"}).json()
    assert miss["grounded_on"] == []
    assert "no stored tracking record" in miss["answer"].lower()

    # 6. Privacy: another camera's Person #1 stays separate (no cross-camera merge)
    client.post("/api/person-tracking/ingest", json={
        "camera_id": "cam_other",
        "ts": t0 + 10.0,
        "people": [{"person_num": 1, "bbox": [10, 10, 40, 100], "confidence": 0.85}],
    }, headers=KEY)
    all_p1 = [p for p in client.get("/api/person-tracking/people").json()["people"] if p["person_num"] == 1]
    assert len({p["camera_id"] for p in all_p1}) == 2
    assert len({p["person_uid"] for p in all_p1}) == 2

    # 7. Auth required on DELETE & local file removed cleanly
    unauth = client.delete(f"/api/recordings/{rec_id}")
    assert unauth.status_code == 401

    rec_file = RECORDINGS_DIR / sbody["file_path"]
    assert rec_file.is_file()
    del_resp = client.delete(f"/api/recordings/{rec_id}", headers=KEY)
    assert del_resp.status_code == 200
    assert del_resp.json()["file_deleted"] is True
    assert not rec_file.exists()
    assert RECORDINGS_DIR.exists()
