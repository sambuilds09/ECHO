"""Tests for edge/person_tracker.py:
- ID continuity across frames (Person #1, Person #2)
- Temporary occlusion & ByteTrack ID switch re-association
- Multiple people tracked simultaneously + ambiguity safety
- Entry and exit lifecycle events + trajectories
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import Detection
from person_tracker import PersonSessionTracker


def _frame_with_torso(boxes_colors):
    img = Image.new("RGB", (640, 360), (20, 20, 25))
    d = ImageDraw.Draw(img)
    for (x, y, w, h), col in boxes_colors:
        d.rectangle([x, y, x + w, y + h], fill=col)
    return img


def test_person_id_continuity_and_exit_lifecycle():
    pt = PersonSessionTracker("cam_01", min_hits_enter=2, occlusion_grace_s=4.0)
    # Person #1 moves steadily across frames with same ByteTrack ID
    for i in range(5):
        ts = 100.0 + i * 0.5
        dets = [(11, Detection(cls="person", conf=0.88, bbox=(100 + i * 12, 80, 60, 140)))]
        res = pt.update(dets, ts)
        if i == 1:
            assert any(e["event_type"] == "person_entered" and e["person_label"] == "Person #1"
                       for e in res["events"])
    assert pt.people[1].hit_count == 5
    assert len(pt.people[1].trajectory) == 5

    # Exceed occlusion_grace_s -> person_left emitted
    res_exit = pt.update([], 100.0 + 10.0)
    assert any(e["event_type"] == "person_left" and e["person_label"] == "Person #1"
               for e in res_exit["events"])
    assert pt.people[1].status == "LEFT"


def test_temporary_occlusion_reassociates_bytetrack_id_switch():
    pt = PersonSessionTracker("cam_01", min_hits_enter=2, occlusion_grace_s=6.0)
    blue_shirt = (35, 90, 210)

    for i in range(4):
        ts = 200.0 + i * 0.5
        bbox = (100 + i * 20, 90, 60, 140)
        frame = _frame_with_torso([(bbox, blue_shirt)])
        res = pt.update([(5, Detection(cls="person", conf=0.90, bbox=bbox))], ts, frame=frame)
        assert res["people"][0]["person_label"] == "Person #1"

    # Occluded for 1.5s
    pt.update([], 202.0)
    pt.update([], 202.5)
    assert pt.people[1].status == "OCCLUDED"

    # Reappears with NEW ByteTrack ID #99 near predicted trajectory + matching torso color
    re_bbox = (195, 92, 60, 140)
    re_frame = _frame_with_torso([(re_bbox, blue_shirt)])
    res_re = pt.update([(99, Detection(cls="person", conf=0.86, bbox=re_bbox))], 203.0, frame=re_frame)

    assert len(pt.people) == 1
    assert res_re["people"][0]["person_label"] == "Person #1"
    assert res_re["people"][0]["reassociated"] is True


def test_multiple_people_get_distinct_session_ids():
    pt = PersonSessionTracker("cam_01", min_hits_enter=1, occlusion_grace_s=5.0)
    b1 = (60, 80, 55, 130)
    b2 = (420, 85, 58, 135)
    frame = _frame_with_torso([(b1, (200, 40, 40)), (b2, (40, 180, 70))])
    res = pt.update([
        (3, Detection(cls="person", conf=0.91, bbox=b1)),
        (8, Detection(cls="person", conf=0.84, bbox=b2)),
        (12, Detection(cls="laptop", conf=0.89, bbox=(220, 200, 70, 45))),
    ], 300.0, frame=frame)

    assert res["visible_person_count"] == 2
    labels = [p["person_label"] for p in res["people"]]
    assert labels == ["Person #1", "Person #2"]
    assert len(res["objects"]) == 1
    assert res["objects"][0]["object_class"] == "laptop"


def test_video_processor_reuses_real_yolo_and_preserves_timestamps(tmp_path):
    """Run edge/video_processor.py with real YoloByteTrackDetector on a synthetic MP4
    built from bundled ultralytics images (zero download, zero training)."""
    try:
        import cv2
        import ultralytics
        from detector import YoloByteTrackDetector
        from video_processor import iter_imported_video_frames, probe_video_metadata
    except ImportError:
        return

    assets = Path(ultralytics.__file__).parent / "assets"
    img = cv2.imread(str(assets / "zidane.jpg"))
    vid = tmp_path / "real_sample.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (640, 360))
    for _ in range(4):
        vw.write(cv2.resize(img, (640, 360)))
    vw.release()

    meta = probe_video_metadata(vid)
    assert meta["width"] == 640 and meta["height"] == 360 and meta["frame_count"] == 4

    det = YoloByteTrackDetector(
        source=None,
        model_path=str(Path(__file__).resolve().parent.parent.parent / "yolov8n.pt"),
        detector_mode="coco",
        device="cpu",
    )
    base_ts = 1_700_500_000.0
    frames = [
        m for m in iter_imported_video_frames(
            vid, camera_id="imp_test", base_capture_ts=base_ts, process_fps=4.0, detector=det,
        )
        if m["kind"] == "frame"
    ]
    assert len(frames) == 4
    assert all(f["ts"] >= base_ts for f in frames)
    assert any(p["person_label"] == "Person #1" for f in frames for p in f["person_payload"]["people"])
