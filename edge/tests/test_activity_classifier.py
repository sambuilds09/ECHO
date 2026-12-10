import cv2
import numpy as np
import tempfile
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from activity_classifier import TemporalActivityClassifier


def _read_frame_sequence(boxes):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "activity.mp4"
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            5.0,
            (320, 240),
        )
        for i in range(len(boxes)):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.rectangle(frame, (boxes[i][0], boxes[i][1]),
                          (boxes[i][0] + boxes[i][2], boxes[i][1] + boxes[i][3]),
                          (80, 180, 80), -1)
            writer.write(frame)
        writer.release()
        cap = cv2.VideoCapture(str(path))
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
    assert len(frames) == len(boxes)
    return frames


def _classify(boxes):
    frames = _read_frame_sequence(boxes)
    classifier = TemporalActivityClassifier(persistence_frames=6)
    result = {"activity": "unknown", "confidence": 0.0}
    for i, (frame, bbox) in enumerate(zip(frames, boxes)):
        assert frame.shape == (240, 320, 3)
        result = classifier.update(1, 100.0 + i * 0.2, bbox, 0.92)
    return result


def test_supported_activity_sequences_remain_conservative():
    standing = [(120, 40, 35, 160)] * 10
    walking = [(80 + i * 8, 55, 35, 145) for i in range(10)]
    running = [(50 + i * 28, 55, 35, 145) for i in range(10)]
    sitting = [(120, 80, 75, 100)] * 10
    bending = [(120 - i * 2, 45 + i * 8, 55, 145 - i * 8) for i in range(10)]

    assert _classify(standing)["activity"] == "standing"
    assert _classify(walking)["activity"] == "walking"
    assert _classify(running)["activity"] == "running"
    assert _classify(sitting)["activity"] == "sitting"
    assert _classify(bending)["activity"] == "bending"


def test_missing_or_ambiguous_keypoints_return_unknown():
    classifier = TemporalActivityClassifier(persistence_frames=6)
    result = {"activity": "unknown", "confidence": 0.0}
    for i in range(10):
        result = classifier.update(
            7,
            200.0 + i * 0.2,
            (0, 0, 1, 1),
            0.05,
        )
    assert result["activity"] == "unknown"
    held = classifier.hold(7)
    assert held["activity"] == "unknown"
    assert held["confidence"] == 0.0


def test_multiple_people_use_isolated_activity_state():
    classifier = TemporalActivityClassifier(persistence_frames=6)
    for i in range(10):
        a = classifier.update(1, 300.0 + i * 0.2, (100, 40, 35, 160), 0.92)
        b = classifier.update(2, 300.0 + i * 0.2, (200, 80, 75, 100), 0.92)
    assert a["activity"] == "standing"
    assert b["activity"] == "sitting"
