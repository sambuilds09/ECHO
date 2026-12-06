"""Tests for everyday-object detector upgrades:
- All 80 COCO classes enabled by default (whitelist fix) + legacy filter option
- Detection fusion (same-class merge, conflict resolution, UNKNOWN fallback)
- TemporalLabelStabilizer smoothing & ambiguous UNKNOWN handling
- Rollback safety to COCO yolov8n.pt when specialized weights are missing
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detector import CLASS_WHITELIST, LEGACY_CLASS_WHITELIST, parse_class_whitelist
from everyday_detector import (
    COCO_80_CLASSES,
    TemporalLabelStabilizer,
    fuse_detections,
    normalize_label,
)


def test_dark_frame_quality_gate_skips_inference(monkeypatch):
    try:
        import numpy as np
        from detector import YoloByteTrackDetector
    except ImportError:
        return
    monkeypatch.setenv("YOLO_REQUIRE_VALID_QUALITY", "true")
    det = YoloByteTrackDetector(source=None, device="cpu")
    dark = np.zeros((480, 640, 3), dtype=np.uint8)
    assert det.track_frame(dark) == []
    assert det.last_quality["valid"] is False


def test_coco_whitelist_allows_all_80_classes_by_default():
    assert len(COCO_80_CLASSES) == 80
    assert CLASS_WHITELIST is None  # default: no 15-class silent truncation
    assert parse_class_whitelist("all") is None
    assert parse_class_whitelist("legacy") == LEGACY_CLASS_WHITELIST
    assert parse_class_whitelist("cup, mug, sofa") == {"cup", "mug", "couch"}


def test_alias_normalization():
    assert normalize_label("Sofa") == "couch"
    assert normalize_label("spanner") == "wrench"
    assert normalize_label("eyeglasses") == "glasses"
    assert normalize_label("cellphone") == "cell phone"


def test_fusion_merges_agreement_resolves_conflict_and_emits_unknown():
    coco = [
        {"cls": "cup", "conf": 0.80, "bbox": (10, 10, 40, 50), "source": "coco"},
        {"cls": "book", "conf": 0.42, "bbox": (100, 100, 60, 40), "source": "coco"},
        {"cls": "bottle", "conf": 0.28, "bbox": (200, 100, 25, 60), "source": "coco"},
        {"cls": "mouse", "conf": 0.15, "bbox": (300, 100, 30, 20), "source": "coco"},
    ]
    spec = [
        # Same-location conflict within small margin (0.45 vs 0.42 -> diff 0.03 < 0.12) -> unknown
        {"cls": "notebook", "conf": 0.45, "bbox": (102, 100, 58, 40), "source": "specialized"},
        # Clear non-overlapping specialized detection
        {"cls": "glasses", "conf": 0.84, "bbox": (400, 120, 50, 22), "source": "specialized"},
    ]
    fused = fuse_detections(coco, spec, iou_thresh=0.55, unknown_conf=0.25, accept_conf=0.35, conflict_margin=0.12)
    by_bbox_x = {f["bbox"][0]: f for f in fused}

    assert by_bbox_x[10]["cls"] == "cup"
    assert by_bbox_x[102]["cls"] == "unknown"  # ambiguous conflict
    assert by_bbox_x[102]["ambiguous"] is True
    assert by_bbox_x[200]["cls"] == "unknown"  # below accept_conf (0.28 < 0.35)
    assert by_bbox_x[400]["cls"] == "glasses"
    assert 300 not in by_bbox_x               # below unknown_conf (0.15 < 0.25) dropped


def test_temporal_label_stabilizer_prevents_jitter_and_handles_ambiguity():
    stab = TemporalLabelStabilizer(window_size=5, accept_conf=0.35, margin_ratio=0.15)
    assert stab.update(1, "mug", 0.85)[0] == "mug"
    assert stab.update(1, "mug", 0.82)[0] == "mug"
    # Single-frame noisy flip does not override stable mug vote
    assert stab.update(1, "cup", 0.55)[0] == "mug"
    assert stab.update(1, "mug", 0.80)[0] == "mug"

    # Equally split track between two classes -> unknown
    stab.update(2, "pen", 0.70)
    cls2, _ = stab.update(2, "pencil", 0.70)
    assert cls2 == "unknown"


def test_hybrid_rolls_back_to_coco_when_specialized_missing(tmp_path):
    try:
        import cv2
        import numpy as np
        from detector import YoloByteTrackDetector
    except ImportError:
        return
    vid = tmp_path / "tiny.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 5, (160, 120))
    for _ in range(3):
        vw.write(np.zeros((120, 160, 3), dtype=np.uint8))
    vw.release()

    det = YoloByteTrackDetector(
        source=str(vid),
        model_path=str(Path(__file__).resolve().parent.parent / "yolov8n.pt"),
        specialized_model_path=str(tmp_path / "does_not_exist.pt"),
        detector_mode="hybrid",
        device="cpu",
    )
    assert det.detector_mode == "coco"
    assert det.specialized_model is None
    det.camera.release()


def test_real_yolo_detector_exposes_and_passes_all_80_coco_classes(tmp_path, monkeypatch):
    """Verify YoloByteTrackDetector with YOLO_CLASSES=all exposes all 80 yolov8n.pt
    classes and passes every single one through its tracking/stabilization loop."""
    try:
        import cv2
        import numpy as np
        import torch
        from detector import YoloByteTrackDetector
    except ImportError:
        return

    vid = tmp_path / "all80.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 5, (160, 120))
    for _ in range(3):
        vw.write(np.zeros((120, 160, 3), dtype=np.uint8))
    vw.release()

    monkeypatch.setenv("YOLO_REQUIRE_VALID_QUALITY", "false")
    det = YoloByteTrackDetector(
        source=str(vid),
        model_path=str(Path(__file__).resolve().parent.parent.parent / "yolov8n.pt"),
        detector_mode="coco",
        device="cpu",
    )
    assert det.class_whitelist is None
    assert len(det.model.names) == 80

    # Replace only model.track with a stub returning all 80 real model.names class IDs
    # to verify YoloByteTrackDetector.frames() drops 0 of the 80 COCO classes.
    n_cls = len(det.model.names)

    class _Boxes:
        def __init__(self):
            self.xywh = torch.tensor([[50.0, 50.0, 20.0, 20.0]] * n_cls)
            self.id = torch.arange(1, n_cls + 1, dtype=torch.float32)
            self.conf = torch.full((n_cls,), 0.85)
            self.cls = torch.arange(0, n_cls, dtype=torch.float32)

    class _Res:
        boxes = _Boxes()

    det.model.track = lambda *a, **kw: [_Res()]
    _, _, out_dets = next(det.frames())
    det.camera.release()

    emitted_classes = {d.cls for _, d in out_dets}
    expected_classes = {det.model.names[i] for i in range(n_cls)}
    assert len(emitted_classes) == 80
    assert emitted_classes == expected_classes
