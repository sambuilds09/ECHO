"""Tests for everyday-object dataset prep, integrity validation, leakage prevention,
Kaggle notebook JSON validity, and offline evaluation metric computation."""
import json
import sys
from pathlib import Path

import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "ml"))

from evaluate_everyday_models import evaluate_predictions
from prepare_everyday_dataset import prepare_dataset, validate_yolo_label_lines


def _make_img(path: Path, color: tuple[int, int, int], pattern: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (64, 64), color)
    # Add distinct spatial pattern so dHash differs across non-duplicate images
    for x in range(0, 64, 8):
        val = (255, 255, 255) if ((x // 8 + pattern) % 2 == 0) else (10, 10, 10)
        for y in range(16 + (pattern % 4) * 8, 32 + (pattern % 4) * 8):
            im.putpixel((x, y), val)
    im.save(path, format="JPEG")


def test_dataset_prep_validates_annotations_excludes_coco_and_prevents_leakage(tmp_path):
    src = tmp_path / "kaggle_src"
    (src / "images" / "train").mkdir(parents=True)
    (src / "labels" / "train").mkdir(parents=True)
    # Raw classes include a COCO class ("cup") and aliases ("eyeglasses" -> "glasses", "spanner" -> "wrench")
    (src / "data.yaml").write_text(yaml.safe_dump({
        "names": {0: "eyeglasses", 1: "spanner", 2: "cup"},
    }), encoding="utf-8")

    # 8 distinct samples across groups + 1 exact duplicate + 1 invalid label + 1 COCO-only label
    for i in range(8):
        stem = f"sess{i}_001"
        _make_img(src / "images" / "train" / f"{stem}.jpg", (30 + i * 20, 60, 120), pattern=i)
        cid = 0 if i % 2 == 0 else 1
        (src / "labels" / "train" / f"{stem}.txt").write_text(f"{cid} 0.5 0.5 0.3 0.3\n")

    # Same burst group as sess0_001 -> must stay in the same split as sess0_001
    _make_img(src / "images" / "train" / "sess0_002.jpg", (35, 65, 125), pattern=7)
    (src / "labels" / "train" / "sess0_002.txt").write_text("0 0.4 0.4 0.2 0.2\n")

    # Exact duplicate of sess0_001 -> must be rejected
    (src / "images" / "train" / "dup_copy.jpg").write_bytes(
        (src / "images" / "train" / "sess0_001.jpg").read_bytes()
    )
    (src / "labels" / "train" / "dup_copy.txt").write_text("0 0.5 0.5 0.3 0.3\n")

    # Invalid out-of-bounds box -> must be rejected
    _make_img(src / "images" / "train" / "bad_box.jpg", (200, 10, 10), pattern=9)
    (src / "labels" / "train" / "bad_box.txt").write_text("0 1.5 0.5 0.3 0.3\n")

    # COCO-only box ("cup", id 2) -> excluded from specialized dataset
    _make_img(src / "images" / "train" / "coco_only.jpg", (10, 200, 10), pattern=10)
    (src / "labels" / "train" / "coco_only.txt").write_text("2 0.5 0.5 0.2 0.2\n")

    out_dir = tmp_path / "prepared"
    manifest = prepare_dataset(
        sources=[{"name": "k1", "path": str(src), "license": "CC0"}],
        out_dir=out_dir,
        target_classes=["glasses", "wrench", "cup"],  # cup must be stripped by include_coco=False
        include_coco=False,
        train_ratio=0.6, val_ratio=0.2, test_ratio=0.2,
        near_dup_hamming=-1,  # test burst grouping deterministically
    )

    assert "cup" not in manifest["classes"]
    assert manifest["classes"] == ["glasses", "wrench"]
    assert manifest["total_valid_images"] == 9
    assert manifest["total_rejected"] == 3
    assert manifest["leakage_check"]["passed"] is True
    assert manifest["leakage_check"]["exact_hash_overlap"] == 0
    assert manifest["leakage_check"]["burst_group_overlap"] == 0
    assert (out_dir / "data.yaml").exists()
    assert (out_dir / "manifest.json").exists()


def test_validate_yolo_label_lines_catches_malformed(tmp_path):
    bad = tmp_path / "bad.txt"
    bad.write_text("0 0.5 0.5\n", encoding="utf-8")
    ok, reasons, _ = validate_yolo_label_lines(bad, num_raw_classes=2)
    assert not ok and any("expected_5_cols" in r for r in reasons)


def test_evaluate_predictions_metrics_and_confusion_matrix():
    gts = [
        [{"cls": "glasses", "bbox": (10, 10, 40, 20)}, {"cls": "mug", "bbox": (80, 80, 30, 30)}],
        [{"cls": "wrench", "bbox": (20, 20, 50, 20)}],
    ]
    preds = [
        [{"cls": "glasses", "conf": 0.9, "bbox": (10, 10, 40, 20)},
         {"cls": "unknown", "conf": 0.3, "bbox": (80, 80, 30, 30)}],
        [{"cls": "wrench", "conf": 0.85, "bbox": (20, 20, 50, 20)}],
    ]
    res = evaluate_predictions(preds, gts, eval_classes=["glasses", "mug", "wrench"])
    assert res["per_class"]["glasses"]["ap50"] == 1.0
    assert res["per_class"]["wrench"]["ap50"] == 1.0
    assert res["per_class"]["mug"]["recall"] == 0.0
    assert res["confusion_matrix"]["mug"]["unknown"] == 1
    assert res["overall"]["unknown_predictions"] == 1


def test_kaggle_notebook_is_valid_json():
    nb_path = REPO_ROOT / "ml" / "kaggle_train_everyday_yolo.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
