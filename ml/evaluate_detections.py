"""Reproducible YOLO detection evaluation against manually labeled frames.

Label format:
{
  "frames": [
    {"video": "path.mp4", "frame": 100,
     "boxes": [{"class":"person","bbox":[x,y,w,h]},
               {"class":"suitcase","bbox":[x,y,w,h]}]}
  ]
}

BBoxes use [x,y,w,h]. Matching uses IoU >= 0.5.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
EDGE = ROOT / "edge"
if str(EDGE) not in sys.path:
    sys.path.insert(0, str(EDGE))

from detector import YoloByteTrackDetector


def iou(a: list[float], b: list[float]) -> float:
    ax, ay, aw, ah = map(float, a)
    bx, by, bw, bh = map(float, b)
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def evaluate(label_path: Path) -> dict:
    labels = json.loads(label_path.read_text())
    tp = fp = fn = 0
    per_class = {}
    detector_by_video: dict[str, YoloByteTrackDetector] = {}

    for item in labels["frames"]:
        video = (ROOT / item["video"]).resolve()
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(item["frame"]))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"Could not read frame {item['frame']} from {video}")

        detector = detector_by_video.setdefault(
            str(video),
            YoloByteTrackDetector(source=None),
        )
        predictions = [
            {"class": det.cls, "confidence": float(det.conf), "bbox": list(det.bbox)}
            for _, det in detector.track_frame(frame)
        ]
        truth = item["boxes"]

        used = set()
        for pred in predictions:
            cls = pred["class"]
            stat = per_class.setdefault(cls, {"tp": 0, "fp": 0, "fn": 0})
            candidates = [
                i for i, label in enumerate(truth)
                if i not in used and label["class"] == cls
            ]
            match = max(
                candidates,
                key=lambda i: iou(pred["bbox"], truth[i]["bbox"]),
                default=None,
            ) if candidates else None
            if match is not None and iou(pred["bbox"], truth[match]["bbox"]) >= 0.5:
                used.add(match)
                tp += 1
                stat["tp"] += 1
            else:
                fp += 1
                stat["fp"] += 1

        for i, label in enumerate(truth):
            if i in used:
                continue
            fn += 1
            stat = per_class.setdefault(label["class"], {"tp": 0, "fp": 0, "fn": 0})
            stat["fn"] += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    for cls, stat in per_class.items():
        p = stat["tp"] / (stat["tp"] + stat["fp"]) if stat["tp"] + stat["fp"] else 0.0
        r = stat["tp"] / (stat["tp"] + stat["fn"]) if stat["tp"] + stat["fn"] else 0.0
        stat["precision"] = round(p, 4)
        stat["recall"] = round(r, 4)
        stat["f1"] = round(2 * p * r / (p + r), 4) if p + r else 0.0

    return {
        "frames": len(labels["frames"]),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("labels")
    args = parser.parse_args()
    print(json.dumps(evaluate(Path(args.labels).resolve()), indent=2))


if __name__ == "__main__":
    main()
