"""Evaluate & benchmark COCO, specialized, and hybrid YOLO detectors on unseen
real webcam images (or labelled YOLO validation/test sets).

Reports (when ground-truth labels are supplied):
- Per-class Precision, Recall, F1, AP@50, AP@50-95
- Overall mAP@50 and mAP@50-95
- Confusion matrix (including 'unknown' and 'background')
- Inference speed (mean ms/frame, p95 ms/frame, FPS)

When ground-truth labels are absent, reports latency & prediction counts
honestly with `"ground_truth_available": false` — never fabricates metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "edge"))

from everyday_detector import bbox_iou, fuse_detections, normalize_label  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IOU_THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]


def _load_gt_boxes(label_path: Path, class_names: list[str],
                   img_w: int, img_h: int) -> list[dict]:
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        xc, yc, w, h = [float(v) for v in parts[1:]]
        bw, bh = int(round(w * img_w)), int(round(h * img_h))
        bx, by = int(round((xc - w / 2) * img_w)), int(round((yc - h / 2) * img_h))
        cls_name = normalize_label(class_names[cid]) if cid < len(class_names) else str(cid)
        out.append({"cls": cls_name, "bbox": (bx, by, bw, bh)})
    return out


def _compute_ap(recalls: list[float], precisions: list[float]) -> float:
    if not recalls:
        return 0.0
    mrec = np.concatenate(([0.0], np.asarray(recalls, dtype=float), [1.0]))
    mpre = np.concatenate(([0.0], np.asarray(precisions, dtype=float), [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_predictions(
    per_image_preds: list[list[dict]],
    per_image_gts: list[list[dict]],
    eval_classes: list[str] | None = None,
) -> dict:
    """Compute per-class Precision, Recall, F1, AP@50, AP@50-95, and Confusion Matrix."""
    classes_set = set(eval_classes or [])
    if not classes_set:
        for gts in per_image_gts:
            for g in gts:
                classes_set.add(g["cls"])
        for preds in per_image_preds:
            for p in preds:
                if p["cls"] != "unknown":
                    classes_set.add(p["cls"])
    classes = sorted(classes_set)

    # Confusion matrix at IoU >= 0.50
    cm_rows = classes + ["background"]
    cm_cols = classes + ["unknown", "background"]
    cm: dict[str, dict[str, int]] = {r: {c: 0 for c in cm_cols} for r in cm_rows}

    for preds, gts in zip(per_image_preds, per_image_gts):
        preds_sorted = sorted(preds, key=lambda p: -p.get("conf", 0.0))
        matched_gt: set[int] = set()
        for p in preds_sorted:
            best_g, best_iou = -1, 0.0
            for gi, g in enumerate(gts):
                if gi in matched_gt:
                    continue
                iou = bbox_iou(p["bbox"], g["bbox"])
                if iou >= 0.50 and iou > best_iou:
                    best_iou = iou
                    best_g = gi
            p_col = p["cls"] if p["cls"] in cm_cols else "unknown"
            if best_g >= 0:
                matched_gt.add(best_g)
                gt_cls = gts[best_g]["cls"]
                if gt_cls in cm:
                    cm[gt_cls][p_col] += 1
            else:
                cm["background"][p_col] += 1
        for gi, g in enumerate(gts):
            if gi not in matched_gt and g["cls"] in cm:
                cm[g["cls"]]["background"] += 1

    per_class: dict[str, dict] = {}
    ap50_list, ap5095_list = [], []
    prec_list, rec_list = [], []

    for cls in classes:
        n_gt = sum(1 for gts in per_image_gts for g in gts if g["cls"] == cls)
        cls_preds = []
        for img_idx, preds in enumerate(per_image_preds):
            for p in preds:
                if p["cls"] == cls:
                    cls_preds.append((img_idx, float(p.get("conf", 0.0)), p["bbox"]))
        cls_preds.sort(key=lambda x: -x[1])

        aps_by_iou = []
        tp50 = fp50 = 0
        for iou_thr in IOU_THRESHOLDS:
            matched_per_img: dict[int, set[int]] = {}
            tps, fps = [], []
            for img_idx, conf, pbox in cls_preds:
                gts_img = [g for g in per_image_gts[img_idx] if g["cls"] == cls]
                used = matched_per_img.setdefault(img_idx, set())
                best_gi, best_iou = -1, 0.0
                for gi, g in enumerate(gts_img):
                    if gi in used:
                        continue
                    iou = bbox_iou(pbox, g["bbox"])
                    if iou >= iou_thr and iou > best_iou:
                        best_iou = iou
                        best_gi = gi
                if best_gi >= 0:
                    used.add(best_gi)
                    tps.append(1)
                    fps.append(0)
                else:
                    tps.append(0)
                    fps.append(1)
            if iou_thr == 0.50:
                tp50 = sum(tps)
                fp50 = sum(fps)
            if n_gt == 0 or not cls_preds:
                aps_by_iou.append(0.0)
                continue
            cum_tp = np.cumsum(tps)
            cum_fp = np.cumsum(fps)
            recalls = (cum_tp / max(1, n_gt)).tolist()
            precisions = (cum_tp / np.maximum(1, cum_tp + cum_fp)).tolist()
            aps_by_iou.append(_compute_ap(recalls, precisions))

        prec = tp50 / max(1, tp50 + fp50) if (tp50 + fp50) > 0 else 0.0
        rec = tp50 / max(1, n_gt) if n_gt > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        ap50 = aps_by_iou[0] if aps_by_iou else 0.0
        ap5095 = float(np.mean(aps_by_iou)) if aps_by_iou else 0.0

        per_class[cls] = {
            "gt_count": n_gt,
            "pred_count": len(cls_preds),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "ap50": round(ap50, 4),
            "ap50_95": round(ap5095, 4),
        }
        if n_gt > 0:
            ap50_list.append(ap50)
            ap5095_list.append(ap5095)
            prec_list.append(prec)
            rec_list.append(rec)

    return {
        "overall": {
            "precision": round(float(np.mean(prec_list)), 4) if prec_list else 0.0,
            "recall": round(float(np.mean(rec_list)), 4) if rec_list else 0.0,
            "mAP50": round(float(np.mean(ap50_list)), 4) if ap50_list else 0.0,
            "mAP50_95": round(float(np.mean(ap5095_list)), 4) if ap5095_list else 0.0,
            "unknown_predictions": sum(
                1 for preds in per_image_preds for p in preds if p["cls"] == "unknown"
            ),
        },
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def _run_yolo_on_image(model, img_bgr: np.ndarray, source_tag: str,
                       conf: float, device: str) -> list[dict]:
    r = model.predict(img_bgr, conf=conf, device=device, verbose=False)[0]
    out = []
    if r.boxes is None:
        return out
    for box, cf, cls_i in zip(r.boxes.xywh, r.boxes.conf, r.boxes.cls):
        cx, cy, w, h = [float(v) for v in box]
        out.append({
            "cls": normalize_label(str(model.names[int(cls_i)])),
            "conf": float(cf),
            "bbox": (int(cx - w / 2), int(cy - h / 2), int(w), int(h)),
            "source": source_tag,
        })
    return out


def benchmark_models(
    images_dir: Path,
    labels_dir: Path | None = None,
    data_yaml: Path | None = None,
    coco_weights: str = "yolov8n.pt",
    specialized_weights: str | None = None,
    modes: list[str] | None = None,
    conf: float = 0.35,
    unknown_conf: float = 0.25,
    device: str = "cpu",
) -> dict:
    from ultralytics import YOLO

    modes = modes or ["coco", "specialized", "hybrid"]
    img_paths = sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not img_paths:
        raise FileNotFoundError(f"No images found under {images_dir}")

    gt_names: list[str] = []
    if data_yaml and data_yaml.exists():
        dy = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        names = dy.get("names")
        if isinstance(names, dict):
            gt_names = [str(names[k]) for k in sorted(names.keys(), key=int)]
        elif isinstance(names, list):
            gt_names = [str(n) for n in names]

    coco_model = YOLO(coco_weights) if any(m in ("coco", "hybrid") for m in modes) else None
    spec_model = None
    if any(m in ("specialized", "hybrid") for m in modes):
        if specialized_weights and Path(specialized_weights).exists():
            spec_model = YOLO(specialized_weights)

    per_image_gts: list[list[dict]] = []
    loaded_imgs: list[tuple[Path, np.ndarray]] = []
    for p in img_paths:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            bgr = np.array(rgb)[:, :, ::-1].copy()
        loaded_imgs.append((p, bgr))
        if labels_dir is not None:
            lbl = labels_dir / f"{p.stem}.txt"
            per_image_gts.append(_load_gt_boxes(lbl, gt_names, w, h))

    has_gt = labels_dir is not None and any(len(g) > 0 for g in per_image_gts)
    report: dict = {
        "images_count": len(loaded_imgs),
        "ground_truth_available": has_gt,
        "device": device,
        "conf": conf,
        "unknown_conf": unknown_conf,
        "models": {},
    }

    infer_conf = min(conf, unknown_conf)
    for mode in modes:
        if mode in ("specialized", "hybrid") and spec_model is None:
            report["models"][mode] = {
                "available": False,
                "reason": "specialized_weights_missing",
            }
            continue

        latencies_ms: list[float] = []
        preds_all: list[list[dict]] = []
        for _, bgr in loaded_imgs:
            t0 = time.perf_counter()
            if mode == "coco":
                raw = _run_yolo_on_image(coco_model, bgr, "coco", infer_conf, device)
                fused = fuse_detections(raw, [], unknown_conf=unknown_conf, accept_conf=conf)
            elif mode == "specialized":
                raw = _run_yolo_on_image(spec_model, bgr, "specialized", infer_conf, device)
                fused = fuse_detections([], raw, unknown_conf=unknown_conf, accept_conf=conf)
            else:
                raw_a = _run_yolo_on_image(coco_model, bgr, "coco", infer_conf, device)
                raw_b = _run_yolo_on_image(spec_model, bgr, "specialized", infer_conf, device)
                fused = fuse_detections(raw_a, raw_b, unknown_conf=unknown_conf, accept_conf=conf)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            preds_all.append(fused)

        mean_ms = float(np.mean(latencies_ms))
        p95_ms = float(np.percentile(latencies_ms, 95))
        entry: dict = {
            "available": True,
            "speed": {
                "mean_ms": round(mean_ms, 2),
                "p95_ms": round(p95_ms, 2),
                "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
            },
            "total_predictions": sum(len(p) for p in preds_all),
            "unknown_predictions": sum(1 for ps in preds_all for p in ps if p["cls"] == "unknown"),
        }
        if has_gt:
            entry["metrics"] = evaluate_predictions(preds_all, per_image_gts)
        report["models"][mode] = entry

    return report


def main():
    ap = argparse.ArgumentParser(description="Benchmark COCO, specialized, and hybrid YOLO models")
    ap.add_argument("--images-dir", required=True, help="Unseen webcam/test images directory")
    ap.add_argument("--labels-dir", default=None, help="Optional YOLO ground-truth labels directory")
    ap.add_argument("--data-yaml", default=None, help="Optional data.yaml with class names for labels-dir")
    ap.add_argument("--coco-weights", default="yolov8n.pt")
    ap.add_argument("--specialized-weights", default=None)
    ap.add_argument("--modes", nargs="+", default=["coco", "specialized", "hybrid"],
                    choices=["coco", "specialized", "hybrid"])
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--unknown-conf", type=float, default=0.25)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="ml/everyday_benchmark.json")
    args = ap.parse_args()

    res = benchmark_models(
        images_dir=Path(args.images_dir),
        labels_dir=Path(args.labels_dir) if args.labels_dir else None,
        data_yaml=Path(args.data_yaml) if args.data_yaml else None,
        coco_weights=args.coco_weights,
        specialized_weights=args.specialized_weights,
        modes=args.modes,
        conf=args.conf,
        unknown_conf=args.unknown_conf,
        device=args.device,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
