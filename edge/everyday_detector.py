"""Everyday-object detector utilities: taxonomy normalization, dual-model
detection fusion, UNKNOWN handling, and temporal label stabilization.

Designed to work alongside the untouched COCO yolov8n.pt foundation without
breaking ECHO's existing TrackManager, EventEngine, or PhysicalObject contracts.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

from common import Detection

_TAXONOMY_PATH = Path(__file__).resolve().parent.parent / "ml" / "everyday_taxonomy.json"


def load_taxonomy(path: Path | None = None) -> dict:
    p = path or _TAXONOMY_PATH
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"coco_classes": [], "specialized_classes": [], "aliases": {}}


_TAX = load_taxonomy()
COCO_80_CLASSES: tuple[str, ...] = tuple(_TAX.get("coco_classes") or [])
SPECIALIZED_CLASSES: tuple[str, ...] = tuple(_TAX.get("specialized_classes") or [])
ALIASES: dict[str, str] = dict(_TAX.get("aliases") or {})


def normalize_label(raw_cls: str) -> str:
    key = raw_cls.strip().lower()
    if key in ALIASES:
        return ALIASES[key]
    underscored = key.replace(" ", "_")
    if underscored in ALIASES:
        return ALIASES[underscored]
    return key


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def fuse_detections(
    coco_dets: list[dict],
    spec_dets: list[dict],
    iou_thresh: float = 0.55,
    unknown_conf: float = 0.25,
    accept_conf: float = 0.35,
    conflict_margin: float = 0.12,
) -> list[dict]:
    """Fuse detections from COCO (Model A) and Specialized (Model B).

    Each input item: {"cls": str, "conf": float, "bbox": (x, y, w, h), "source": str}.
    Returns fused items: {"cls": str, "conf": float, "bbox": ..., "source": str,
                          "ambiguous": bool, "candidates": list[dict]}.

    Conflict & UNKNOWN policy:
    - Same canonical class across overlapping boxes -> keep higher-confidence box.
    - Conflicting classes with IoU >= iou_thresh:
        * If one exceeds the other by >= conflict_margin and >= accept_conf -> winner.
        * Otherwise -> emit cls="unknown" with both candidates recorded.
    - Standalone boxes with unknown_conf <= conf < accept_conf -> cls="unknown".
    - Boxes with conf < unknown_conf -> dropped.
    """
    norm_a = [{**d, "cls": normalize_label(d["cls"]), "source": d.get("source", "coco")}
              for d in coco_dets if d.get("conf", 0.0) >= unknown_conf]
    norm_b = [{**d, "cls": normalize_label(d["cls"]), "source": d.get("source", "specialized")}
              for d in spec_dets if d.get("conf", 0.0) >= unknown_conf]

    used_b: set[int] = set()
    fused: list[dict] = []

    for da in norm_a:
        best_j = -1
        best_iou = 0.0
        for j, db in enumerate(norm_b):
            if j in used_b:
                continue
            iou = bbox_iou(da["bbox"], db["bbox"])
            if iou >= iou_thresh and iou > best_iou:
                best_iou = iou
                best_j = j

        if best_j == -1:
            cls = da["cls"] if da["conf"] >= accept_conf else "unknown"
            fused.append({
                "cls": cls,
                "conf": float(da["conf"]),
                "bbox": tuple(int(v) for v in da["bbox"]),
                "source": da["source"],
                "ambiguous": cls == "unknown",
                "candidates": [{"cls": da["cls"], "conf": round(da["conf"], 4), "source": da["source"]}],
            })
            continue

        used_b.add(best_j)
        db = norm_b[best_j]
        cands = [
            {"cls": da["cls"], "conf": round(da["conf"], 4), "source": da["source"]},
            {"cls": db["cls"], "conf": round(db["conf"], 4), "source": db["source"]},
        ]

        if da["cls"] == db["cls"]:
            top = da if da["conf"] >= db["conf"] else db
            cls = top["cls"] if top["conf"] >= accept_conf else "unknown"
            fused.append({
                "cls": cls,
                "conf": float(top["conf"]),
                "bbox": tuple(int(v) for v in top["bbox"]),
                "source": "hybrid_agreed",
                "ambiguous": cls == "unknown",
                "candidates": cands,
            })
        else:
            hi, lo = (da, db) if da["conf"] >= db["conf"] else (db, da)
            margin = hi["conf"] - lo["conf"]
            if hi["conf"] >= accept_conf and margin >= conflict_margin:
                fused.append({
                    "cls": hi["cls"],
                    "conf": float(hi["conf"]),
                    "bbox": tuple(int(v) for v in hi["bbox"]),
                    "source": f"hybrid_{hi['source']}",
                    "ambiguous": False,
                    "candidates": cands,
                })
            else:
                fused.append({
                    "cls": "unknown",
                    "conf": float(hi["conf"]),
                    "bbox": tuple(int(v) for v in hi["bbox"]),
                    "source": "hybrid_conflict",
                    "ambiguous": True,
                    "candidates": cands,
                })

    for j, db in enumerate(norm_b):
        if j in used_b:
            continue
        cls = db["cls"] if db["conf"] >= accept_conf else "unknown"
        fused.append({
            "cls": cls,
            "conf": float(db["conf"]),
            "bbox": tuple(int(v) for v in db["bbox"]),
            "source": db["source"],
            "ambiguous": cls == "unknown",
            "candidates": [{"cls": db["cls"], "conf": round(db["conf"], 4), "source": db["source"]}],
        })

    # Intra-class NMS across unmatched/remaining detections of same class
    fused.sort(key=lambda x: -x["conf"])
    kept: list[dict] = []
    for item in fused:
        if any(
            k["cls"] == item["cls"] and bbox_iou(k["bbox"], item["bbox"]) >= 0.65
            for k in kept
        ):
            continue
        kept.append(item)
    return kept


class TemporalLabelStabilizer:
    """Confidence-weighted sliding-window label voting per camera-local track ID.

    Prevents single-frame class jitter (e.g., cup <-> mug) and falls back to
    'unknown' when cumulative evidence lacks clear margin or confidence.
    """

    def __init__(self, window_size: int = 5, accept_conf: float = 0.35,
                 margin_ratio: float = 0.15):
        self.window_size = max(1, int(window_size))
        self.accept_conf = accept_conf
        self.margin_ratio = margin_ratio
        self._history: dict[int, deque[tuple[str, float]]] = {}

    def update(self, track_id: int, raw_cls: str, conf: float) -> tuple[str, float]:
        buf = self._history.setdefault(track_id, deque(maxlen=self.window_size))
        buf.append((raw_cls, float(conf)))

        scores: dict[str, float] = {}
        confs_by_cls: dict[str, list[float]] = {}
        for c, cf in buf:
            scores[c] = scores.get(c, 0.0) + cf
            confs_by_cls.setdefault(c, []).append(cf)

        ordered = sorted(scores.items(), key=lambda kv: -kv[1])
        top_cls, top_score = ordered[0]
        total = sum(scores.values()) or 1.0
        mean_top_conf = sum(confs_by_cls[top_cls]) / len(confs_by_cls[top_cls])

        if top_cls == "unknown" or mean_top_conf < self.accept_conf:
            return "unknown", round(mean_top_conf, 4)

        if len(ordered) > 1:
            second_cls, second_score = ordered[1]
            if second_cls != "unknown" and (top_score - second_score) / total < self.margin_ratio:
                return "unknown", round(mean_top_conf, 4)

        return top_cls, round(mean_top_conf, 4)

    def reset(self, track_id: int | None = None) -> None:
        if track_id is None:
            self._history.clear()
        else:
            self._history.pop(track_id, None)


def to_detection(fused_item: dict, stabilized_cls: str | None = None,
                 stabilized_conf: float | None = None) -> Detection:
    return Detection(
        cls=stabilized_cls or fused_item["cls"],
        conf=float(stabilized_conf if stabilized_conf is not None else fused_item["conf"]),
        bbox=tuple(int(v) for v in fused_item["bbox"]),
    )
