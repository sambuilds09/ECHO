"""Dataset preparation, annotation validation, and leakage-free splitting for
ECHO's specialized everyday-object YOLO detector.

Supports merging one or more Kaggle YOLO-format datasets into a clean,
configurable Ultralytics YOLO dataset (`images/{train,val,test}`,
`labels/{train,val,test}`, `data.yaml`, `manifest.json`):
- Maps raw class names via `ml/everyday_taxonomy.json` aliases
- Excludes COCO classes by default so the specialized detector complements
  (never collides with) the untouched COCO foundation model
- Validates image readability & normalized YOLO bounding boxes
- Prevents train/val/test leakage using SHA-256 exact dedup, 64-bit dHash
  near-duplicate clustering, and filename session/burst grouping
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_TAXONOMY = Path(__file__).resolve().parent / "everyday_taxonomy.json"


def load_taxonomy(path: Path = DEFAULT_TAXONOMY) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_image_hashes(img_path: Path) -> tuple[str, int]:
    """Return (sha256_hex, 64bit_dhash) for exact and near-duplicate checks."""
    raw = img_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    with Image.open(img_path) as im:
        im.verify()
    with Image.open(img_path) as im:
        gray = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        px = list(gray.getdata())
    bits = 0
    for row in range(8):
        base = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if px[base + col] > px[base + col + 1] else 0)
    return sha, bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def validate_yolo_label_lines(
    label_path: Path,
    num_raw_classes: int,
    min_box_area: float = 1e-5,
) -> tuple[bool, list[str], list[tuple[int, float, float, float, float]]]:
    """Validate YOLO `.txt` annotation syntax and geometry without fabricating boxes."""
    if not label_path.exists():
        return False, ["missing_label_file"], []
    text = label_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return False, ["empty_label_file"], []

    boxes: list[tuple[int, float, float, float, float]] = []
    reasons: list[str] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            reasons.append(f"line_{line_no}:expected_5_cols_got_{len(parts)}")
            continue
        try:
            cid = int(parts[0])
            xc, yc, w, h = [float(v) for v in parts[1:]]
        except ValueError:
            reasons.append(f"line_{line_no}:non_numeric")
            continue
        if cid < 0 or (num_raw_classes > 0 and cid >= num_raw_classes):
            reasons.append(f"line_{line_no}:class_id_out_of_range_{cid}")
            continue
        if not all(math.isfinite(v) for v in (xc, yc, w, h)):
            reasons.append(f"line_{line_no}:non_finite")
            continue
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            reasons.append(f"line_{line_no}:coords_out_of_unit_bounds")
            continue
        if w * h < min_box_area:
            reasons.append(f"line_{line_no}:degenerate_area")
            continue
        boxes.append((cid, xc, yc, w, h))

    return (len(boxes) > 0 and len(reasons) == 0), reasons, boxes


def _parse_source_names(src_dir: Path) -> list[str]:
    for cand in ("data.yaml", "dataset.yaml"):
        yp = src_dir / cand
        if yp.exists():
            data = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
            names = data.get("names")
            if isinstance(names, dict):
                return [str(names[k]) for k in sorted(names.keys(), key=int)]
            if isinstance(names, list):
                return [str(n) for n in names]
    classes_txt = src_dir / "classes.txt"
    if classes_txt.exists():
        return [l.strip() for l in classes_txt.read_text(encoding="utf-8").splitlines() if l.strip()]
    raise FileNotFoundError(f"No data.yaml/dataset.yaml/classes.txt found in {src_dir}")


def _discover_image_label_pairs(src_dir: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for img in sorted(src_dir.rglob("*")):
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
            continue
        # Map .../images/<split>/<stem>.jpg -> .../labels/<split>/<stem>.txt
        parts = list(img.parts)
        label_cand = None
        if "images" in parts:
            idx = len(parts) - 1 - parts[::-1].index("images")
            lparts = parts[:idx] + ["labels"] + parts[idx + 1:]
            label_cand = Path(*lparts).with_suffix(".txt")
        if label_cand is None or not label_cand.exists():
            sibling = img.with_suffix(".txt")
            label_cand = sibling
        pairs.append((img, label_cand))
    return pairs


def _burst_stem(stem: str) -> str:
    """Group sequential video/burst frames (e.g. desk_001, desk_002) together."""
    cleaned = re.sub(r"([_-]frame)?[_-]?\d+$", "", stem, flags=re.IGNORECASE)
    cleaned = re.sub(r"\.rf\.[a-f0-9]+$", "", cleaned, flags=re.IGNORECASE)
    return cleaned or stem


def prepare_dataset(
    sources: list[dict | str | Path],
    out_dir: str | Path,
    taxonomy_path: Path = DEFAULT_TAXONOMY,
    target_classes: list[str] | None = None,
    include_coco: bool = False,
    train_ratio: float = 0.75,
    val_ratio: float = 0.15,
    test_ratio: float = 0.10,
    seed: int = 42,
    min_box_area: float = 1e-5,
    near_dup_hamming: int = 4,
    dry_run: bool = False,
) -> dict:
    """Validate, remap, deduplicate, and split Kaggle YOLO sources into `out_dir`."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-4:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    tax = load_taxonomy(taxonomy_path)
    aliases: dict[str, str] = {k.lower(): v.lower() for k, v in (tax.get("aliases") or {}).items()}
    coco_set = {c.lower() for c in (tax.get("coco_classes") or [])}
    allowed_classes = (
        [c.strip().lower() for c in target_classes if c.strip()]
        if target_classes
        else [c.lower() for c in (tax.get("specialized_classes") or [])]
    )
    if not include_coco:
        allowed_classes = [c for c in allowed_classes if c not in coco_set]
    class_to_id = {c: i for i, c in enumerate(allowed_classes)}

    rejected: list[dict] = []
    valid_records: list[dict] = []
    seen_sha: dict[str, str] = {}
    license_notes: list[dict] = []

    for src in sources:
        if isinstance(src, (str, Path)):
            src_dir = Path(src)
            src_name = src_dir.name
            src_license = "verify_on_kaggle"
        else:
            src_dir = Path(src["path"])
            src_name = src.get("name", src_dir.name)
            src_license = src.get("license", "verify_on_kaggle")
        license_notes.append({"source": src_name, "path": str(src_dir), "license": src_license})

        raw_names = _parse_source_names(src_dir)
        raw_map: dict[int, int] = {}
        for raw_id, raw_name in enumerate(raw_names):
            norm = raw_name.strip().lower()
            norm = aliases.get(norm, aliases.get(norm.replace(" ", "_"), norm))
            if norm in class_to_id:
                raw_map[raw_id] = class_to_id[norm]

        pairs = _discover_image_label_pairs(src_dir)
        for img_path, lbl_path in pairs:
            try:
                sha, dhash = compute_image_hashes(img_path)
            except Exception as exc:
                rejected.append({"image": str(img_path), "reasons": [f"unreadable_image:{exc}"]})
                continue

            if sha in seen_sha:
                rejected.append({"image": str(img_path), "reasons": [f"exact_duplicate_of:{seen_sha[sha]}"]})
                continue

            ok, reasons, raw_boxes = validate_yolo_label_lines(
                lbl_path, num_raw_classes=len(raw_names), min_box_area=min_box_area,
            )
            if not ok:
                rejected.append({"image": str(img_path), "reasons": reasons})
                continue

            remapped = []
            for cid, xc, yc, w, h in raw_boxes:
                if cid in raw_map:
                    remapped.append((raw_map[cid], xc, yc, w, h))
            if not remapped:
                rejected.append({"image": str(img_path), "reasons": ["no_target_classes_after_remap"]})
                continue

            seen_sha[sha] = str(img_path)
            valid_records.append({
                "source": src_name,
                "img_path": img_path,
                "sha256": sha,
                "dhash": dhash,
                "burst_group": f"{src_name}:{_burst_stem(img_path.stem)}",
                "boxes": remapped,
            })

    # Cluster near-duplicate images + same burst_group via union-find so splits never leak
    n = len(valid_records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_burst: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(valid_records):
        by_burst[rec["burst_group"]].append(idx)
    for idxs in by_burst.values():
        for k in idxs[1:]:
            union(idxs[0], k)

    if near_dup_hamming >= 0 and n <= 20000:
        for i in range(n):
            di = valid_records[i]["dhash"]
            for j in range(i + 1, n):
                if find(i) != find(j) and hamming_distance(di, valid_records[j]["dhash"]) <= near_dup_hamming:
                    union(i, j)

    clusters: dict[int, list[dict]] = defaultdict(list)
    for idx, rec in enumerate(valid_records):
        clusters[find(idx)].append(rec)

    cluster_list = list(clusters.values())
    rng = random.Random(seed)
    rng.shuffle(cluster_list)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    total_imgs = max(1, n)
    targets = {
        "train": train_ratio * total_imgs,
        "val": val_ratio * total_imgs,
        "test": test_ratio * total_imgs,
    }
    for cl in cluster_list:
        # Place entire cluster into whichever split is furthest below its target
        best_split = max(
            ("train", "val", "test"),
            key=lambda s: targets[s] - len(splits[s]),
        )
        splits[best_split].extend(cl)

    # Leakage verification
    split_shas = {s: {r["sha256"] for r in recs} for s, recs in splits.items()}
    exact_overlap = (
        len(split_shas["train"] & split_shas["val"])
        + len(split_shas["train"] & split_shas["test"])
        + len(split_shas["val"] & split_shas["test"])
    )
    split_groups = {s: {r["burst_group"] for r in recs} for s, recs in splits.items()}
    group_overlap = (
        len(split_groups["train"] & split_groups["val"])
        + len(split_groups["train"] & split_groups["test"])
        + len(split_groups["val"] & split_groups["test"])
    )
    if exact_overlap > 0 or group_overlap > 0:
        raise RuntimeError(f"Leakage detected: exact={exact_overlap}, group={group_overlap}")

    class_counts: dict[str, dict[str, int]] = {
        c: {"train": 0, "val": 0, "test": 0} for c in allowed_classes
    }
    out_path = Path(out_dir)
    if not dry_run:
        for s in ("train", "val", "test"):
            (out_path / "images" / s).mkdir(parents=True, exist_ok=True)
            (out_path / "labels" / s).mkdir(parents=True, exist_ok=True)

    for s, recs in splits.items():
        for idx, rec in enumerate(recs):
            for cid, *_ in rec["boxes"]:
                class_counts[allowed_classes[cid]][s] += 1
            if not dry_run:
                stem = f"{s}_{idx:06d}_{rec['sha256'][:8]}"
                dst_img = out_path / "images" / s / f"{stem}{rec['img_path'].suffix.lower()}"
                dst_lbl = out_path / "labels" / s / f"{stem}.txt"
                shutil.copy2(rec["img_path"], dst_img)
                lines = [f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"
                         for cid, xc, yc, w, h in rec["boxes"]]
                dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Keep only classes that actually have >=1 box or preserve configured order
    data_yaml = {
        "path": str(out_path.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(allowed_classes),
        "names": {i: c for i, c in enumerate(allowed_classes)},
    }
    manifest = {
        "out_dir": str(out_path.resolve()),
        "dry_run": dry_run,
        "seed": seed,
        "include_coco": include_coco,
        "classes": allowed_classes,
        "splits": {s: len(recs) for s, recs in splits.items()},
        "total_valid_images": len(valid_records),
        "total_rejected": len(rejected),
        "rejected_sample": rejected[:25],
        "class_box_counts": class_counts,
        "leakage_check": {
            "passed": True,
            "exact_hash_overlap": exact_overlap,
            "burst_group_overlap": group_overlap,
            "clusters_count": len(cluster_list),
        },
        "sources": license_notes,
    }
    if not dry_run:
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
        (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def main():
    ap = argparse.ArgumentParser(description="Prepare & validate YOLO everyday-object dataset")
    ap.add_argument("--sources", nargs="+", required=True, help="Kaggle YOLO dataset directories")
    ap.add_argument("--out-dir", required=True, help="Output directory for prepared YOLO dataset")
    ap.add_argument("--taxonomy", default=str(DEFAULT_TAXONOMY))
    ap.add_argument("--classes", default="", help="Optional comma-separated target classes")
    ap.add_argument("--include-coco", action="store_true")
    ap.add_argument("--train-ratio", type=float, default=0.75)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--test-ratio", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cls_list = [c.strip() for c in args.classes.split(",") if c.strip()] or None
    manifest = prepare_dataset(
        sources=args.sources,
        out_dir=args.out_dir,
        taxonomy_path=Path(args.taxonomy),
        target_classes=cls_list,
        include_coco=args.include_coco,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "rejected_sample"}, indent=2))


if __name__ == "__main__":
    main()
