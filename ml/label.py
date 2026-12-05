"""Human labelling tool for real recorded sequences (data/training/raw/).

GROUND-TRUTH DISCIPLINE
-----------------------
Labels are assigned by a HUMAN who watched the recording. This tool will
never auto-fill a label, and model predictions are never written as labels.
(`--suggest` shows the current model's opinion clearly marked as
"model suggestion — NOT ground truth"; it is display-only.)

Usage:
    python3 ml/label.py --list                      # unlabelled + labelled
    python3 ml/label.py --show real_sess01_001      # per-track summary
    python3 ml/label.py --label real_sess01_001 OBJECT_LEFT_BEHIND \
            --notes "bag left by chair, person exits left"
    python3 ml/label.py --label real_sess01_002 UNKNOWN \
            --notes "person walks past bag, no interaction completed"

Valid classes (UNKNOWN is a legitimate label — do not force uncertain
sequences into a class):
    PERSON_ENTERED PERSON_EXITED OBJECT_MOVED OBJECT_LEFT_BEHIND
    OBJECT_PICKED_UP OBJECT_DROPPED CROWD_FORMED CROWD_DISPERSED
    OBJECT_STATIONARY UNKNOWN
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import CLASSES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "training" / "raw"
LABELS_CSV = RAW_DIR / "labels_real.csv"


def _load(seq_id: str) -> tuple[Path, dict]:
    path = RAW_DIR / f"{seq_id}.json"
    if not path.exists():
        raise SystemExit(f"no such sequence: {path}")
    return path, json.loads(path.read_text())


def _track_summary(seq: dict) -> list[str]:
    tracks: dict[int, list] = {}
    for f in seq["frames"]:
        tracks.setdefault(f["track_id"], []).append(f)
    lines = []
    for tid, obs in sorted(tracks.items()):
        obs.sort(key=lambda o: o["timestamp"])
        path = sum(math.hypot(b["center_x"] - a["center_x"],
                              b["center_y"] - a["center_y"])
                   for a, b in zip(obs, obs[1:]))
        lines.append(f"  track {tid:>3} {obs[0]['class']:<10} "
                     f"{obs[0]['timestamp']:6.1f}s -> {obs[-1]['timestamp']:6.1f}s  "
                     f"{len(obs):>4} obs  path {path:6.0f}px  "
                     f"start ({obs[0]['center_x']:.0f},{obs[0]['center_y']:.0f}) "
                     f"end ({obs[-1]['center_x']:.0f},{obs[-1]['center_y']:.0f})")
    return lines


def cmd_list():
    rows = []
    for p in sorted(RAW_DIR.glob("*.json")):
        s = json.loads(p.read_text())
        rows.append((s["sequence_id"], s.get("session_id", "?"),
                     s.get("label") or "(unlabelled)",
                     len(s.get("frames", [])),
                     s.get("metadata", {}).get("notes", "")[:40]))
    if not rows:
        print(f"no recorded sequences in {RAW_DIR}")
        print("record some first: cd edge && python3 record_sequences.py --help")
        return
    print(f"{'sequence_id':<28}{'session':<16}{'label':<20}{'obs':>5}  notes")
    for r in rows:
        print(f"{r[0]:<28}{r[1]:<16}{r[2]:<20}{r[3]:>5}  {r[4]}")
    n_unlab = sum(1 for r in rows if r[2] == "(unlabelled)")
    print(f"\n{len(rows)} sequences, {n_unlab} unlabelled")


def cmd_show(seq_id: str, suggest: bool):
    _, seq = _load(seq_id)
    dur = max((f["timestamp"] for f in seq["frames"]), default=0)
    print(f"{seq_id}: session={seq.get('session_id')} source={seq.get('source')} "
          f"res={seq.get('resolution')} dur={dur:.1f}s label={seq.get('label')}")
    for line in _track_summary(seq):
        print(line)
    if suggest:
        from inference import EchoEventModel
        m = EchoEventModel.load()
        if m is None:
            print("  (model unavailable — no suggestion)")
        else:
            out = m.classify(seq)
            print(f"  model suggestion — NOT ground truth: "
                  f"{out['event_type']} ({out['confidence']:.2f})")


def cmd_label(seq_id: str, label: str, notes: str):
    label = label.upper()
    if label not in CLASSES:
        raise SystemExit(f"invalid class '{label}'. Valid: {', '.join(CLASSES)}")
    path, seq = _load(seq_id)
    if seq.get("metadata", {}).get("synthetic", True):
        raise SystemExit(f"{seq_id} is not marked synthetic:false — "
                         f"only real recorded sequences belong in raw/")
    seq["label"] = label
    seq.setdefault("metadata", {})
    seq["metadata"]["labeled_by"] = "human"
    seq["metadata"]["labeled_at_unix"] = time.time()
    if notes:
        seq["metadata"]["label_notes"] = notes
    path.write_text(json.dumps(seq))

    # maintain the flat index
    rows = {}
    if LABELS_CSV.exists():
        with LABELS_CSV.open() as fh:
            for r in csv.DictReader(fh):
                rows[r["sequence_id"]] = r
    rows[seq_id] = {"sequence_id": seq_id, "label": label,
                    "session_id": seq.get("session_id", "?"),
                    "camera_id": seq.get("camera_id", "?"),
                    "synthetic": "false", "labeled_by": "human",
                    "notes": notes}
    with LABELS_CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["sequence_id", "label", "session_id",
                                           "camera_id", "synthetic",
                                           "labeled_by", "notes"])
        w.writeheader()
        w.writerows(rows.values())
    print(f"labelled {seq_id} = {label} (by human)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--show", metavar="SEQ_ID")
    ap.add_argument("--suggest", action="store_true",
                    help="with --show: display the model's opinion, clearly "
                         "marked as NOT ground truth")
    ap.add_argument("--label", nargs=2, metavar=("SEQ_ID", "CLASS"))
    ap.add_argument("--notes", default="")
    args = ap.parse_args()
    if args.list:
        cmd_list()
    elif args.show:
        cmd_show(args.show, args.suggest)
    elif args.label:
        cmd_label(args.label[0], args.label[1], args.notes)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
