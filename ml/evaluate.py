"""Evaluate the saved ECHO Event Model artifact on the held-out test split.

    python3 ml/evaluate.py [--part test|val]

Prints accuracy / macro-F1 / per-class metrics / confusion matrix from a
fresh inference run (not the numbers cached at training time), so the
artifact on disk is what is actually being measured.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import CLASSES, load_split_arrays
from model import RuleBaseline
from train import ARTIFACT_DIR, metrics_block


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=["val", "test"])
    args = ap.parse_args()

    z, masks, _ = load_split_arrays()
    X, y = z["X"][masks[args.part]], z["y"][masks[args.part]]

    clf = joblib.load(ARTIFACT_DIR / "model.joblib")
    base = RuleBaseline()

    mb = metrics_block(y, base.predict(X), CLASSES)
    mm = metrics_block(y, clf.predict(X), CLASSES)

    print(f"== {args.part} split ({len(y)} sequences, synthetic data) ==")
    print(f"{'class':<20}{'base-F1':>9}{'model-F1':>10}{'support':>9}")
    for c in CLASSES:
        print(f"{c:<20}{mb['per_class'][c]['f1']:>9.3f}"
              f"{mm['per_class'][c]['f1']:>10.3f}"
              f"{mm['per_class'][c]['support']:>9}")
    print(f"{'ACCURACY':<20}{mb['accuracy']:>9.3f}{mm['accuracy']:>10.3f}")
    print(f"{'MACRO F1':<20}{mb['macro_f1']:>9.3f}{mm['macro_f1']:>10.3f}")
    print("\nconfusion matrix (rows=true, cols=pred, model):")
    labels = mm["confusion_matrix"]["labels"]
    short = [l[:6] for l in labels]
    print(" " * 8 + "".join(f"{s:>7}" for s in short))
    for lab, row in zip(short, mm["confusion_matrix"]["matrix"]):
        print(f"{lab:>8}" + "".join(f"{v:>7}" for v in row))
    print("\nNOTE: synthetic-scenario evaluation — not a real-world claim.")


if __name__ == "__main__":
    main()
