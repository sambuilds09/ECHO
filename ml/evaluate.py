
"""Evaluate ECHO model artifacts using live-inference threshold logic."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import CLASSES, load_split_arrays
from model import RuleBaseline
from train import ARTIFACT_DIR, metrics_block


def threshold_predictions(clf, X, threshold):
    """Mirror EchoEventModel.classify() confidence handling."""
    probabilities = clf.predict_proba(X)
    best_indices = np.argmax(probabilities, axis=1)

    predictions = clf.classes_[best_indices].astype(str).copy()
    confidences = probabilities[np.arange(len(X)), best_indices]

    rejected = (confidences < threshold) & (predictions != "UNKNOWN")
    predictions[rejected] = "UNKNOWN"

    return predictions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=["val", "test"])
    ap.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    ap.add_argument("--threshold", type=float, default=0.60)
    args = ap.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        ap.error("--threshold must be between 0 and 1")

    artifact_dir = Path(args.artifact_dir)

    z, masks, _ = load_split_arrays()
    X, y = z["X"][masks[args.part]], z["y"][masks[args.part]]

    clf = joblib.load(artifact_dir / "model.joblib")
    base = RuleBaseline()

    baseline_predictions = base.predict(X)
    model_predictions = threshold_predictions(
        clf, X, args.threshold
    )

    mb = metrics_block(y, baseline_predictions, CLASSES)
    mm = metrics_block(y, model_predictions, CLASSES)

    print(f"Artifact: {artifact_dir}")
    print(f"Threshold: {args.threshold:.2f}")
    print(f"== {args.part} split ({len(y)} sequences, synthetic data) ==")

    print(f"{'class':<20}{'base-F1':>9}{'model-F1':>10}{'support':>9}")
    for c in CLASSES:
        print(
            f"{c:<20}"
            f"{mb['per_class'][c]['f1']:>9.3f}"
            f"{mm['per_class'][c]['f1']:>10.3f}"
            f"{mm['per_class'][c]['support']:>9}"
        )

    print(f"{'ACCURACY':<20}{mb['accuracy']:>9.3f}{mm['accuracy']:>10.3f}")
    print(f"{'MACRO F1':<20}{mb['macro_f1']:>9.3f}{mm['macro_f1']:>10.3f}")

    print("\nconfusion matrix (rows=true, cols=pred, model):")
    labels = mm["confusion_matrix"]["labels"]
    short = [label[:6] for label in labels]

    print(" " * 8 + "".join(f"{label:>7}" for label in short))
    for label, row in zip(short, mm["confusion_matrix"]["matrix"]):
        print(f"{label:>8}" + "".join(f"{value:>7}" for value in row))

    print("\nNOTE: synthetic-scenario evaluation, not a real-world accuracy claim.")


if __name__ == "__main__":
    main()
