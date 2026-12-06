
"""Compare ECHO model configurations using validation data only."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import CLASSES, load_split_arrays
from model import make_learned_model
from train import metrics_block

THRESHOLD = 0.60

def runtime_predictions(model, X):
    probabilities = model.predict_proba(X)
    indices = np.argmax(probabilities, axis=1)

    predictions = model.classes_[indices].astype(str)
    confidence = probabilities[np.arange(len(X)), indices]

    uncertain = (confidence < THRESHOLD) & (predictions != "UNKNOWN")
    predictions[uncertain] = "UNKNOWN"

    return predictions


def main():
    z, masks, _ = load_split_arrays()

    X_train = z["X"][masks["train"]]
    y_train = z["y"][masks["train"]]
    X_val = z["X"][masks["val"]]
    y_val = z["y"][masks["val"]]

    experiments = [
        ("A_current", None, 0.10),
        ("B_regularized", 5, 0.10),
        ("C_conservative", 3, 0.05),
    ]

    print(f"Training: {len(y_train)} | Validation: {len(y_val)}")
    print(f"Runtime confidence threshold: {THRESHOLD}\n")

    for name, depth, rate in experiments:
        model = make_learned_model(
            max_depth=depth,
            learning_rate=rate,
        )

        model.fit(X_train, y_train)
        predictions = runtime_predictions(model, X_val)
        result = metrics_block(y_val, predictions, CLASSES)

        print(
            f"{name}: "
            f"accuracy={result['accuracy']:.3f} | "
            f"macro-F1={result['macro_f1']:.3f}"
        )


if __name__ == "__main__":
    main()
