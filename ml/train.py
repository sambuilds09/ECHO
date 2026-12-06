"""Train the ECHO Event Model.

Usage (from repo root or ml/):
    python3 ml/dataset.py          # 1) generate synthetic dataset + features
    python3 ml/train.py            # 2) baseline vs learned model + artifacts
    python3 ml/evaluate.py         # 3) re-evaluate saved artifact on test set

Artifacts -> models/echo_event_model/
    model.joblib          trained sklearn classifier
    classes.json          class list + event_type mapping
    feature_schema.json   ordered feature names + extraction contract version
    metrics.json          REAL evaluation numbers (val + test, baseline + model)
    config.json           resolved training configuration
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import CLASSES, TRAINING_DIR, load_split_arrays
from features import FEATURE_NAMES
from model import RuleBaseline, make_learned_model

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT / "models" / "echo_event_model"

# Maps the model's class vocabulary to ECHO's stored lowercase event types.
EVENT_TYPE_MAP = {
    "PERSON_ENTERED": "object_appeared",       # covered by deterministic rule
    "PERSON_EXITED": "object_last_seen",       # covered by deterministic rule
    "OBJECT_MOVED": "object_moved",
    "OBJECT_LEFT_BEHIND": "object_left_behind",
    "OBJECT_PICKED_UP": "object_picked_up",
    "OBJECT_DROPPED": "object_dropped",
    "CROWD_FORMED": "crowd_formed",            # covered by deterministic rule
    "CROWD_DISPERSED": "crowd_dispersed",      # covered by deterministic rule
    "OBJECT_STATIONARY": "object_stationary",
    "UNKNOWN": None,                           # never stored as an event
}


def metrics_block(y_true, y_pred, classes) -> dict:
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_recall_fscore_support)
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0)
    macro_f1 = float(f1_score(y_true, y_pred, labels=classes,
                              average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    return {
        "accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4),
        "per_class": {c: {"precision": round(float(pi), 4),
                          "recall": round(float(ri), 4),
                          "f1": round(float(fi), 4), "support": int(si)}
                      for c, pi, ri, fi, si in zip(classes, p, r, f1, support)},
        "confusion_matrix": {"labels": classes, "matrix": cm.tolist()},
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="synthetic",
                    choices=["synthetic", "real", "both"],
                    help="synthetic (default) | real (human-labelled raw/) | "
                         "both (synthetic + real train, REAL val/test)")
    ap.add_argument("--out", default=None,
                    help="artifact dir (default: models/echo_event_model for "
                         "synthetic, models/echo_event_model_real otherwise)")
    args = ap.parse_args()

    if args.data == "synthetic":
        return train_synthetic(Path(args.out) if args.out else ARTIFACT_DIR)
    return train_real(args.data, Path(args.out) if args.out else
                      ARTIFACT_DIR.parent / "echo_event_model_real")


def train_real(mode: str, out_dir: Path):
    """Train/evaluate on human-labelled REAL sequences (optionally with
    synthetic pretraining data mixed into TRAIN only). Validation and test
    are ALWAYS real, from held-out sessions. Refuses honestly when the real
    dataset is too small."""
    from dataset import build_real_arrays
    try:
        Xr, yr, _, masks, split_doc, summary = build_real_arrays()
    except RuntimeError as exc:
        print(f"REFUSED: {exc}")
        raise SystemExit(2)

    tr_X, tr_y = Xr[masks["train"]], yr[masks["train"]]
    composition = {"real_train": int(len(tr_y)),
                   "real_val": int(masks["val"].sum()),
                   "real_test": int(masks["test"].sum()),
                   "synthetic_train": 0}
    if mode == "both":
        z, smasks, _ = load_split_arrays()
        tr_X = np.vstack([z["X"][smasks["train"]], tr_X])
        tr_y = np.concatenate([z["y"][smasks["train"]], tr_y])
        composition["synthetic_train"] = int(smasks["train"].sum())

    print(f"real dataset: {summary['n_labelled']} labelled sequences, "
          f"{summary['n_sessions']} sessions, classes={summary['per_class']}")
    print(f"training composition: {composition}")

    base = RuleBaseline()
    clf = make_learned_model(max_depth=3, learning_rate=0.05)
    t0 = time.time()
    clf.fit(tr_X, tr_y)
    train_s = time.time() - t0

    out = {"DATA_DISCLAIMER":
           "Preliminary evaluation on a limited real-camera dataset — "
           "not a production-grade accuracy claim.",
           "mode": mode, "composition": composition,
           "real_summary": summary, "split": split_doc}
    for part in ("val", "test"):
        Xp, yp = Xr[masks[part]], yr[masks[part]]
        out[f"baseline_{part}"] = metrics_block(yp, base.predict(Xp), CLASSES)
        out[f"model_{part}"] = metrics_block(yp, clf.predict(Xp), CLASSES)
        print(f"{part}: baseline acc={out[f'baseline_{part}']['accuracy']:.3f} | "
              f"model acc={out[f'model_{part}']['accuracy']:.3f} "
              f"macroF1={out[f'model_{part}']['macro_f1']:.3f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_dir / "model.joblib")
    (out_dir / "classes.json").write_text(
        (ARTIFACT_DIR / "classes.json").read_text())
    (out_dir / "feature_schema.json").write_text(json.dumps({
        "feature_names": FEATURE_NAMES, "version": "features_v1",
        "contract": "ml/features.py::extract_features(sequence_dict)"}, indent=2))
    (out_dir / "config.json").write_text(json.dumps({
        "model_type": type(clf).__name__, "data_mode": mode,
        "composition": composition, "trained_at_unix": time.time(),
        "train_seconds": round(train_s, 2),
        "unknown_threshold_default": 0.60}, indent=2, default=str))
    (out_dir / "metrics.json").write_text(json.dumps(out, indent=2))
    print(f"artifacts -> {out_dir}")
    print("NOTE: to deploy this model, point ECHO_EVENT_MODEL_DIR at it "
          "(the default artifact in models/echo_event_model is unchanged).")


def train_synthetic(artifact_dir: Path = ARTIFACT_DIR):
    z, masks, splits = load_split_arrays()
    X, y = z["X"], z["y"]
    parts = {p: (X[m], y[m]) for p, m in masks.items()}
    print(f"dataset: {len(y)} sequences | train={len(parts['train'][1])} "
          f"val={len(parts['val'][1])} test={len(parts['test'][1])} "
          f"(split by session: {len(splits['train'])}/{len(splits['val'])}/"
          f"{len(splits['test'])} sessions)")

    # ---------------- baseline ----------------
    base = RuleBaseline()
    base_val = metrics_block(parts["val"][1], base.predict(parts["val"][0]), CLASSES)
    base_test = metrics_block(parts["test"][1], base.predict(parts["test"][0]), CLASSES)
    print(f"baseline  : val acc={base_val['accuracy']:.3f} macroF1={base_val['macro_f1']:.3f} | "
          f"test acc={base_test['accuracy']:.3f} macroF1={base_test['macro_f1']:.3f}")

    # ---------------- learned model ----------------
    clf = make_learned_model(max_depth=3, learning_rate=0.05)
    t0 = time.time()
    clf.fit(parts["train"][0], parts["train"][1])
    train_s = time.time() - t0
    model_val = metrics_block(parts["val"][1], clf.predict(parts["val"][0]), CLASSES)
    model_test = metrics_block(parts["test"][1], clf.predict(parts["test"][0]), CLASSES)
    print(f"model     : val acc={model_val['accuracy']:.3f} macroF1={model_val['macro_f1']:.3f} | "
          f"test acc={model_test['accuracy']:.3f} macroF1={model_test['macro_f1']:.3f} "
          f"(trained in {train_s:.1f}s)")

    # ---------------- artifacts ----------------
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, artifact_dir / "model.joblib")
    (artifact_dir / "classes.json").write_text(json.dumps({
        "classes": CLASSES, "event_type_map": EVENT_TYPE_MAP,
        "model_emits": [c for c, t in EVENT_TYPE_MAP.items()
                        if t and c.startswith("OBJECT_")],
    }, indent=2))
    (artifact_dir / "feature_schema.json").write_text(json.dumps({
        "feature_names": FEATURE_NAMES, "version": "features_v1",
        "contract": "ml/features.py::extract_features(sequence_dict)",
    }, indent=2))
    (artifact_dir / "config.json").write_text(json.dumps({
        "model_type": type(clf).__name__, "sklearn_params": clf.get_params(),
        "unknown_threshold_default": 0.60,
        "training_data": "data/training (synthetic, see metadata/dataset.json)",
        "trained_at_unix": time.time(), "train_seconds": round(train_s, 2),
    }, indent=2, default=str))
    (artifact_dir / "metrics.json").write_text(json.dumps({
        "DATA_DISCLAIMER": "All metrics measured on SYNTHETIC scenario sequences "
                           "(session-level split). They demonstrate learnability of "
                           "the temporal patterns, NOT real-world performance.",
        "n_train": int(len(parts["train"][1])), "n_val": int(len(parts["val"][1])),
        "n_test": int(len(parts["test"][1])),
        "baseline": {"name": base.name, "val": base_val, "test": base_test},
        "model": {"name": "echo_event_model_hgb_v1", "val": model_val,
                  "test": model_test},
    }, indent=2))
    print(f"artifacts -> {artifact_dir}")


if __name__ == "__main__":
    main()
