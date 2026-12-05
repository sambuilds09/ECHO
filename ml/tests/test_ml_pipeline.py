"""ML pipeline tests: dataset schema/parsing, features, split hygiene,
baseline, training, serialization, loading, inference, UNKNOWN threshold.

Uses a SMALL freshly-generated dataset in a tmp dir (fast, hermetic) — the
shipped artifact in models/ is validated separately by backend tests.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset import (CLASSES, GENERATORS, generate_dataset, build_features,
                     load_sequences, load_split_arrays)
from features import extract_features, FEATURE_NAMES
from model import RuleBaseline, make_learned_model


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("echo_ml")
    meta = generate_dataset(per_class=30, n_sessions=12, seed=7, out_dir=d)
    build_features(data_dir=d)
    return d, meta


# ---------------------------------------------------- 1. dataset parsing ----
def test_dataset_schema_and_parsing(tiny_dataset):
    d, meta = tiny_dataset
    assert meta["total_sequences"] == 30 * len(CLASSES)
    assert meta["synthetic"] is True            # never mislabel synthetic data
    seqs = list(load_sequences(d))
    assert len(seqs) == 300
    s = seqs[0]
    for key in ("sequence_id", "camera_id", "session_id", "frames", "label"):
        assert key in s
    assert s["metadata"]["synthetic"] is True
    fr = s["frames"][0]
    for key in ("timestamp", "track_id", "class", "x", "y", "width", "height",
                "center_x", "center_y"):
        assert key in fr
    assert set(q["label"] for q in seqs) == set(CLASSES)


# -------------------------------------------------- 2. feature generation ---
def test_feature_vector_contract(tiny_dataset):
    d, _ = tiny_dataset
    seq = next(load_sequences(d))
    v = extract_features(seq)
    assert v.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(v))
    # empty sequence -> all-zeros vector, no crash
    empty = extract_features({"frames": [], "frame_w": 640, "frame_h": 360})
    assert empty.shape == v.shape and not empty.any()


# ------------------------------------------------------- 3. dataset split ---
def test_split_has_no_session_leakage(tiny_dataset):
    d, _ = tiny_dataset
    z, masks, splits = load_split_arrays(d)
    tr = set(z["session_ids"][masks["train"]])
    va = set(z["session_ids"][masks["val"]])
    te = set(z["session_ids"][masks["test"]])
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert "session" in splits["strategy"]
    # every sequence lands in exactly one part
    total = masks["train"].sum() + masks["val"].sum() + masks["test"].sum()
    assert total == len(z["y"])


# -------------------------------------------------- 4. baseline classifier --
def test_baseline_beats_chance(tiny_dataset):
    d, _ = tiny_dataset
    z, masks, _ = load_split_arrays(d)
    preds = RuleBaseline().predict(z["X"][masks["test"]])
    acc = float(np.mean(preds == z["y"][masks["test"]]))
    assert acc > 2.0 / len(CLASSES)   # far above 10% chance


# ------------------------------- 5-8. train, serialize, load, inference -----
def test_train_save_load_infer_roundtrip(tiny_dataset, tmp_path):
    d, _ = tiny_dataset
    z, masks, _ = load_split_arrays(d)
    clf = make_learned_model(seed=7)
    clf.fit(z["X"][masks["train"]], z["y"][masks["train"]])
    acc = float(np.mean(clf.predict(z["X"][masks["test"]]) == z["y"][masks["test"]]))
    assert acc > 0.7    # learnable even on the tiny set

    # serialize a complete artifact dir
    import joblib
    art = tmp_path / "artifact"
    art.mkdir()
    joblib.dump(clf, art / "model.joblib")
    (art / "classes.json").write_text(json.dumps(
        {"classes": CLASSES, "event_type_map": {c: c.lower() for c in CLASSES}}))
    (art / "feature_schema.json").write_text(json.dumps(
        {"feature_names": FEATURE_NAMES, "version": "features_v1"}))

    from inference import EchoEventModel
    m = EchoEventModel.load(art, threshold=0.5)
    assert m is not None
    seq = next(s for s in load_sequences(d) if s["label"] == "OBJECT_LEFT_BEHIND")
    out = m.classify(seq)
    assert out["model"] == "echo_event_model"
    assert out["event_type"] in CLASSES
    assert 0.0 <= out["confidence"] <= 1.0
    assert out["object_classes"] and "person" not in out["object_classes"]


# -------------------------------------------------- 9. UNKNOWN threshold ----
def test_unknown_threshold_demotes_low_confidence(tiny_dataset, tmp_path):
    d, _ = tiny_dataset
    from inference import EchoEventModel

    class FakeClf:
        classes_ = np.array(CLASSES)
        def predict_proba(self, X):
            p = np.full((len(X), len(CLASSES)), 0.05)
            p[:, 2] = 0.55        # top class below threshold 0.6
            return p / p.sum(axis=1, keepdims=True)

    m = EchoEventModel(FakeClf(), CLASSES, {c: c.lower() for c in CLASSES},
                       threshold=0.60)
    seq = next(load_sequences(d))
    out = m.classify(seq)
    assert out["event_type"] == "UNKNOWN"
    assert out["below_threshold"] is True
    assert out["candidate"]["event_type"] == CLASSES[2]
    # permissive threshold keeps the class
    m2 = EchoEventModel(FakeClf(), CLASSES, {c: c.lower() for c in CLASSES},
                        threshold=0.30)
    assert m2.classify(seq)["event_type"] == CLASSES[2]


def test_load_refuses_on_feature_drift(tmp_path):
    """Artifact whose feature schema doesn't match code -> load returns None
    (refuse to run silently wrong) rather than raising."""
    import joblib
    art = tmp_path / "bad"
    art.mkdir()
    joblib.dump(RuleBaseline(), art / "model.joblib")
    (art / "classes.json").write_text(json.dumps({"classes": CLASSES,
                                                  "event_type_map": {}}))
    (art / "feature_schema.json").write_text(json.dumps(
        {"feature_names": ["something_else"], "version": "v0"}))
    from inference import EchoEventModel
    assert EchoEventModel.load(art) is None
