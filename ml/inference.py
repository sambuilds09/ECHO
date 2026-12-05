"""Runtime inference for the ECHO Event Model.

    from inference import EchoEventModel
    m = EchoEventModel.load()          # None if artifact/sklearn unavailable
    out = m.classify(sequence_dict)    # same schema as training sequences

Returns:
{
  "event_type": "OBJECT_LEFT_BEHIND" | ... | "UNKNOWN",
  "confidence": 0.91,                    # top-class probability
  "track_ids": [12, 13],                 # camera-local IDs only
  "object_classes": ["backpack"],
  "model": "echo_event_model",
  "model_version": "hgb_v1",
  "below_threshold": false,              # true when demoted to UNKNOWN
}

Uncertainty is never hidden: if the top probability is under the threshold
(default 0.60, env ECHO_EVENT_MODEL_THRESHOLD) the result is UNKNOWN with
below_threshold=true and the raw candidate kept in "candidate".
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from features import extract_features, FEATURE_NAMES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "models" / "echo_event_model"


class EchoEventModel:
    def __init__(self, clf, classes: list[str], event_type_map: dict,
                 threshold: float):
        self.clf = clf
        self.classes = classes
        self.event_type_map = event_type_map
        self.threshold = threshold

    # ------------------------------------------------------------ loading --
    @classmethod
    def load(cls, artifact_dir: Path | str | None = None,
             threshold: float | None = None) -> "EchoEventModel | None":
        """Best-effort load; returns None (never raises) when unavailable so
        callers can fall back to deterministic rules."""
        try:
            import joblib
            d = Path(artifact_dir or os.environ.get("ECHO_EVENT_MODEL_DIR", DEFAULT_DIR))
            clf = joblib.load(d / "model.joblib")
            meta = json.loads((d / "classes.json").read_text())
            schema = json.loads((d / "feature_schema.json").read_text())
            if schema["feature_names"] != FEATURE_NAMES:
                # feature contract drifted -> refuse to run silently wrong
                return None
            thr = threshold if threshold is not None else float(
                os.environ.get("ECHO_EVENT_MODEL_THRESHOLD", "0.60"))
            return cls(clf, meta["classes"], meta["event_type_map"], thr)
        except Exception:
            return None

    # ---------------------------------------------------------- inference --
    def classify(self, sequence: dict) -> dict:
        feats = extract_features(sequence).reshape(1, -1)
        proba = self.clf.predict_proba(feats)[0]
        order = np.argsort(proba)[::-1]
        top = self.clf.classes_[order[0]]
        conf = float(proba[order[0]])

        frames = sequence.get("frames") or []
        track_ids = sorted({f["track_id"] for f in frames})
        obj_classes = sorted({f["class"] for f in frames if f["class"] != "person"})

        out = {
            "event_type": str(top), "confidence": round(conf, 4),
            "track_ids": track_ids, "object_classes": obj_classes,
            "model": "echo_event_model", "model_version": "hgb_v1",
            "below_threshold": False,
        }
        if conf < self.threshold and top != "UNKNOWN":
            out.update(event_type="UNKNOWN", below_threshold=True,
                       candidate={"event_type": str(top),
                                  "confidence": round(conf, 4)})
        return out

    def stored_event_type(self, model_class: str) -> str | None:
        """Lowercase DB event_type for a model class (None -> do not store)."""
        return self.event_type_map.get(model_class)
