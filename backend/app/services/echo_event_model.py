"""Backend adapter for the trained ECHO Event Model (ml/inference.py).

Lazy, fail-open loader used by the API layer (model status in /system/status,
on-demand classification of observation sequences). Classification at the
edge is done by edge/rules/model_events.py — both go through the SAME
ml.inference.EchoEventModel, so features/thresholds can never diverge.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]

_model = None
_tried = False


def get_event_model():
    """Return the shared EchoEventModel instance, or None if unavailable.
    Never raises — the application must work without the custom model."""
    global _model, _tried
    if not _tried:
        _tried = True
        try:
            if str(_REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(_REPO_ROOT))
            from ml.inference import EchoEventModel
            _model = EchoEventModel.load()
        except Exception:
            _model = None
    return _model


def model_info() -> dict:
    m = get_event_model()
    if m is None:
        return {"available": False,
                "note": "artifact or scikit-learn missing; deterministic rules only"}
    return {"available": True, "model": "echo_event_model",
            "version": "hgb_v1", "threshold": m.threshold,
            "classes": m.classes}


def classify_observations(sequence: dict) -> dict:
    """Classify a structured observation sequence. Honest failure modes:
    model unavailable -> explicit error dict (never a fake prediction)."""
    m = get_event_model()
    if m is None:
        return {"error": "event model unavailable", "event_type": None}
    return m.classify(sequence)
