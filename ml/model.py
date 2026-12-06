"""Model definitions for the ECHO Event Model.

Two classifiers over the SAME feature vector (ml/features.py):

1. RuleBaseline — hand-written thresholds. No training. Serves as the honest
   reference point the learned model must beat.
2. Learned model — scikit-learn HistGradientBoostingClassifier. Chosen
   deliberately over a neural network: ~2k engineered-feature samples is
   gradient-boosting territory, it trains in seconds on CPU, needs no GPU/
   PyTorch (which is blocked on the target Windows machine), and gives
   calibrated-ish predict_proba for the UNKNOWN threshold.
"""
from __future__ import annotations

import numpy as np

from features import FEATURE_NAMES

F = {name: i for i, name in enumerate(FEATURE_NAMES)}


class RuleBaseline:
    """Deterministic threshold classifier. predict() mirrors sklearn's API."""

    name = "rule_baseline_v1"

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._one(x) for x in X])

    def predict_proba_like(self, X: np.ndarray) -> np.ndarray:
        """Fake 'confidence' = 1.0 for the chosen class (rules are binary)."""
        return np.ones(len(X))

    @staticmethod
    def _one(x) -> str:
        g = lambda n: x[F[n]]
        # crowd dynamics first (dominant person-count signal)
        if g("pc_max") >= 4 and g("pc_delta") >= 2.5:
            return "CROWD_FORMED"
        if g("pc_max") >= 4 and g("pc_delta") <= -2.5:
            return "CROWD_DISPERSED"
        if g("obj_present"):
            moved = g("obj_net_disp") > 0.08 or g("obj_moving_frac") > 0.3
            if not moved and g("obj_visible_frac") > 0.85:
                return "OBJECT_STATIONARY"
            if moved:
                ends_still = g("obj_final_stationary_frac") > 0.15
                starts_still = g("obj_initial_stationary_frac") > 0.15
                if starts_still and not ends_still and g("per_present"):
                    return "OBJECT_PICKED_UP"
                if ends_still and g("per_present"):
                    if g("int_person_recedes") and g("int_end_dist") > 0.22:
                        return "OBJECT_LEFT_BEHIND"
                    if g("int_end_dist") <= 0.22:
                        return "OBJECT_DROPPED"
                    return "OBJECT_LEFT_BEHIND"
                return "OBJECT_MOVED"
            return "UNKNOWN"
        if g("per_present") and g("n_persons") <= 2:
            # NB: appear/disappear offsets are 0 for single-track sequences
            # (the sequence clock starts with the track) -> use border geometry
            if (g("per_start_edge_dist") < 0.07 and g("per_end_edge_dist") > 0.12
                    and g("per_net_disp") > 0.12):
                return "PERSON_ENTERED"
            if (g("per_end_edge_dist") < 0.07 and g("per_net_disp") > 0.12):
                return "PERSON_EXITED"
        return "UNKNOWN"


def make_learned_model(
    seed: int = 42,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    max_iter: int = 300,
):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_depth=max_depth,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )
