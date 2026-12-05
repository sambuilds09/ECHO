"""ECHO trainable intelligence layer.

Converts temporal tracking observations (track_id, class, bbox over time)
into semantic physical-world events via a lightweight supervised classifier.
Runtime: scikit-learn + joblib only — deliberately no PyTorch (see ml/README.md).
"""
