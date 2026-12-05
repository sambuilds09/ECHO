"""Text embedder with a graceful capability chain (Rule 9):

1. sentence-transformers all-MiniLM-L6-v2 (384-d)  — preferred, used on real deployments
2. model2vec static embeddings                      — tiny, no torch
3. HashingEmbedder                                  — zero-dependency char-3gram/word
                                                      hashing into 384-d; deterministic.
                                                      Combined with the synonym-aware
                                                      query parser it supports the demo
                                                      honestly (fuzzy lexical overlap),
                                                      while the interface stays identical.
"""
from __future__ import annotations

import hashlib
import math
import re

import numpy as np

DIM = 384


class HashingEmbedder:
    name = "hashing-384 (fallback)"

    def encode(self, text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        toks = re.findall(r"[a-z0-9]+", text.lower())
        feats: list[str] = []
        for t in toks:
            feats.append(t)                                   # word
            padded = f"#{t}#"
            feats += [padded[i:i + 3] for i in range(len(padded) - 2)]  # char 3-grams
        for f in feats:
            hv = int(hashlib.md5(f.encode()).hexdigest()[:12], 16)
            v[hv % DIM] += 1.0 if (hv >> 20) % 2 else -1.0
        n = np.linalg.norm(v)
        return v / n if n > 0 else v


def _try_minilm():
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

        class ST:
            name = "all-MiniLM-L6-v2"

            def encode(self, text):
                return np.asarray(m.encode(text, normalize_embeddings=True), dtype=np.float32)
        return ST()
    except Exception:
        return None


def _try_model2vec():
    try:
        from model2vec import StaticModel
        m = StaticModel.from_pretrained("minishlab/potion-base-8M")

        class M2V:
            name = "model2vec potion-base-8M"

            def encode(self, text):
                v = np.asarray(m.encode([text])[0], dtype=np.float32)
                out = np.zeros(DIM, dtype=np.float32)
                out[: min(DIM, v.shape[0])] = v[:DIM]
                n = np.linalg.norm(out)
                return out / n if n > 0 else out
        return M2V()
    except Exception:
        return None


_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = _try_minilm() or _try_model2vec() or HashingEmbedder()
    return _embedder
