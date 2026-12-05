"""VectorStore interface with two implementations (Phase 6.3):

- LocalVectorStore: in-process NumPy cosine search, persisted to disk,
  rebuildable from Postgres/SQLite (it is an index, not the truth).
- QdrantVectorStore: production implementation (payload-filtered ANN).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import DATA_DIR, VECTOR_BACKEND, QDRANT_URL


class LocalVectorStore:
    def __init__(self, path: Path = DATA_DIR / "vectors"):
        self.vec_path = Path(str(path) + ".npy")
        self.meta_path = Path(str(path) + ".jsonl")
        self.vectors: list[np.ndarray] = []
        self.payloads: list[dict] = []
        self._load()

    def _load(self):
        if self.vec_path.exists() and self.meta_path.exists():
            arr = np.load(self.vec_path)
            self.vectors = [arr[i] for i in range(arr.shape[0])]
            self.payloads = [json.loads(l) for l in self.meta_path.read_text().splitlines() if l]

    def _save(self):
        if self.vectors:
            np.save(self.vec_path, np.stack(self.vectors))
        elif self.vec_path.exists():
            self.vec_path.unlink()
        self.meta_path.write_text("\n".join(json.dumps(p) for p in self.payloads))

    def upsert(self, event_id: str, vector: np.ndarray, payload: dict):
        for i, p in enumerate(self.payloads):      # idempotent on event_id
            if p.get("event_id") == event_id:
                self.vectors[i] = vector
                self.payloads[i] = payload
                self._save()
                return
        self.vectors.append(vector)
        self.payloads.append(payload)
        self._save()

    def delete(self, event_id: str) -> bool:
        return self.delete_many([event_id]) > 0

    def delete_many(self, event_ids: list[str]) -> int:
        targets = set(event_ids)
        if not targets or not self.payloads:
            return 0
        kept_v, kept_p = [], []
        removed = 0
        for v, p in zip(self.vectors, self.payloads):
            if p.get("event_id") in targets:
                removed += 1
            else:
                kept_v.append(v)
                kept_p.append(p)
        if removed:
            self.vectors = kept_v
            self.payloads = kept_p
            self._save()
        return removed

    def search(self, vector: np.ndarray, limit: int = 20,
               event_types: list[str] | None = None,
               camera_ids: list[str] | None = None,
               ts_range: tuple[float, float] | None = None) -> list[dict]:
        if not self.vectors:
            return []
        mat = np.stack(self.vectors)
        sims = mat @ vector
        order = np.argsort(-sims)
        out = []
        for i in order:
            p = self.payloads[int(i)]
            if event_types and p.get("event_type") not in event_types:
                continue
            if camera_ids and p.get("camera_id") not in camera_ids:
                continue
            if ts_range and not (ts_range[0] <= p.get("ts", 0) <= ts_range[1]):
                continue
            out.append({**p, "score": float(sims[int(i)])})
            if len(out) >= limit:
                break
        return out

    def count(self) -> int:
        return len(self.payloads)

    def wipe(self):
        self.vectors, self.payloads = [], []
        self._save()


class QdrantVectorStore:
    COLLECTION = "echo_events"

    def __init__(self, url: str = QDRANT_URL, dim: int = 384):
        from qdrant_client import QdrantClient
        from qdrant_client.models import VectorParams, Distance
        self.client = QdrantClient(url=url)
        if not self.client.collection_exists(self.COLLECTION):
            self.client.create_collection(
                self.COLLECTION,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE))

    def upsert(self, event_id, vector, payload):
        import uuid
        from qdrant_client.models import PointStruct
        pid = str(uuid.uuid5(uuid.NAMESPACE_URL, event_id))
        self.client.upsert(self.COLLECTION,
                           [PointStruct(id=pid, vector=vector.tolist(), payload=payload)])

    def delete(self, event_id: str) -> bool:
        return self.delete_many([event_id]) > 0

    def delete_many(self, event_ids: list[str]) -> int:
        import uuid
        from qdrant_client.models import PointIdsList
        if not event_ids:
            return 0
        pids = [str(uuid.uuid5(uuid.NAMESPACE_URL, eid)) for eid in event_ids]
        self.client.delete(self.COLLECTION, points_selector=PointIdsList(points=pids))
        return len(pids)

    def search(self, vector, limit=20, event_types=None, camera_ids=None, ts_range=None):
        from qdrant_client.models import Filter, FieldCondition, MatchAny, Range
        must = []
        if event_types:
            must.append(FieldCondition(key="event_type", match=MatchAny(any=event_types)))
        if camera_ids:
            must.append(FieldCondition(key="camera_id", match=MatchAny(any=camera_ids)))
        if ts_range:
            must.append(FieldCondition(key="ts", range=Range(gte=ts_range[0], lte=ts_range[1])))
        hits = self.client.search(self.COLLECTION, query_vector=vector.tolist(),
                                  query_filter=Filter(must=must) if must else None,
                                  limit=limit)
        return [{**h.payload, "score": h.score} for h in hits]

    def count(self):
        return self.client.count(self.COLLECTION).count

    def wipe(self):
        self.client.delete_collection(self.COLLECTION)


_store = None


def get_vector_store():
    global _store
    if _store is None:
        _store = QdrantVectorStore() if VECTOR_BACKEND == "qdrant" else LocalVectorStore()
    return _store
