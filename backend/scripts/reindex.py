"""Rebuild the vector index from the relational DB (disaster recovery /
embedder upgrade). Postgres/SQLite is the truth; the vector store is an index."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.db import SessionLocal
from app.models import Event
from app.services.embedder import get_embedder
from app.services.vector_store import get_vector_store
from sqlalchemy import select

db = SessionLocal()
store = get_vector_store()
store.wipe()
emb = get_embedder()
n = 0
for ev in db.execute(select(Event)).scalars():
    store.upsert(ev.event_id, emb.encode(ev.description), {
        "event_id": ev.event_id, "event_type": ev.event_type,
        "object_class": ev.object_class, "camera_id": ev.camera_id,
        "zone": ev.zone, "ts": ev.ts, "description": ev.description,
    })
    n += 1
print(f"reindexed {n} events with {emb.name}")
