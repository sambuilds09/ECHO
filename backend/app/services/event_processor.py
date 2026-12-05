"""Ingest processing (Phase 10.3): validate -> dedup -> evidence ->
enrich -> describe -> persist -> index."""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import EVIDENCE_DIR
from ..models import Camera, Track, Event, Evidence
from .describer import describe
from .embedder import get_embedder
from .graph_service import record_event_in_graph
from .object_identity import resolve_physical_object
from .vector_store import get_vector_store

DEDUP_WINDOW_S = 60.0


_EXT = {"image/jpeg": "jpg", "image/gif": "gif", "video/mp4": "mp4"}


def _save_evidence(event_id: str, ts: float, files: list[tuple[str, bytes, str]]) -> list[dict]:
    day = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")
    folder = EVIDENCE_DIR / day
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for kind, data, mime in files:
        rel = f"{day}/{event_id}_{kind}.{_EXT.get(mime, 'bin')}"
        (EVIDENCE_DIR / rel).write_bytes(data)
        out.append({"kind": kind, "file_path": rel, "mime_type": mime})
    return out


def _upsert_track(db: Session, ev: dict):
    uid = ev.get("track_id")
    if not uid:
        return
    tr = db.get(Track, uid)
    tr_range = ev.get("time_range") or {}
    first = tr_range.get("start", ev["timestamp"])
    last = tr_range.get("end", ev["timestamp"])
    if tr is None:
        tr = Track(track_uid=uid, camera_id=ev["location"]["camera_id"],
                   object_class=ev["object"]["class"],
                   attributes=ev["object"].get("attributes") or {},
                   first_seen=first, last_seen=last,
                   best_conf=ev.get("confidence") or 0,
                   hit_count=(ev.get("metadata") or {}).get("hit_count", 0),
                   status="lost" if ev["event_type"] == "object_last_seen" else "active")
        db.add(tr)
    else:
        tr.last_seen = max(tr.last_seen, last)
        tr.best_conf = max(tr.best_conf, ev.get("confidence") or 0)
        tr.hit_count = max(tr.hit_count, (ev.get("metadata") or {}).get("hit_count", 0))
        if ev["event_type"] == "object_last_seen":
            tr.status = "lost"


def process_event(db: Session, ev: dict, evidence_files: list[tuple[str, bytes]]) -> dict:
    cam_id = ev["location"]["camera_id"]
    cam = db.get(Camera, cam_id)
    if cam is None:
        cam = Camera(camera_id=cam_id, name=cam_id)
        db.add(cam)
        db.flush()

    # dedup / merge: same track + type within window
    if ev.get("track_id"):
        dup = db.execute(select(Event).where(
            Event.track_uid == ev["track_id"],
            Event.event_type == ev["event_type"],
            Event.ts > ev["timestamp"] - DEDUP_WINDOW_S,
            Event.ts < ev["timestamp"] + DEDUP_WINDOW_S,
        )).scalars().first()
        if dup:
            return {"event_id": dup.event_id, "status": "merged"}

    _upsert_track(db, ev)

    row = Event(
        event_id=ev["event_id"],
        event_type=ev["event_type"],
        object_class=ev["object"]["class"] if ev.get("object") else None,
        attributes=(ev.get("object") or {}).get("attributes") or {},
        track_uid=ev.get("track_id"),
        camera_id=cam_id,
        zone=(ev["location"] or {}).get("zone"),
        ts=ev["timestamp"],
        ts_start=(ev.get("time_range") or {}).get("start"),
        ts_end=(ev.get("time_range") or {}).get("end"),
        confidence=ev.get("confidence"),
        bbox=(ev["location"] or {}).get("bbox"),
        position_hint=(ev["location"] or {}).get("position_hint"),
        description="",
        meta=ev.get("metadata") or {},
    )
    row.description = describe({
        "event_type": row.event_type, "object_class": row.object_class,
        "attributes": row.attributes, "camera_id": row.camera_id,
        "position_hint": row.position_hint, "ts": row.ts, "meta": row.meta,
    }, cam.name)

    for e in _save_evidence(row.event_id, row.ts, evidence_files):
        row.evidence.append(Evidence(**e))

    db.add(row)

    phys = None
    if row.object_class and row.object_class != "person":
        phys = resolve_physical_object(db, cam_id, {
            "object_class": row.object_class,
            "color": (row.attributes or {}).get("dominant_color"),
            "bbox": row.bbox,
            "zone": row.zone,
            "confidence": row.confidence or 0.7,
            "attributes": row.attributes or {},
        }, row.ts)
    record_event_in_graph(db, row, phys)

    db.commit()

    vec = get_embedder().encode(row.description)
    get_vector_store().upsert(row.event_id, vec, {
        "event_id": row.event_id, "event_type": row.event_type,
        "object_class": row.object_class, "camera_id": row.camera_id,
        "zone": row.zone, "ts": row.ts, "description": row.description,
    })
    return {"event_id": row.event_id, "status": "stored"}
