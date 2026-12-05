"""All ECHO API routes (split into separate modules as the project grows)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import (APIRouter, Depends, File, Form, Header, HTTPException,
                     Query, UploadFile)
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select, func
from sqlalchemy.orm import Session

from ..config import API_KEY, SNAPSHOT_DIR
from ..db import get_db
from ..models import (
    Baseline, Camera, Event, Evidence, GraphEdge, GraphNode,
    Observation, PersonSessionTrack, PhysicalObject, ProtectionAlert,
    QueryLog, Track, VideoRecording,
)
from ..services.event_processor import process_event
from ..services import live_registry, recording_service, search_service, whatif_service
from ..services.embedder import get_embedder
from ..services.vector_store import get_vector_store
from ..services.security import sanitize_stream_url
from .deps import require_key
from .memory_routes import memory_router
from .media_manager_routes import media_manager_router
from .person_routes import person_router

router = APIRouter(prefix="/api")
router.include_router(memory_router)
router.include_router(media_manager_router)
router.include_router(person_router)


# ---------------------------------------------------------------- ingest ----
@router.post("/ingest/event", status_code=201, dependencies=[Depends(require_key)])
async def ingest_event(event: str = Form(...),
                       evidence: list[UploadFile] = File(default=[]),
                       db: Session = Depends(get_db)):
    try:
        ev = json.loads(event)
    except json.JSONDecodeError:
        raise HTTPException(422, "event must be JSON")
    files = []
    for up in evidence:
        kind = Path(up.filename or "frame.jpg").stem
        files.append((kind, await up.read(), up.content_type or "image/jpeg"))
    return process_event(db, ev, files)


@router.post("/ingest/snapshot", dependencies=[Depends(require_key)])
async def ingest_snapshot(camera_id: str = Form(...), ts: float = Form(...),
                          meta: str = Form(default=""),
                          record_observation: bool = Form(default=False),
                          file: UploadFile = File(...),
                          raw_file: UploadFile | None = File(default=None),
                          db: Session = Depends(get_db)):
    """Latest-frame upload. Backward compatible: `meta` (JSON) is optional.
    The frame goes to the in-memory live registry (MJPEG) AND to the snapshot
    file (used as a fallback still image), and appends to active local video
    recording if one is running for this camera."""
    data = await file.read()
    raw_data = await raw_file.read() if raw_file is not None else None
    meta_dict = {}
    if meta:
        try:
            meta_dict = json.loads(meta)
        except json.JSONDecodeError:
            pass
    if isinstance(meta_dict, dict) and meta_dict.get("source"):
        meta_dict["source"] = sanitize_stream_url(meta_dict["source"])
    live_registry.put_frame(camera_id, data, meta_dict)
    (SNAPSHOT_DIR / f"{camera_id}.jpg").write_bytes(data)
    (SNAPSHOT_DIR / f"{camera_id}.meta").write_text(str(ts))
    rec_info = recording_service.append_frame(db, camera_id, raw_data or data, ts=ts)
    if record_observation or meta_dict.get("record_observation"):
        from ..services import memory_service
        memory_service.ingest_observation(
            db, camera_id=camera_id, ts=ts,
            objects=meta_dict.get("detections"),
            jpeg_bytes=data, source="camera_snapshot",
        )
    return {
        "status": "ok",
        "recording_active": rec_info is not None,
        "recording_id": rec_info["recording_id"] if rec_info else None,
        "video_offset_s": rec_info["video_offset_s"] if rec_info else None,
    }


@router.post("/ingest/heartbeat", dependencies=[Depends(require_key)])
async def ingest_heartbeat(camera_id: str = Form(...), meta: str = Form(...)):
    """Edge telemetry without a frame (e.g. while reconnecting): status, fps,
    resolution, current detections. Keeps the dashboard truthful when the
    camera drops (Phase 14)."""
    try:
        live_registry.put_meta(camera_id, json.loads(meta))
    except json.JSONDecodeError:
        raise HTTPException(422, "meta must be JSON")
    return {"status": "ok"}


# ---------------------------------------------------------------- search ----
class SearchRequest(BaseModel):
    query: str
    limit: int = 8
    recording_id: str | None = None


@router.post("/search")
def search(req: SearchRequest, db: Session = Depends(get_db)):
    out = search_service.search(db, req.query, req.limit, recording_id=req.recording_id)
    db.add(QueryLog(query_text=req.query, parsed=out["parsed"],
                    top_event_id=(out["grounded_on"][0] if out["grounded_on"] else None),
                    latency_ms=out["latency_ms"]))
    db.commit()
    return out


# ----------------------------------------------------- intelligence (new) ----
# Thin wrappers over services/analytics.py — all computed from stored events,
# with explicit OBSERVED / PREDICTED / SIMULATED provenance labels.
from ..services import analytics  # noqa: E402  (grouped with its endpoints)


@router.get("/analytics/trends")
def analytics_trends(window_hours: float = 24.0, bucket_minutes: int = 30,
                     camera_id: str | None = None, db: Session = Depends(get_db)):
    try:
        return analytics.trends(db, window_hours, bucket_minutes, camera_id)
    except Exception as exc:
        raise HTTPException(500, f"trend analysis failed: {exc}")


class CompareRequest(BaseModel):
    camera_id: str | None = None
    period_a: tuple[float, float] | None = None   # unix (start, end)
    period_b: tuple[float, float] | None = None
    query: str | None = None                      # alternative: NL time spec


@router.post("/compare")
def compare_periods(req: CompareRequest, db: Session = Depends(get_db)):
    try:
        if req.period_a and req.period_b:
            a, b = req.period_a, req.period_b
        else:
            a, b = analytics.parse_compare_periods(req.query or "")
        return analytics.compare(db, a, b, req.camera_id)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, f"comparison failed: {exc}")


class WhatIfRequest(BaseModel):
    query: str
    camera_id: str | None = None


@router.post("/whatif")
def what_if(req: WhatIfRequest, db: Session = Depends(get_db)):
    try:
        return whatif_service.what_if(db, req.query, req.camera_id)
    except Exception as exc:
        raise HTTPException(500, f"what-if simulation failed: {exc}")


# ---------------------------------------------------------------- events ----
def _event_json(ev: Event, cam_name: str | None = None) -> dict:
    return {
        "event_id": ev.event_id, "event_type": ev.event_type,
        "object_class": ev.object_class, "attributes": ev.attributes,
        "track_uid": ev.track_uid,
        "camera": {"id": ev.camera_id, "name": cam_name or ev.camera_id},
        "zone": ev.zone, "ts": ev.ts, "ts_start": ev.ts_start, "ts_end": ev.ts_end,
        "confidence": ev.confidence, "bbox": ev.bbox,
        "position_hint": ev.position_hint, "description": ev.description,
        "metadata": ev.meta,
        "evidence": [{"kind": e.kind, "mime": e.mime_type, "url": f"/evidence/{e.file_path}"} for e in ev.evidence],
    }


@router.get("/events")
def list_events(type: str | None = None, object: str | None = None,
                camera: str | None = None,
                from_ts: float | None = Query(None, alias="from"),
                to_ts: float | None = Query(None, alias="to"),
                page: int = 1, page_size: int = 50,
                db: Session = Depends(get_db)):
    q = select(Event)
    if type:
        q = q.where(Event.event_type == type)
    if object:
        q = q.where(Event.object_class == object)
    if camera:
        q = q.where(Event.camera_id == camera)
    if from_ts:
        q = q.where(Event.ts >= from_ts)
    if to_ts:
        q = q.where(Event.ts <= to_ts)
    total = db.scalar(select(func.count()).select_from(q.subquery()))
    rows = db.execute(q.order_by(Event.ts.desc())
                      .offset((page - 1) * page_size).limit(page_size)).scalars()
    cams = {c.camera_id: c.name for c in db.execute(select(Camera)).scalars()}
    return {"total": total, "page": page,
            "events": [_event_json(e, cams.get(e.camera_id)) for e in rows]}


@router.get("/events/{event_id}")
def event_detail(event_id: str, db: Session = Depends(get_db)):
    ev = db.get(Event, event_id)
    if not ev:
        raise HTTPException(404, "event not found")
    cam = db.get(Camera, ev.camera_id)
    related = []
    if ev.track_uid:
        related = [_event_json(e) for e in db.execute(
            select(Event).where(Event.track_uid == ev.track_uid,
                                Event.event_id != ev.event_id)).scalars()]
    return {**_event_json(ev, cam.name if cam else None), "related_events": related}


# ---------------------------------------------------------------- objects ---
@router.get("/objects")
def object_classes(db: Session = Depends(get_db)):
    rows = db.execute(select(Event.object_class, func.count(), func.max(Event.ts))
                      .where(Event.object_class.isnot(None))
                      .group_by(Event.object_class)).all()
    return [{"object_class": r[0], "event_count": r[1], "last_event_ts": r[2]} for r in rows]


@router.get("/objects/{object_class}/history")
def object_history(object_class: str, db: Session = Depends(get_db)):
    rows = db.execute(select(Event).where(Event.object_class == object_class)
                      .order_by(Event.ts.asc())).scalars()
    cams = {c.camera_id: c.name for c in db.execute(select(Camera)).scalars()}
    return {"object_class": object_class,
            "events": [_event_json(e, cams.get(e.camera_id)) for e in rows]}


# ---------------------------------------------------------------- cameras ---
class CameraIn(BaseModel):
    camera_id: str
    name: str
    location_desc: str | None = None
    stream_url: str | None = None
    mode: str = "demo"          # demo | model — how this camera's events are produced


@router.post("/cameras", dependencies=[Depends(require_key)])
def register_camera(cam: CameraIn, db: Session = Depends(get_db)):
    if cam.mode not in ("demo", "model"):
        raise HTTPException(422, "mode must be 'demo' or 'model'")
    row = db.get(Camera, cam.camera_id)
    if row:
        row.name, row.location_desc, row.mode = cam.name, cam.location_desc, cam.mode
        if cam.stream_url is not None:
            row.stream_url = cam.stream_url
    else:
        db.add(Camera(**cam.model_dump()))
    db.commit()
    return {"status": "ok"}


@router.get("/cameras")
def list_cameras(db: Session = Depends(get_db)):
    out = []
    for c in db.execute(select(Camera)).scalars():
        last = db.execute(select(Event).where(Event.camera_id == c.camera_id)
                          .order_by(Event.ts.desc()).limit(1)).scalars().first()
        n_events = db.scalar(select(func.count()).select_from(Event)
                             .where(Event.camera_id == c.camera_id))
        snap = SNAPSHOT_DIR / f"{c.camera_id}.jpg"
        live = live_registry.live_info(c.camera_id)
        if isinstance(live.get("meta"), dict) and live["meta"].get("source"):
            live["meta"]["source"] = sanitize_stream_url(live["meta"]["source"])
        active_rec = recording_service.get_active_recording(db, c.camera_id)
        out.append({"camera_id": c.camera_id, "name": c.name,
                    "location_desc": c.location_desc, "is_active": c.is_active,
                    "mode": getattr(c, "mode", "demo") or "demo",
                    "configured_stream_url": sanitize_stream_url(c.stream_url),
                    "event_count": n_events,
                    "last_event_ts": last.ts if last else None,
                    "last_event_desc": last.description if last else None,
                    "active_recording_id": active_rec.recording_id if active_rec else None,
                    "live": live,
                    "stream_url": f"/api/cameras/{c.camera_id}/stream" if live["live"] else None,
                    "snapshot_url": f"/api/cameras/{c.camera_id}/snapshot"
                                    if (snap.exists() or live_registry.get(c.camera_id)) else None})
    return out


@router.get("/cameras/{camera_id}/snapshot")
def camera_snapshot(camera_id: str):
    cam = live_registry.get(camera_id)
    if cam is not None and cam.jpeg:                 # freshest frame if we have one
        return Response(content=cam.jpeg, media_type="image/jpeg")
    p = SNAPSHOT_DIR / f"{camera_id}.jpg"
    if not p.exists():
        raise HTTPException(404, "no snapshot")
    return FileResponse(p, media_type="image/jpeg")


@router.get("/cameras/{camera_id}/live")
def camera_live(camera_id: str):
    """Live telemetry: connection state, FPS, resolution, current detections."""
    info = live_registry.live_info(camera_id)
    if isinstance(info.get("meta"), dict) and info["meta"].get("source"):
        info["meta"]["source"] = sanitize_stream_url(info["meta"]["source"])
    return {"camera_id": camera_id, **info}


@router.get("/cameras/{camera_id}/stream")
async def camera_stream(camera_id: str, max_frames: int | None = None):
    """MJPEG stream of the latest annotated frames (near-live view).
    Works for both modes: MODEL cameras push several FPS; DEMO cameras push
    at replay cadence. Served locally only — see Phase 15 note in live_registry.
    `max_frames` bounds the stream (testing/debug); default endless."""
    return StreamingResponse(
        live_registry.mjpeg_stream(camera_id, max_frames=max_frames),
        media_type="multipart/x-mixed-replace; boundary=echoframe")


# --------------------------------------------------------------- evidence ---
@router.get("/evidence/{event_id}")
def event_evidence(event_id: str, db: Session = Depends(get_db)):
    """All evidence artifacts for one event. Explicit about absence (Phase 10)."""
    ev = db.get(Event, event_id)
    if not ev:
        raise HTTPException(404, "event not found")
    items = [{"kind": e.kind, "mime": e.mime_type, "url": f"/evidence/{e.file_path}"}
             for e in ev.evidence]
    return {"event_id": event_id, "available": bool(items), "evidence": items,
            "note": None if items else "Evidence frame unavailable for this event."}


# ------------------------------------------------- ECHO Event Model (new) ---
@router.get("/model/info")
def event_model_info():
    from ..services.echo_event_model import model_info
    return model_info()


class ClassifyRequest(BaseModel):
    sequence: dict   # structured observation sequence (see ml/README.md)


@router.post("/model/classify")
def event_model_classify(req: ClassifyRequest):
    """On-demand classification of a structured observation sequence.
    Returns an explicit error when the model is unavailable — never a
    fabricated prediction."""
    from ..services.echo_event_model import classify_observations
    out = classify_observations(req.sequence)
    if out.get("error"):
        raise HTTPException(503, out["error"])
    out["provenance"] = "MODEL-DERIVED"   # a classification, not an observation
    return out


# ---------------------------------------------------------------- system ----
@router.get("/system/status")
def system_status(db: Session = Depends(get_db)):
    try:
        n_events = db.scalar(select(func.count()).select_from(Event))
        n_tracks = db.scalar(select(func.count()).select_from(Track))
        n_queries = db.scalar(select(func.count()).select_from(QueryLog))
        n_baselines = db.scalar(select(func.count()).select_from(Baseline))
        n_observations = db.scalar(select(func.count()).select_from(Observation))
        n_phys_objects = db.scalar(select(func.count()).select_from(PhysicalObject))
        n_active_alerts = db.scalar(
            select(func.count()).select_from(ProtectionAlert)
            .where(ProtectionAlert.status == "CONFIRMED")
        )
        n_graph_nodes = db.scalar(select(func.count()).select_from(GraphNode))
        n_graph_edges = db.scalar(select(func.count()).select_from(GraphEdge))
        n_recordings = db.scalar(select(func.count()).select_from(VideoRecording))
        n_person_tracks = db.scalar(select(func.count()).select_from(PersonSessionTrack))
        avg_latency = db.scalar(select(func.avg(QueryLog.latency_ms)))
        day_ago = time.time() - 86400
        today = db.scalar(select(func.count()).select_from(Event).where(Event.ts > day_ago))
        db_status = "ok"
    except Exception as exc:               # DB down: degrade, don't crash (Phase 16)
        n_events = n_tracks = n_queries = today = None
        n_baselines = n_observations = n_phys_objects = n_active_alerts = None
        n_graph_nodes = n_graph_edges = n_recordings = n_person_tracks = None
        avg_latency, db_status = None, f"error: {type(exc).__name__}"

    cameras = []
    demo = model = 0
    try:
        for c in db.execute(select(Camera)).scalars():
            mode = getattr(c, "mode", "demo") or "demo"
            demo += mode == "demo"
            model += mode == "model"
            last_ev = db.scalar(select(func.max(Event.ts))
                                .where(Event.camera_id == c.camera_id))
            live = live_registry.live_info(c.camera_id)
            cameras.append({"camera_id": c.camera_id, "name": c.name, "mode": mode,
                            "last_event_ts": last_ev,
                            "live_status": live["status"],
                            "fps": (live["meta"] or {}).get("measured_fps"),
                            "resolution": (live["meta"] or {}).get("resolution"),
                            "online": live["live"] or (SNAPSHOT_DIR / f"{c.camera_id}.jpg").exists()})
    except Exception:
        pass

    detector_mode = ("MODEL" if model and not demo
                     else "MIXED" if model and demo
                     else "DEMO")

    try:
        vs = {"backend": type(get_vector_store()).__name__,
              "vectors": get_vector_store().count(), "status": "ok"}
    except Exception as exc:
        vs = {"backend": "unavailable", "vectors": None,
              "status": f"error: {type(exc).__name__}"}

    try:
        from ..services.echo_event_model import model_info
        event_model = model_info()
    except Exception:
        event_model = {"available": False}

    return {
        "db": db_status,
        "vector_store": vs,
        "embedder": get_embedder().name,
        "detector_mode": detector_mode,          # DEMO | MODEL | MIXED
        "demo_mode": detector_mode != "MODEL",
        "event_model": event_model,              # trained ECHO Event Model status
        "cameras": cameras,
        "counts": {"events": n_events, "events_24h": today, "tracks": n_tracks,
                   "queries": n_queries, "baselines": n_baselines,
                   "observations": n_observations, "physical_objects": n_phys_objects,
                   "active_alerts": n_active_alerts,
                   "graph_nodes": n_graph_nodes, "graph_edges": n_graph_edges,
                   "recordings": n_recordings, "person_tracks": n_person_tracks},
        "avg_query_latency_ms": round(avg_latency, 1) if avg_latency else None,
        "server_time": time.time(),
    }
