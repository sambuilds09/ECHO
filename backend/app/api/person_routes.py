"""API routes for Person Tracking, Synchronized Video Recordings, and
Conservative Person-Object Interactions."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import ActivityEvent, Observation, PersonObjectInteraction, PersonSessionTrack, VideoRecording
from ..services import (
    appearance_search_service,
    memory_service,
    person_tracking_service,
    recording_service,
    search_service,
    video_import_service,
)
from .deps import require_key

person_router = APIRouter()


class RecordingStartIn(BaseModel):
    camera_id: str
    fps: float = 4.0
    width: int = 640
    height: int = 360
    source: str = "camera_recording"
    notes: str | None = None
    ts: float | None = None
    session_id: str | None = None


class RecordingStopIn(BaseModel):
    camera_id: str | None = None
    recording_id: str | None = None
    ts: float | None = None


@person_router.post("/recordings/start", status_code=201)
def start_recording(req: RecordingStartIn, db: Session = Depends(get_db)):
    return recording_service.start_recording(
        db,
        camera_id=req.camera_id,
        fps=req.fps,
        width=req.width,
        height=req.height,
        source=req.source,
        notes=req.notes,
        ts=req.ts,
        session_id=req.session_id,
    )


@person_router.post("/recordings/stop")
def stop_recording(req: RecordingStopIn, db: Session = Depends(get_db)):
    res = recording_service.stop_recording(
        db, camera_id=req.camera_id, recording_id=req.recording_id, ts=req.ts,
    )
    if res is None:
        raise HTTPException(404, "no matching recording found")
    return res


@person_router.get("/recordings")
def list_recordings(
    camera_id: str | None = None,
    source_type: str | None = None,
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    return {
        "recordings": recording_service.list_recordings(
            db, camera_id=camera_id, source_type=source_type, limit=limit,
        ),
    }


@person_router.get("/recordings/{recording_id}")
def get_recording(recording_id: str, db: Session = Depends(get_db)):
    rec = recording_service.get_recording_detail(db, recording_id)
    if rec is None:
        raise HTTPException(404, "recording not found")
    rec["people"] = person_tracking_service.list_people(db, recording_id=recording_id)
    return rec


@person_router.get("/recordings/{recording_id}/video")
def stream_recording_video(recording_id: str, db: Session = Depends(get_db)):
    path = recording_service.get_recording_video_path(db, recording_id)
    if path is None:
        raise HTTPException(404, "recording video file not found")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@person_router.get("/recordings/{recording_id}/frame")
def get_recording_frame(
    recording_id: str,
    t: float | None = Query(default=None, description="Seconds offset from recording start"),
    ts: float | None = Query(default=None, description="Unix timestamp"),
    db: Session = Depends(get_db),
):
    hit = recording_service.get_recording_frame_jpeg(db, recording_id, offset_s=t, ts=ts)
    if hit is None:
        raise HTTPException(404, "synchronized recording frame unavailable")
    jbytes, frame_idx, frame_ts, offset_s = hit
    return Response(
        content=jbytes,
        media_type="image/jpeg",
        headers={
            "X-Frame-Index": str(frame_idx),
            "X-Frame-Timestamp": str(frame_ts),
            "X-Frame-Offset": str(offset_s),
        },
    )


@person_router.delete("/recordings/{recording_id}", dependencies=[Depends(require_key)])
def delete_recording(
    recording_id: str,
    delete_tracks: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    res = recording_service.delete_recording(db, recording_id, delete_tracks=delete_tracks)
    if res is None:
        raise HTTPException(404, "recording not found")
    return res


# ------------------------------------------------ Person Tracking & Search ---
class PersonDetIn(BaseModel):
    person_num: int
    person_label: str | None = None
    raw_track_id: int | None = None
    bbox: list[float]
    centroid: list[float] | None = None
    confidence: float = 0.8
    zone: str | None = None
    reassociated: bool = False
    activity: str = "unknown"
    activity_confidence: float = 0.0
    activity_model_version: str = "echo-temporal-box-v1"


class ObjectNearbyIn(BaseModel):
    object_class: str
    object_id: str | None = None
    raw_track_id: int | None = None
    bbox: list[float]
    centroid: list[float] | None = None
    confidence: float = 0.8


class PersonEventIn(BaseModel):
    event_type: str
    person_num: int
    person_label: str | None = None
    raw_track_id: int | None = None
    ts: float
    first_seen_ts: float | None = None
    last_seen_ts: float | None = None
    bbox: list[float] | None = None
    centroid: list[float] | None = None
    confidence: float = 0.8


class PersonFrameIngestIn(BaseModel):
    camera_id: str
    ts: float | None = None
    session_id: str | None = None
    recording_id: str | None = None
    frame_w: int = 640
    frame_h: int = 360
    visible_person_count: int = 0
    people: list[PersonDetIn] = Field(default_factory=list)
    objects: list[ObjectNearbyIn] = Field(default_factory=list)
    events: list[PersonEventIn] = Field(default_factory=list)


@person_router.post("/person-tracking/ingest", dependencies=[Depends(require_key)])
def ingest_person_frame(req: PersonFrameIngestIn, db: Session = Depends(get_db)):
    return person_tracking_service.ingest_person_frame(db, req.model_dump())


@person_router.get("/person-tracking/people")
def list_tracked_people(
    camera_id: str | None = None,
    recording_id: str | None = None,
    session_id: str | None = None,
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    return {
        "privacy_note": person_tracking_service.PRIVACY_NOTICE,
        "people": person_tracking_service.list_people(
            db, camera_id=camera_id, recording_id=recording_id,
            session_id=session_id, limit=limit,
        ),
    }


@person_router.get("/person-tracking/people/{person_uid}")
def get_person_timeline(person_uid: str, db: Session = Depends(get_db)):
    tl = person_tracking_service.get_person_timeline(db, person_uid)
    if tl is None:
        raise HTTPException(404, "person track not found")
    return tl


@person_router.get("/person-tracking/people/{person_uid}/evidence")
def list_person_evidence(
    person_uid: str,
    limit: int = Query(default=30, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    person = db.get(PersonSessionTrack, person_uid)
    if person is None:
        raise HTTPException(404, "person track not found")

    observations_query = select(Observation)
    if person.recording_id:
        observations_query = observations_query.where(
            Observation.recording_id == person.recording_id,
            Observation.session_id == person.session_id,
        )
    else:
        observations_query = observations_query.where(
            Observation.session_id == person.session_id,
            Observation.camera_id == person.camera_id,
        )

    total = db.scalar(
        select(func.count()).select_from(observations_query.subquery())
    ) or 0
    rows = list(db.execute(
        observations_query
        .order_by(Observation.ts.asc(), Observation.observation_id.asc())
        .offset(offset)
        .limit(limit)
    ).scalars())
    next_offset = offset + len(rows)
    has_more = next_offset < total
    evidence_frames = []
    for row in rows:
        observation = memory_service.observation_dict(row)
        matching_people = [
            item for item in observation["objects"]
            if item.get("object_class") == "person"
            and item.get("label") == person.person_label
        ]
        if observation["snapshot_url"] and matching_people:
            observation["objects"] = matching_people
            evidence_frames.append(observation)

    return {
        "person_uid": person.person_uid,
        "recording_id": person.recording_id,
        "person_label": person.person_label,
        "evidence_frames": evidence_frames,
        "observations_total": total,
        "observations_scanned": len(rows),
        "limit": limit,
        "offset": offset,
        "has_more": has_more,
        "next_offset": next_offset if has_more else None,
    }


@person_router.get("/person-tracking/interactions")
def list_interactions(
    camera_id: str | None = None,
    recording_id: str | None = None,
    person_uid: str | None = None,
    db: Session = Depends(get_db),
):
    q = select(PersonObjectInteraction)
    if camera_id:
        q = q.where(PersonObjectInteraction.camera_id == camera_id)
    if recording_id:
        q = q.where(PersonObjectInteraction.recording_id == recording_id)
    if person_uid:
        q = q.where(PersonObjectInteraction.person_uid == person_uid)
    rows = db.execute(q.order_by(PersonObjectInteraction.last_ts.desc()).limit(200)).scalars()
    return {
        "interactions": [person_tracking_service.interaction_dict(r) for r in rows],
    }


@person_router.get("/person-tracking/activities")
def list_activity_events(
    camera_id: str | None = None,
    recording_id: str | None = None,
    session_id: str | None = None,
    person_uid: str | None = None,
    limit: int = Query(default=200, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    q = select(ActivityEvent)
    if camera_id:
        q = q.where(ActivityEvent.camera_id == camera_id)
    if recording_id:
        q = q.where(ActivityEvent.recording_id == recording_id)
    if session_id:
        q = q.where(ActivityEvent.session_id == session_id)
    if person_uid:
        q = q.where(ActivityEvent.person_uid == person_uid)
    rows = db.execute(q.order_by(ActivityEvent.ts_start.desc()).limit(limit)).scalars()
    return {
        "activities": [
            person_tracking_service.activity_event_dict(row) for row in rows
        ],
    }


class AppearancePersonSearchIn(BaseModel):
    person_uid: str
    recording_id: str | None = None
    session_id: str | None = None
    camera_id: str | None = None
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


@person_router.post("/appearance/search/upload", dependencies=[Depends(require_key)])
async def search_appearance_upload(
    file: UploadFile = File(...),
    recording_id: str | None = Form(default=None),
    session_id: str | None = Form(default=None),
    camera_id: str | None = Form(default=None),
    limit: int = Form(default=20),
    offset: int = Form(default=0),
    db: Session = Depends(get_db),
):
    try:
        content = await file.read(appearance_search_service.MAX_UPLOAD_BYTES + 1)
        await file.close()
        reference_image = appearance_search_service.validate_and_read_reference(
            content, file.content_type,
        )
        descriptor, bbox, detector = (
            appearance_search_service.detect_reference_descriptor(reference_image)
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"Appearance reference processing failed: {type(exc).__name__}") from exc

    bounded_limit = min(100, max(1, int(limit)))
    bounded_offset = max(0, int(offset))
    result = appearance_search_service.search_observations(
        db,
        descriptor,
        recording_id=recording_id,
        session_id=session_id,
        camera_id=camera_id,
        offset=bounded_offset,
        limit=bounded_limit,
    )
    return {
        **result,
        "reference": {
            "source": "uploaded_image",
            "bbox": bbox,
            "detector": detector,
            "retained": False,
        },
    }


@person_router.post("/appearance/search/person", dependencies=[Depends(require_key)])
def search_appearance_person(
    req: AppearancePersonSearchIn,
    db: Session = Depends(get_db),
):
    try:
        descriptor, reference, track_scope = (
            appearance_search_service.descriptor_from_track(db, req.person_uid)
        )
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    recording_id = req.recording_id or track_scope["recording_id"]
    session_id = req.session_id or track_scope["session_id"]
    camera_id = req.camera_id
    if track_scope["recording_id"]:
        recording_id = track_scope["recording_id"]
        session_id = track_scope["session_id"]
        camera_id = None
    elif track_scope["session_id"]:
        session_id = track_scope["session_id"]
        if req.camera_id:
            camera_id = req.camera_id
        else:
            camera_id = track_scope["camera_id"]

    result = appearance_search_service.search_observations(
        db,
        descriptor,
        recording_id=recording_id,
        session_id=session_id,
        camera_id=camera_id,
        scope_track_uid=req.person_uid,
        offset=req.offset,
        limit=req.limit,
        exclude_observation_id=reference.get("observation_id"),
    )
    return {
        **result,
        "reference": {
            "source": "existing_person_track",
            **reference,
        },
    }


# ---------------------------------------------- Historical Video Import ------
class ProcessImportIn(BaseModel):
    process_fps: float | None = None
    force: bool = False


class ImportSearchIn(BaseModel):
    query: str
    limit: int = 8


@person_router.post("/videos/import/upload", status_code=201, dependencies=[Depends(require_key)])
async def upload_historical_video(
    file: UploadFile = File(...),
    camera_name: str | None = Form(default=None),
    zone_name: str | None = Form(default=None),
    capture_ts: str | None = Form(default=None),
    notes: str | None = Form(default=None),
    auto_process: bool = Form(default=True),
    process_fps: float | None = Form(default=None),
    db: Session = Depends(get_db),
):
    rec = await video_import_service.save_uploaded_video(
        db,
        upload=file,
        camera_name=camera_name,
        zone_name=zone_name,
        capture_ts=capture_ts,
        notes=notes,
    )
    if auto_process:
        rec = video_import_service.start_processing(
            db, rec["recording_id"], process_fps=process_fps,
        )
    return rec


@person_router.get("/videos/import")
def list_imported_videos(
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    return {
        "videos": recording_service.list_recordings(db, source_type="imported", limit=limit),
    }


@person_router.get("/videos/import/{recording_id}")
def get_imported_video_detail(
    recording_id: str,
    include_observations: bool = True,
    db: Session = Depends(get_db),
):
    rec = recording_service.get_recording_detail(db, recording_id)
    if rec is None or rec.get("source_type") != "imported":
        raise HTTPException(404, "imported video not found")
    observations_query = select(Observation).where(Observation.recording_id == recording_id)
    observations_total = db.scalar(
        select(func.count()).select_from(observations_query.subquery())
    ) or 0
    observation_limit = 200
    obs = []
    if include_observations:
        obs = list(db.execute(
            observations_query
            .order_by(Observation.ts.asc(), Observation.observation_id.asc())
            .limit(observation_limit)
        ).scalars())
    rec["people"] = person_tracking_service.list_people(db, recording_id=recording_id)
    rec["observations"] = [memory_service.observation_dict(o) for o in obs]
    rec["observations_total"] = observations_total
    rec["observations_limit"] = observation_limit
    rec["observations_offset"] = 0
    rec["observations_has_more"] = observations_total > len(obs) if include_observations else observations_total > 0
    rec["observations_next_offset"] = len(obs) if include_observations and observations_total > len(obs) else (
        0 if not include_observations and observations_total > 0 else None
    )
    inters = list(db.execute(
        select(PersonObjectInteraction)
        .where(PersonObjectInteraction.recording_id == recording_id)
        .order_by(PersonObjectInteraction.first_ts.asc())
    ).scalars())
    rec["interactions"] = [person_tracking_service.interaction_dict(i) for i in inters]
    return rec


@person_router.get("/videos/import/{recording_id}/observations")
def list_imported_video_observations(
    recording_id: str,
    from_offset_s: float | None = Query(default=None, ge=0),
    to_offset_s: float | None = Query(default=None, ge=0),
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    rec = db.get(VideoRecording, recording_id)
    if rec is None or rec.source_type != "imported":
        raise HTTPException(404, "imported video not found")
    if from_offset_s is not None and to_offset_s is not None and to_offset_s < from_offset_s:
        raise HTTPException(422, "to_offset_s must be greater than or equal to from_offset_s")

    query = select(Observation).where(Observation.recording_id == recording_id)
    if from_offset_s is not None:
        query = query.where(Observation.ts >= float(rec.start_ts) + from_offset_s)
    if to_offset_s is not None:
        query = query.where(Observation.ts <= float(rec.start_ts) + to_offset_s)

    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    observations = list(db.execute(
        query.order_by(Observation.ts.asc(), Observation.observation_id.asc())
        .offset(offset)
        .limit(limit)
    ).scalars())
    next_offset = offset + len(observations)
    has_more = next_offset < total
    return {
        "recording_id": recording_id,
        "from_offset_s": from_offset_s,
        "to_offset_s": to_offset_s,
        "observations": [memory_service.observation_dict(o) for o in observations],
        "total": total,
        "limit": limit,
        "offset": offset,
        "has_more": has_more,
        "next_offset": next_offset if has_more else None,
    }


@person_router.post("/videos/import/{recording_id}/process", dependencies=[Depends(require_key)])
def process_imported_video(
    recording_id: str,
    req: ProcessImportIn | None = None,
    db: Session = Depends(get_db),
):
    body = req or ProcessImportIn()
    return video_import_service.start_processing(
        db, recording_id, process_fps=body.process_fps, force=body.force,
    )


@person_router.post("/videos/import/{recording_id}/cancel", dependencies=[Depends(require_key)])
def cancel_imported_video_processing(recording_id: str, db: Session = Depends(get_db)):
    return video_import_service.cancel_processing(db, recording_id)


@person_router.post("/videos/import/{recording_id}/search")
def search_imported_video(
    recording_id: str,
    req: ImportSearchIn,
    db: Session = Depends(get_db),
):
    rec = recording_service.get_recording_detail(db, recording_id)
    if rec is None or rec.get("source_type") != "imported":
        raise HTTPException(404, "imported video not found")
    return search_service.search(db, req.query, limit=req.limit, recording_id=recording_id)


@person_router.delete("/videos/import/{recording_id}", dependencies=[Depends(require_key)])
def delete_imported_video(recording_id: str, db: Session = Depends(get_db)):
    return video_import_service.delete_imported_video(db, recording_id)
