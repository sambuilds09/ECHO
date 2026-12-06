"""Historical Video Import & Isolated Processing service.

Handles:
- Validated streaming upload of MP4/AVI/MOV/MKV inside RECORDINGS_DIR
- Configurable max upload size enforcement & container/frame verification
- Background/synchronous video processing adapter reusing edge YOLO+ByteTrack +
  PersonSessionTracker + physical-world memory services
- Per-video isolated session/camera scope (never merges across videos or
  pollutes live cameras)
- Cancellation, restart recovery, and complete safe deletion
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException, UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import (
    BASE_DIR,
    DEFAULT_IMPORT_PROCESS_FPS,
    MAX_UPLOAD_BYTES,
    RECORDINGS_DIR,
)
from ..db import SessionLocal
from ..models import (
    Camera,
    GraphNode,
    Observation,
    PersonSessionTrack,
    PhysicalObject,
    VideoRecording,
)
from . import memory_service, person_tracking_service
from .media_manager_service import (
    _delete_observation_internal,
    _remove_graph_node_and_bridge,
    resolve_safe_path,
)
from .recording_service import recording_dict

_EDGE_DIR = str(BASE_DIR / "edge")
if _EDGE_DIR not in sys.path:
    sys.path.insert(0, _EDGE_DIR)

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MIME_BY_EXT = {
    ".mp4": "video/mp4",
    ".avi": "video/x-msvideo",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
}

_JOB_LOCK = threading.Lock()
_CANCEL_EVENTS: dict[str, threading.Event] = {}
_WORKER_THREADS: dict[str, threading.Thread] = {}


def _sanitize_filename(name: str | None) -> str:
    base = Path(str(name or "video.mp4").replace("\\", "/")).name
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return clean or "imported_video.mp4"


def parse_capture_timestamp(raw: str | float | int | None) -> float | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    try:
        iso = s.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError as exc:
        raise HTTPException(422, f"Invalid capture_ts format: {raw!r}") from exc


async def save_uploaded_video(
    db: Session,
    upload: UploadFile,
    camera_name: str | None = None,
    zone_name: str | None = None,
    capture_ts: str | float | int | None = None,
    notes: str | None = None,
    max_upload_bytes: int | None = None,
) -> dict:
    """Validate, stream-save inside RECORDINGS_DIR, probe video metadata, and
    persist an isolated VideoRecording row."""
    from video_processor import probe_video_metadata

    orig_name = _sanitize_filename(upload.filename)
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            415,
            f"Unsupported video format '{ext or 'unknown'}'. Supported: MP4, AVI, MOV, MKV.",
        )

    limit_bytes = int(max_upload_bytes if max_upload_bytes is not None else MAX_UPLOAD_BYTES)
    import_ts = time.time()
    parsed_capture_ts = parse_capture_timestamp(capture_ts)

    rec_id = f"IMP_{uuid.uuid4().hex[:12].upper()}"
    sess_id = f"VSESS_{uuid.uuid4().hex[:10].upper()}"
    iso_cam_id = f"imp_{rec_id.lower()}"

    day = datetime.fromtimestamp(import_ts, timezone.utc).strftime("%Y-%m-%d")
    folder = RECORDINGS_DIR / "imported" / day
    folder.mkdir(parents=True, exist_ok=True)
    rel_path = f"imported/{day}/{rec_id}{ext}"
    abs_path = (RECORDINGS_DIR / rel_path).resolve()

    if not abs_path.is_relative_to(RECORDINGS_DIR.resolve()):
        raise HTTPException(400, "Invalid storage path")

    size = 0
    chunk_size = 1024 * 1024  # 1 MB streaming chunks — never loads file into RAM
    try:
        with open(abs_path, "wb") as out_f:
            while True:
                chunk = await upload.read(chunk_size)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit_bytes:
                    raise HTTPException(
                        413,
                        f"Uploaded video exceeds maximum allowed size ({limit_bytes} bytes).",
                    )
                out_f.write(chunk)
    except Exception:
        abs_path.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()

    if size == 0:
        abs_path.unlink(missing_ok=True)
        raise HTTPException(422, "Uploaded video file is empty")

    # Validate container & readable video frames using OpenCV
    try:
        meta = probe_video_metadata(abs_path)
    except Exception as exc:
        abs_path.unlink(missing_ok=True)
        raise HTTPException(422, f"Invalid or unreadable video file: {exc}") from exc

    cam_label = (camera_name or "").strip() or Path(orig_name).stem or rec_id
    zone_clean = (zone_name or "").strip() or None

    db.add(Camera(
        camera_id=iso_cam_id,
        name=cam_label,
        location_desc=zone_clean or f"Imported video ({orig_name})",
        mode="model",
        is_active=False,
    ))
    db.flush()

    start_ts = parsed_capture_ts if parsed_capture_ts is not None else 0.0
    end_ts = start_ts + float(meta["duration_s"])

    rec = VideoRecording(
        recording_id=rec_id,
        camera_id=iso_cam_id,
        camera_name=cam_label,
        zone_name=zone_clean,
        session_id=sess_id,
        source_type="imported",
        status="imported",
        original_filename=orig_name,
        file_path=rel_path,
        file_size_bytes=size,
        mime_type=MIME_BY_EXT.get(ext, "video/mp4"),
        start_ts=start_ts,
        end_ts=end_ts,
        capture_ts=parsed_capture_ts,
        capture_ts_source="user_provided" if parsed_capture_ts is not None else "unverified_relative",
        import_ts=import_ts,
        duration_s=meta["duration_s"],
        fps=meta["fps"],
        frame_count=meta["frame_count"],
        width=meta["width"],
        height=meta["height"],
        frame_timestamps_json=[],
        processing_status="ready",
        processing_progress=0.0,
        processing_fps=None,
        processed_frames=0,
        total_frames=meta["frame_count"],
        processing_error=None,
        source="imported_video",
        notes=notes,
    )
    db.add(rec)
    db.commit()
    return recording_dict(rec)


def _purge_imported_video_data(db: Session, rec: VideoRecording) -> None:
    """Remove prior observations, person tracks, interactions, and scoped
    physical objects belonging exclusively to `rec.recording_id`."""
    obs_ids = [
        o.observation_id
        for o in db.execute(
            select(Observation).where(Observation.recording_id == rec.recording_id)
        ).scalars()
    ]
    for oid in obs_ids:
        _delete_observation_internal(db, oid, delete_unshared_media=True)

    for pt in db.execute(
        select(PersonSessionTrack).where(PersonSessionTrack.recording_id == rec.recording_id)
    ).scalars():
        db.delete(pt)

    for po in db.execute(
        select(PhysicalObject).where(PhysicalObject.recording_id == rec.recording_id)
    ).scalars():
        _remove_graph_node_and_bridge(db, f"object:{po.object_id}")
        db.delete(po)

    rec.frame_timestamps_json = []
    rec.processed_frames = 0
    rec.processing_progress = 0.0
    rec.processing_error = None
    db.flush()


def _execute_processing(
    recording_id: str,
    process_fps: float,
    detector=None,
    cancel_ev: threading.Event | None = None,
) -> None:
    from video_processor import iter_imported_video_frames

    db = SessionLocal()
    try:
        rec = db.get(VideoRecording, recording_id)
        if rec is None:
            return
        abs_path = resolve_safe_path(RECORDINGS_DIR, rec.file_path)
        if abs_path is None:
            rec.processing_status = "failed"
            rec.processing_error = "Video file missing or outside recordings directory"
            db.commit()
            return

        rec.processing_status = "processing"
        rec.processing_error = None
        rec.processing_fps = process_fps
        db.commit()

        sampled_ts: list[float] = []
        processed = 0
        total_detections = 0
        unique_classes: set[str] = set()
        warning_messages: list[str] = []
        started_at = time.time()
        person_tracks_seen: set[str] = set()
        object_tracks_seen: set[str] = set()

        for msg in iter_imported_video_frames(
            abs_path,
            camera_id=rec.camera_id,
            base_capture_ts=rec.start_ts,
            process_fps=process_fps,
            detector=detector,
            cancel_check=(lambda: cancel_ev.is_set()) if cancel_ev else None,
        ):
            kind = msg["kind"]
            if kind == "cancelled":
                rec.processing_status = "cancelled"
                rec.processing_error = "Processing cancelled by user"
                rec.frame_timestamps_json = sampled_ts
                rec.processed_frames = processed
                db.commit()
                return

            if kind == "eof_events":
                person_tracking_service.ingest_person_frame(
                    db,
                    {
                        "camera_id": rec.camera_id,
                        "frame_w": rec.width,
                        "frame_h": rec.height,
                        "visible_person_count": 0,
                        "people": [],
                        "objects": [],
                        "events": msg["person_payload"].get("events") or [],
                        "session_id": rec.session_id,
                        "recording_id": rec.recording_id,
                        "ts": msg["ts"],
                    },
                )
                continue

            if kind == "frame":
                offset_s = msg["offset_s"]
                ts = msg["ts"]
                sampled_ts.append(ts)
                processed += 1
                total_detections += len(msg.get("objects") or [])
                for item in msg.get("objects") or []:
                    cls = str(item.get("object_class") or "").strip().lower()
                    if cls:
                        unique_classes.add(cls)
                    track_uid = item.get("track_uid")
                    if track_uid:
                        if cls == "person":
                            person_tracks_seen.add(track_uid)
                        else:
                            object_tracks_seen.add(track_uid)

                if msg["objects"]:
                    memory_service.ingest_observation(
                        db,
                        camera_id=rec.camera_id,
                        ts=ts,
                        objects=msg["objects"],
                        jpeg_bytes=msg["jpeg_bytes"],
                        source="imported_video",
                        zone_name=rec.zone_name,
                        frame_w=msg["width"],
                        frame_h=msg["height"],
                        evaluate_protection=False,
                        recording_id=rec.recording_id,
                        session_id=rec.session_id,
                        video_offset_s=offset_s,
                    )

                p_payload = msg["person_payload"]
                if p_payload["people"] or p_payload["events"]:
                    person_tracking_service.ingest_person_frame(
                        db,
                        {
                            **p_payload,
                            "session_id": rec.session_id,
                            "recording_id": rec.recording_id,
                        },
                    )

                rec.processed_frames = processed
                rec.frame_timestamps_json = sampled_ts
                if msg["progress"] > rec.processing_progress:
                    rec.processing_progress = msg["progress"]
                db.commit()

        rec.processing_status = "completed"
        rec.processing_progress = 100.0
        rec.processed_frames = processed
        rec.frame_timestamps_json = sampled_ts
        if sampled_ts:
            rec.end_ts = max(float(rec.end_ts or rec.start_ts), sampled_ts[-1])

        observations_count = db.scalar(
            select(func.count()).select_from(Observation).where(
                Observation.recording_id == recording_id
            )
        ) or 0
        evidence_count = db.scalar(
            select(func.count()).select_from(Observation).where(
                Observation.recording_id == recording_id,
                Observation.snapshot_path.is_not(None),
            )
        ) or 0
        person_track_count = db.scalar(
            select(func.count()).select_from(PersonSessionTrack).where(
                PersonSessionTrack.recording_id == recording_id
            )
        ) or 0
        object_track_count = len(object_tracks_seen)
        if total_detections == 0:
            warning_messages.append(
                "No supported objects were detected; this is not a successful intelligence extraction."
            )
        if processed == 0:
            warning_messages.append("No frames were processed.")

        rec.analysis_summary = {
            "extraction_status": "NO_USEFUL_DETECTIONS" if total_detections == 0 else "DETECTIONS_FOUND",
            "total_frames_processed": processed,
            "total_detections": total_detections,
            "unique_object_classes": sorted(unique_classes),
            "person_tracks": person_track_count,
            "object_tracks": object_track_count,
            "observation_count": observations_count,
            "evidence_count": evidence_count,
            "processing_duration_s": round(time.time() - started_at, 3),
            "warnings": warning_messages,
            "errors": [],
        }
        if total_detections == 0:
            rec.processing_error = "Processing completed without useful detections."
        db.commit()
    except Exception as exc:
        try:
            rec = db.get(VideoRecording, recording_id)
            if rec is not None:
                rec.processing_status = "failed"
                rec.processing_error = f"{type(exc).__name__}: {exc}"
                db.commit()
        except Exception:
            pass
    finally:
        db.close()
        with _JOB_LOCK:
            _CANCEL_EVENTS.pop(recording_id, None)
            _WORKER_THREADS.pop(recording_id, None)


def start_processing(
    db: Session,
    recording_id: str,
    process_fps: float | None = None,
    force: bool = False,
    sync: bool = False,
    detector=None,
) -> dict:
    rec = db.get(VideoRecording, recording_id)
    if rec is None:
        raise HTTPException(404, "imported video not found")
    if rec.source_type != "imported":
        raise HTTPException(400, "recording is a live capture, not an imported video")

    if rec.processing_status in ("queued", "processing"):
        raise HTTPException(409, "Video is already queued or processing")

    if rec.processing_status == "completed" and not force:
        return {**recording_dict(rec), "already_processed": True}

    fps = max(0.2, float(process_fps if process_fps is not None else DEFAULT_IMPORT_PROCESS_FPS))
    _purge_imported_video_data(db, rec)
    rec.processing_status = "queued"
    rec.processing_progress = 0.0
    rec.processing_fps = fps
    rec.processing_error = None
    db.commit()

    cancel_ev = threading.Event()
    with _JOB_LOCK:
        _CANCEL_EVENTS[recording_id] = cancel_ev

    if sync:
        _execute_processing(recording_id, fps, detector=detector, cancel_ev=cancel_ev)
        db.expire_all()
        rec2 = db.get(VideoRecording, recording_id)
        return recording_dict(rec2)

    t = threading.Thread(
        target=_execute_processing,
        args=(recording_id, fps, detector, cancel_ev),
        daemon=True,
        name=f"echo-import-{recording_id}",
    )
    with _JOB_LOCK:
        _WORKER_THREADS[recording_id] = t
    t.start()
    return recording_dict(rec)


def cancel_processing(db: Session, recording_id: str) -> dict:
    rec = db.get(VideoRecording, recording_id)
    if rec is None:
        raise HTTPException(404, "imported video not found")

    with _JOB_LOCK:
        ev = _CANCEL_EVENTS.get(recording_id)
        th = _WORKER_THREADS.get(recording_id)
    if ev is not None:
        ev.set()
    rec.processing_status = "cancelled"
    rec.processing_error = "Processing cancelled by user"
    rec.processing_progress = min(float(rec.processing_progress or 0.0), 99.0)
    db.commit()
    if th is None and rec.processing_status in ("queued", "processing"):
        pass
    elif th is not None:
        th.join(timeout=3.0)
        db.expire_all()
        rec = db.get(VideoRecording, recording_id)
    return recording_dict(rec)


def delete_imported_video(db: Session, recording_id: str) -> dict:
    rec = db.get(VideoRecording, recording_id)
    if rec is None:
        raise HTTPException(404, "imported video not found")

    with _JOB_LOCK:
        ev = _CANCEL_EVENTS.get(recording_id)
        th = _WORKER_THREADS.get(recording_id)
    if ev is not None:
        ev.set()
    if th is not None and th.is_alive():
        th.join(timeout=5.0)

    db.expire_all()
    rec = db.get(VideoRecording, recording_id)
    if rec is None:
        raise HTTPException(404, "imported video not found")

    cam_id = rec.camera_id
    _purge_imported_video_data(db, rec)

    file_deleted = False
    path = resolve_safe_path(RECORDINGS_DIR, rec.file_path)
    if path is not None:
        try:
            path.unlink()
            file_deleted = True
            parent = path.parent
            root = RECORDINGS_DIR.resolve()
            if parent != root and parent.is_relative_to(root) and not any(parent.iterdir()):
                parent.rmdir()
        except Exception:
            file_deleted = False

    db.delete(rec)
    db.flush()

    if cam_id.startswith("imp_"):
        _remove_graph_node_and_bridge(db, f"camera:{cam_id}")
        cam = db.get(Camera, cam_id)
        if cam is not None:
            db.delete(cam)

    db.commit()
    return {
        "recording_id": recording_id,
        "deleted": True,
        "file_deleted": file_deleted,
    }
