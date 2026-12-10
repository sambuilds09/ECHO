"""Local Video Recording & Timestamp Synchronization service.

Provides:
- Start/Stop local recording per camera with unique recording_id
- Appending camera JPEG/BGR frames to local MP4 files in RECORDINGS_DIR
- Exact 1:1 timestamp <-> frame index synchronization (frame_timestamps_json)
- Safe frame extraction at any timestamp or recording offset for browser playback
- Path-validated local deletion (never exposes or deletes outside RECORDINGS_DIR)
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import RECORDINGS_DIR
from ..models import Camera, PersonObjectInteraction, PersonSessionTrack, PersonTrackPoint, VideoRecording
from .media_manager_service import resolve_safe_path


@dataclass
class _ActiveWriter:
    recording_id: str
    camera_id: str
    rel_path: str
    abs_path: Path
    fps: float
    writer: object | None = None
    width: int = 0
    height: int = 0
    live_frames: list[tuple[float, bytes]] = field(default_factory=list)


_LOCK = threading.Lock()
_ACTIVE_WRITERS: dict[str, _ActiveWriter] = {}


def _recording_path(recording_id: str, ts: float) -> tuple[str, Path]:
    day = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")
    folder = RECORDINGS_DIR / day
    folder.mkdir(parents=True, exist_ok=True)
    rel = f"{day}/{recording_id}.mp4"
    return rel, RECORDINGS_DIR / rel


def recording_dict(rec: VideoRecording) -> dict:
    ts_list = rec.frame_timestamps_json or []
    return {
        "recording_id": rec.recording_id,
        "camera_id": rec.camera_id,
        "camera_name": rec.camera_name or rec.camera_id,
        "zone_name": rec.zone_name,
        "session_id": rec.session_id,
        "source_type": rec.source_type or "live",
        "status": rec.status,
        "original_filename": rec.original_filename,
        "file_path": rec.file_path,
        "file_size_bytes": rec.file_size_bytes,
        "video_url": f"/api/recordings/{rec.recording_id}/video" if rec.file_path else None,
        "mime_type": rec.mime_type,
        "start_ts": rec.start_ts,
        "end_ts": rec.end_ts,
        "capture_ts": rec.capture_ts,
        "capture_ts_source": rec.capture_ts_source,
        "import_ts": rec.import_ts,
        "duration_s": round(float(rec.duration_s or 0.0), 3),
        "fps": rec.fps,
        "frame_count": rec.frame_count,
        "width": rec.width,
        "height": rec.height,
        "first_frame_ts": ts_list[0] if ts_list else rec.start_ts,
        "last_frame_ts": ts_list[-1] if ts_list else rec.end_ts,
        "processing_status": rec.processing_status or "ready",
        "processing_progress": round(float(rec.processing_progress or 0.0), 1),
        "processing_fps": rec.processing_fps,
        "processed_frames": rec.processed_frames or 0,
        "total_frames": rec.total_frames or 0,
        "processing_error": rec.processing_error,
        "analysis_summary": rec.analysis_summary or {},
        "source": rec.source,
        "notes": rec.notes,
    }


def get_active_recording(db: Session, camera_id: str) -> VideoRecording | None:
    return db.execute(
        select(VideoRecording).where(
            VideoRecording.camera_id == camera_id,
            VideoRecording.status == "recording",
        ).order_by(VideoRecording.start_ts.desc()).limit(1)
    ).scalars().first()


def start_recording(
    db: Session,
    camera_id: str,
    fps: float = 4.0,
    width: int = 640,
    height: int = 360,
    source: str = "camera_recording",
    notes: str | None = None,
    ts: float | None = None,
    session_id: str | None = None,
) -> dict:
    now = float(ts if ts is not None else time.time())
    if db.get(Camera, camera_id) is None:
        db.add(Camera(camera_id=camera_id, name=camera_id, mode="model"))
        db.flush()

    existing = get_active_recording(db, camera_id)
    if existing is not None:
        with _LOCK:
            if camera_id not in _ACTIVE_WRITERS and existing.file_path:
                _ACTIVE_WRITERS[camera_id] = _ActiveWriter(
                    recording_id=existing.recording_id,
                    camera_id=camera_id,
                    rel_path=existing.file_path,
                    abs_path=RECORDINGS_DIR / existing.file_path,
                    fps=existing.fps or fps,
                )
        return {**recording_dict(existing), "already_recording": True}

    rec_id = f"REC_{uuid.uuid4().hex[:12].upper()}"
    sess_id = session_id or f"SESS_{uuid.uuid4().hex[:10].upper()}"
    rel_path, abs_path = _recording_path(rec_id, now)
    rec = VideoRecording(
        recording_id=rec_id,
        camera_id=camera_id,
        session_id=sess_id,
        status="recording",
        file_path=rel_path,
        mime_type="video/mp4",
        start_ts=now,
        end_ts=now,
        duration_s=0.0,
        fps=max(1.0, float(fps)),
        frame_count=0,
        width=int(width),
        height=int(height),
        frame_timestamps_json=[],
        source=source,
        notes=notes,
    )
    db.add(rec)
    db.commit()

    with _LOCK:
        _ACTIVE_WRITERS[camera_id] = _ActiveWriter(
            recording_id=rec_id,
            camera_id=camera_id,
            rel_path=rel_path,
            abs_path=abs_path,
            fps=max(1.0, float(fps)),
        )
    return {**recording_dict(rec), "already_recording": False}


def _open_cv_writer(abs_path: Path, fps: float, w: int, h: int):
    import cv2
    for fourcc_name in ("mp4v", "avc1"):
        vw = cv2.VideoWriter(str(abs_path), cv2.VideoWriter_fourcc(*fourcc_name), fps, (w, h))
        if vw.isOpened():
            return vw
        vw.release()
    return None


def append_frame(
    db: Session,
    camera_id: str,
    jpeg_bytes: bytes,
    ts: float | None = None,
) -> dict | None:
    """Append one JPEG frame to an active recording for `camera_id`."""
    rec = get_active_recording(db, camera_id)
    if rec is None:
        return None
    frame_ts = float(ts if ts is not None else time.time())

    import cv2
    import numpy as np

    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]

    with _LOCK:
        aw = _ACTIVE_WRITERS.get(camera_id)
        if aw is None or aw.recording_id != rec.recording_id:
            rel = rec.file_path or _recording_path(rec.recording_id, rec.start_ts)[0]
            rec.file_path = rel
            aw = _ActiveWriter(
                recording_id=rec.recording_id,
                camera_id=camera_id,
                rel_path=rel,
                abs_path=RECORDINGS_DIR / rel,
                fps=rec.fps or 4.0,
            )
            _ACTIVE_WRITERS[camera_id] = aw

        if aw.writer is None:
            aw.width, aw.height = w, h
            aw.abs_path.parent.mkdir(parents=True, exist_ok=True)
            aw.writer = _open_cv_writer(aw.abs_path, aw.fps, w, h)
        elif (w, h) != (aw.width, aw.height):
            bgr = cv2.resize(bgr, (aw.width, aw.height))

        if aw.writer is not None:
            aw.writer.write(bgr)

        # Keep live scrub buffer while recording is active (bounded to 600 frames)
        aw.live_frames.append((frame_ts, jpeg_bytes))
        if len(aw.live_frames) > 600:
            aw.live_frames.pop(0)

    ts_list = list(rec.frame_timestamps_json or [])
    if rec.frame_count == 0 and frame_ts < rec.start_ts:
        rec.start_ts = frame_ts
    ts_list.append(round(frame_ts, 4))
    rec.frame_timestamps_json = ts_list
    rec.frame_count = len(ts_list)
    rec.width = aw.width or w
    rec.height = aw.height or h
    rec.end_ts = max(rec.end_ts or frame_ts, frame_ts)
    rec.duration_s = max(0.0, float(rec.end_ts) - float(rec.start_ts))
    db.commit()
    return {
        "recording_id": rec.recording_id,
        "frame_index": rec.frame_count - 1,
        "video_offset_s": round(frame_ts - float(rec.start_ts), 3),
    }


def stop_recording(
    db: Session,
    camera_id: str | None = None,
    recording_id: str | None = None,
    ts: float | None = None,
) -> dict | None:
    rec: VideoRecording | None = None
    if recording_id:
        rec = db.get(VideoRecording, recording_id)
    elif camera_id:
        rec = get_active_recording(db, camera_id)
    if rec is None:
        return None

    with _LOCK:
        aw = _ACTIVE_WRITERS.get(rec.camera_id)
        if aw is not None and aw.recording_id == rec.recording_id:
            if aw.writer is not None:
                try:
                    aw.writer.release()
                except Exception:
                    pass
                aw.writer = None
            _ACTIVE_WRITERS.pop(rec.camera_id, None)

    rec.status = "stopped"
    end_t = float(ts if ts is not None else (rec.end_ts or time.time()))
    if rec.frame_timestamps_json:
        end_t = max(end_t, float(rec.frame_timestamps_json[-1]))
    rec.end_ts = end_t
    rec.duration_s = max(float(rec.duration_s or 0.0), max(0.0, end_t - float(rec.start_ts)))
    db.commit()
    return recording_dict(rec)


def list_recordings(
    db: Session,
    camera_id: str | None = None,
    source_type: str | None = None,
    limit: int = 50,
) -> list[dict]:
    q = select(VideoRecording)
    if camera_id:
        q = q.where(VideoRecording.camera_id == camera_id)
    if source_type:
        q = q.where(VideoRecording.source_type == source_type)
    rows = db.execute(q.order_by(VideoRecording.created_at.desc(), VideoRecording.start_ts.desc()).limit(limit)).scalars()
    return [recording_dict(r) for r in rows]


def get_recording_detail(db: Session, recording_id: str) -> dict | None:
    rec = db.get(VideoRecording, recording_id)
    if rec is None:
        return None
    d = recording_dict(rec)
    d["frame_timestamps"] = rec.frame_timestamps_json or []
    return d


def get_recording_video_path(db: Session, recording_id: str) -> Path | None:
    rec = db.get(VideoRecording, recording_id)
    if rec is None or not rec.file_path:
        return None
    return resolve_safe_path(RECORDINGS_DIR, rec.file_path)


def get_recording_frame_jpeg(
    db: Session,
    recording_id: str,
    offset_s: float | None = None,
    ts: float | None = None,
) -> tuple[bytes, int, float, float] | None:
    """Return (jpeg_bytes, frame_idx, frame_ts, video_offset_s) nearest to offset_s or ts."""
    rec = db.get(VideoRecording, recording_id)
    if rec is None:
        return None

    target_ts = ts if ts is not None else (
        float(rec.start_ts) + float(offset_s) if offset_s is not None else float(rec.start_ts)
    )

    # Check live active buffer first when still recording
    with _LOCK:
        aw = _ACTIVE_WRITERS.get(rec.camera_id)
        if aw is not None and aw.recording_id == recording_id and aw.live_frames:
            best_i = min(range(len(aw.live_frames)), key=lambda i: abs(aw.live_frames[i][0] - target_ts))
            fts, jbytes = aw.live_frames[best_i]
            return jbytes, best_i, fts, round(fts - float(rec.start_ts), 3)

    ts_list = rec.frame_timestamps_json or []
    is_imported = (rec.source_type or "live") == "imported"
    if is_imported and offset_s is not None:
        eff_offset = max(0.0, min(float(offset_s), float(rec.duration_s or offset_s)))
        frame_idx = max(0, int(round(eff_offset * float(rec.fps or 10.0))))
        frame_ts = float(rec.start_ts) + eff_offset
    elif is_imported and ts is not None:
        eff_offset = max(0.0, float(ts) - float(rec.start_ts))
        frame_idx = max(0, int(round(eff_offset * float(rec.fps or 10.0))))
        frame_ts = float(ts)
    elif ts_list:
        frame_idx = min(range(len(ts_list)), key=lambda i: abs(float(ts_list[i]) - target_ts))
        frame_ts = float(ts_list[frame_idx])
    else:
        frame_idx = max(0, int(round((target_ts - float(rec.start_ts)) * (rec.fps or 4.0))))
        frame_ts = target_ts

    path = resolve_safe_path(RECORDINGS_DIR, rec.file_path)
    if path is None:
        return None

    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if is_imported and offset_s is not None:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(offset_s) * 1000.0))
            ok, frame = cap.read()
            if ok and frame is not None:
                ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok_enc:
                    return buf.tobytes(), frame_idx, frame_ts, round(frame_ts - float(rec.start_ts), 3)
        if total > 0:
            frame_idx = min(max(0, frame_idx), total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
            frame_idx = 0
        if not ok or frame is None:
            return None
        ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok_enc:
            return None
        return buf.tobytes(), frame_idx, frame_ts, round(frame_ts - float(rec.start_ts), 3)
    finally:
        cap.release()


def delete_recording(db: Session, recording_id: str, delete_tracks: bool = False) -> dict | None:
    rec = db.get(VideoRecording, recording_id)
    if rec is None:
        return None

    if rec.status == "recording":
        stop_recording(db, recording_id=recording_id)
        rec = db.get(VideoRecording, recording_id)
        if rec is None:
            return None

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

    tracks_deleted = 0
    if delete_tracks:
        tracks = list(db.execute(
            select(PersonSessionTrack).where(PersonSessionTrack.recording_id == recording_id)
        ).scalars())
        for tr in tracks:
            db.delete(tr)
            tracks_deleted += 1
    else:
        for tr in db.execute(select(PersonSessionTrack).where(PersonSessionTrack.recording_id == recording_id)).scalars():
            tr.recording_id = None
        for pt in db.execute(select(PersonTrackPoint).where(PersonTrackPoint.recording_id == recording_id)).scalars():
            pt.recording_id = None
        for inter in db.execute(select(PersonObjectInteraction).where(PersonObjectInteraction.recording_id == recording_id)).scalars():
            inter.recording_id = None

    db.delete(rec)
    db.commit()
    return {
        "recording_id": recording_id,
        "deleted": True,
        "file_deleted": file_deleted,
        "tracks_deleted": tracks_deleted,
    }
