"""Person Tracking, Trajectory Memory & Conservative Object-Interaction service.

Privacy & safety invariants:
- No facial recognition, no biometric embeddings, no real-world identity inference.
- Person IDs (`Person #1`, `Person #2`, ...) are strictly camera-session-scoped.
- Object interactions are derived ONLY from multi-frame visual+temporal
  proximity/overlap and never assert "carried", "picked up", or "stole"
  from proximity alone; uncertain associations are marked UNVERIFIED.
"""
from __future__ import annotations

import math
import re
import time
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import (
    ActivityEvent,
    Camera,
    Observation,
    PersonObjectInteraction,
    PersonSessionTrack,
    PersonTrackPoint,
    VideoRecording,
)
from .object_identity import resolve_zone
from .recording_service import get_active_recording

IST = timezone(timedelta(hours=5, minutes=30))
PRIVACY_NOTICE = (
    "Session-local tracking IDs (e.g. Person #1) are temporary camera-session "
    "labels only — ECHO uses no facial recognition and makes no real-world or "
    "cross-camera identity claims."
)


def _fmt_ts(ts: float) -> str:
    if ts < 86_400_000:
        return f"+{ts:.1f}s in video"
    dt = datetime.fromtimestamp(ts, IST)
    hour12 = dt.hour % 12 or 12
    ampm = "AM" if dt.hour < 12 else "PM"
    return f"{hour12}:{dt.minute:02d}:{dt.second:02d} {ampm} ({dt.strftime('%b')} {dt.day})"


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ax, ay, aw, ah = [float(v) for v in a[:4]]
    bx, by, bw, bh = [float(v) for v in b[:4]]
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _bbox_edge_distance(a: list[float], b: list[float]) -> float:
    ax, ay, aw, ah = [float(v) for v in a[:4]]
    bx, by, bw, bh = [float(v) for v in b[:4]]
    dx = max(0.0, max(ax, bx) - min(ax + aw, bx + bw))
    dy = max(0.0, max(ay, by) - min(ay + ah, by + bh))
    return math.hypot(dx, dy)


def _downsample_waypoints(pts: list[dict], max_points: int = 120) -> list[dict]:
    if len(pts) <= max_points:
        return pts
    step = len(pts) / float(max_points)
    out = [pts[int(i * step)] for i in range(max_points - 1)]
    out.append(pts[-1])
    return out


def person_track_dict(tr: PersonSessionTrack) -> dict:
    return {
        "person_uid": tr.person_uid,
        "camera_id": tr.camera_id,
        "session_id": tr.session_id,
        "recording_id": tr.recording_id,
        "person_label": tr.person_label,
        "person_num": tr.person_num,
        "raw_track_id": tr.raw_track_id,
        "status": tr.status,
        "first_seen_ts": tr.first_seen_ts,
        "last_seen_ts": tr.last_seen_ts,
        "visible_duration_s": round(float(tr.visible_duration_s or 0.0), 2),
        "entry_ts": tr.entry_ts,
        "exit_ts": tr.exit_ts,
        "avg_confidence": round(float(tr.avg_confidence or 0.0), 3),
        "best_confidence": round(float(tr.best_confidence or 0.0), 3),
        "point_count": tr.point_count,
        "distance_px": round(float(tr.distance_px or 0.0), 1),
        "zones_visited": tr.zones_visited_json or [],
        "trajectory": tr.trajectory_summary_json or [],
        "reassociation_count": tr.reassociation_count,
        "privacy_note": PRIVACY_NOTICE,
    }


def interaction_dict(inter: PersonObjectInteraction) -> dict:
    return {
        "interaction_id": inter.interaction_id,
        "person_uid": inter.person_uid,
        "person_label": inter.person_label,
        "camera_id": inter.camera_id,
        "recording_id": inter.recording_id,
        "object_class": inter.object_class,
        "object_id": inter.object_id,
        "relation_label": inter.relation_label,
        "verification_status": inter.verification_status,
        "verified": bool(inter.verified),
        "evidence_note": inter.evidence_note,
        "first_ts": inter.first_ts,
        "last_ts": inter.last_ts,
        "duration_s": round(float(inter.duration_s or 0.0), 2),
        "frame_count": inter.frame_count,
        "min_distance_px": round(float(inter.min_distance_px or 0.0), 1),
        "max_iou": round(float(inter.max_iou or 0.0), 3),
        "confidence": round(float(inter.confidence or 0.0), 3),
        "video_offset_s": inter.video_offset_s,
    }


def activity_event_dict(event: ActivityEvent) -> dict:
    return {
        "activity_event_id": event.activity_event_id,
        "person_uid": event.person_uid,
        "person_label": event.person_label,
        "camera_id": event.camera_id,
        "session_id": event.session_id,
        "recording_id": event.recording_id,
        "activity": event.activity,
        "status": event.status,
        "ts_start": event.ts_start,
        "ts_end": event.ts_end,
        "confidence": round(float(event.confidence or 0.0), 3),
        "model_version": event.model_version,
        "bbox": event.bbox,
        "video_offset_s": event.video_offset_s,
        "evidence_frame_url": event.evidence_frame_url,
        "evidence_frame_path": event.evidence_frame_path,
    }


def _resolve_session_id(db: Session, camera_id: str, active_rec: VideoRecording | None,
                        explicit_session: str | None) -> str:
    if explicit_session:
        return explicit_session
    if active_rec and active_rec.session_id:
        return active_rec.session_id
    latest = db.execute(
        select(PersonSessionTrack).where(
            PersonSessionTrack.camera_id == camera_id,
        ).order_by(PersonSessionTrack.last_seen_ts.desc()).limit(1)
    ).scalars().first()
    if latest and latest.session_id:
        return latest.session_id
    return f"SESS_{uuid.uuid4().hex[:10].upper()}"


def _update_interactions(
    db: Session,
    camera_id: str,
    ts: float,
    video_offset_s: float | None,
    recording_id: str | None,
    person_rows: list[tuple[PersonSessionTrack, list[float], float]],
    objects: list[dict],
) -> list[dict]:
    updated: list[dict] = []
    if not person_rows or not objects:
        return updated

    for tr, pbox, pconf in person_rows:
        pw, ph = float(pbox[2]), float(pbox[3])
        pdiag = max(math.hypot(pw, ph), 80.0)
        proximity_thresh = max(45.0, 0.25 * pdiag)

        for obj in objects:
            ocls = (obj.get("object_class") or "").lower().strip()
            obox = obj.get("bbox")
            oconf = float(obj.get("confidence") or 0.6)
            if not ocls or ocls == "person" or not obox or len(obox) < 4:
                continue

            iou = _bbox_iou(pbox, obox)
            edge_dist = _bbox_edge_distance(pbox, obox)
            if iou <= 0.01 and edge_dist > proximity_thresh:
                continue

            existing = db.execute(
                select(PersonObjectInteraction).where(
                    PersonObjectInteraction.person_uid == tr.person_uid,
                    PersonObjectInteraction.object_class == ocls,
                ).order_by(PersonObjectInteraction.last_ts.desc()).limit(1)
            ).scalars().first()

            # Separate interaction episodes if >15s elapsed since last co-location
            if existing is not None and (ts - existing.last_ts) <= 15.0:
                existing.last_ts = ts
                existing.duration_s = max(0.0, ts - existing.first_ts)
                existing.frame_count += 1
                existing.min_distance_px = min(existing.min_distance_px, edge_dist)
                existing.max_iou = max(existing.max_iou, iou)
                existing.confidence = round(min(pconf, oconf), 4)
                if recording_id and not existing.recording_id:
                    existing.recording_id = recording_id
                    existing.video_offset_s = video_offset_s

                if existing.frame_count >= 3 and existing.duration_s >= 1.0 and existing.max_iou >= 0.08:
                    existing.relation_label = "POSSIBLE_CONTACT"
                    existing.evidence_note = (
                        f"Sustained bbox overlap ({existing.frame_count} frames, "
                        f"{existing.duration_s:.1f}s, max IoU {existing.max_iou:.2f}, "
                        f"min gap {existing.min_distance_px:.0f}px). Marked UNVERIFIED: "
                        f"visual overlap alone does not prove pickup, carry, or placement."
                    )
                else:
                    existing.relation_label = "NEAR_PERSON"
                    existing.evidence_note = (
                        f"Co-located near {tr.person_label} across {existing.frame_count} frame(s) "
                        f"({existing.duration_s:.1f}s, min gap {existing.min_distance_px:.0f}px). "
                        f"Marked UNVERIFIED — proximity alone is insufficient to infer action."
                    )
                existing.verification_status = "UNVERIFIED"
                existing.verified = False
                updated.append(interaction_dict(existing))
            else:
                inter = PersonObjectInteraction(
                    interaction_id=f"INT_{uuid.uuid4().hex[:12].upper()}",
                    person_uid=tr.person_uid,
                    person_label=tr.person_label,
                    camera_id=camera_id,
                    recording_id=recording_id,
                    object_class=ocls,
                    object_id=obj.get("object_id"),
                    relation_label="NEAR_PERSON",
                    verification_status="UNVERIFIED",
                    verified=False,
                    evidence_note=(
                        f"Observed near {tr.person_label} (gap {edge_dist:.0f}px, IoU {iou:.2f}). "
                        f"Marked UNVERIFIED — single/brief proximity cannot confirm pickup or carrying."
                    ),
                    first_ts=ts,
                    last_ts=ts,
                    duration_s=0.0,
                    frame_count=1,
                    min_distance_px=edge_dist,
                    max_iou=iou,
                    confidence=round(min(pconf, oconf), 4),
                    video_offset_s=video_offset_s,
                )
                db.add(inter)
                db.flush()
                updated.append(interaction_dict(inter))
    return updated


def _nearest_activity_evidence(
    db: Session,
    recording_id: str | None,
    session_id: str,
    ts: float,
    video_offset_s: float | None,
) -> tuple[str | None, str | None]:
    evidence_url = None
    evidence_path = None
    if recording_id and video_offset_s is not None:
        evidence_url = f"/api/recordings/{recording_id}/frame?t={video_offset_s:.3f}"

    if recording_id:
        rows = list(db.execute(
            select(Observation)
            .where(
                Observation.recording_id == recording_id,
                Observation.session_id == session_id,
            )
            .order_by(Observation.ts.asc())
        ).scalars())
        if rows:
            nearest = min(rows, key=lambda row: abs(float(row.ts) - ts))
            if nearest.snapshot_path:
                evidence_path = nearest.snapshot_path
    return evidence_url, evidence_path


def _update_activity_events(
    db: Session,
    tr: PersonSessionTrack,
    item: dict,
    ts: float,
    video_offset_s: float | None,
    bbox: list[float],
) -> None:
    activity = str(item.get("activity") or "unknown").strip().lower()
    if activity not in ("standing", "walking", "running", "sitting", "bending", "unknown"):
        activity = "unknown"
    confidence = max(0.0, min(1.0, float(item.get("activity_confidence") or 0.0)))
    model_version = str(item.get("activity_model_version") or "echo-temporal-box-v1")

    active = db.execute(
        select(ActivityEvent)
        .where(
            ActivityEvent.person_uid == tr.person_uid,
            ActivityEvent.status == "ACTIVE",
        )
        .order_by(ActivityEvent.ts_start.desc())
        .limit(1)
    ).scalars().first()

    evidence_url, evidence_path = _nearest_activity_evidence(
        db, tr.recording_id, tr.session_id, ts, video_offset_s,
    )

    if active is not None and active.activity == activity:
        active.ts_end = ts
        active.confidence = max(float(active.confidence or 0.0), confidence)
        active.bbox = bbox
        active.video_offset_s = video_offset_s
        active.evidence_frame_url = evidence_url or active.evidence_frame_url
        active.evidence_frame_path = evidence_path or active.evidence_frame_path
        return

    if active is not None:
        active.status = "ENDED"
        active.ts_end = ts

    db.add(ActivityEvent(
        activity_event_id=f"ACT_{uuid.uuid4().hex[:12].upper()}",
        person_uid=tr.person_uid,
        person_label=tr.person_label,
        camera_id=tr.camera_id,
        session_id=tr.session_id,
        recording_id=tr.recording_id,
        activity=activity,
        status="ACTIVE",
        ts_start=ts,
        ts_end=ts,
        confidence=confidence,
        model_version=model_version,
        bbox=bbox,
        video_offset_s=video_offset_s,
        evidence_frame_url=evidence_url,
        evidence_frame_path=evidence_path,
    ))


def ingest_person_frame(db: Session, payload: dict) -> dict:
    """Persist person detections, trajectories, lifecycle events, and
    conservative person-object associations for one camera frame."""
    camera_id = payload["camera_id"]
    ts = float(payload.get("ts") or time.time())

    if db.get(Camera, camera_id) is None:
        db.add(Camera(camera_id=camera_id, name=camera_id, mode="model"))
        db.flush()

    active_rec = None
    if payload.get("recording_id"):
        active_rec = db.get(VideoRecording, payload["recording_id"])
    if active_rec is None:
        active_rec = get_active_recording(db, camera_id)

    rec_id = active_rec.recording_id if active_rec else None
    video_offset_s = (
        round(max(0.0, ts - float(active_rec.start_ts)), 3)
        if active_rec is not None else None
    )
    if active_rec is not None and active_rec.source_type == "imported":
        timeline_lo = float(active_rec.start_ts or 0.0)
        timeline_hi = float(active_rec.end_ts or (timeline_lo + float(active_rec.duration_s or 0.0)))
        if ts < timeline_lo - 0.001 or ts > timeline_hi + 0.001:
            payload = {**payload, "people": [], "objects": [], "events": []}
            ts = timeline_lo
            video_offset_s = 0.0
    session_id = _resolve_session_id(db, camera_id, active_rec, payload.get("session_id"))

    active_people_rows: list[tuple[PersonSessionTrack, list[float], float]] = []

    for item in (payload.get("people") or []):
        pnum = int(item["person_num"])
        label = item.get("person_label") or f"Person #{pnum}"
        puid = f"{camera_id}:{session_id}:P{pnum}"
        bbox = [float(v) for v in (item.get("bbox") or [0, 0, 0, 0])[:4]]
        centroid = item.get("centroid") or [
            round(bbox[0] + bbox[2] / 2.0, 1),
            round(bbox[1] + bbox[3] / 2.0, 1),
        ]
        conf = float(item.get("confidence") or 0.8)
        zone = resolve_zone(db, camera_id, bbox, item.get("zone"))
        reassoc = bool(item.get("reassociated", False))

        tr = db.get(PersonSessionTrack, puid)
        if tr is None:
            tr = PersonSessionTrack(
                person_uid=puid,
                camera_id=camera_id,
                session_id=session_id,
                recording_id=rec_id,
                person_label=label,
                person_num=pnum,
                raw_track_id=item.get("raw_track_id"),
                status="ACTIVE",
                first_seen_ts=ts,
                last_seen_ts=ts,
                visible_duration_s=0.0,
                entry_ts=ts,
                exit_ts=None,
                avg_confidence=conf,
                best_confidence=conf,
                point_count=0,
                distance_px=0.0,
                trajectory_summary_json=[],
                zones_visited_json=[],
                reassociation_count=0,
            )
            db.add(tr)
            db.flush()

        prev_traj = list(tr.trajectory_summary_json or [])
        if prev_traj:
            last_pt = prev_traj[-1]
            step_dist = math.hypot(centroid[0] - last_pt["cx"], centroid[1] - last_pt["cy"])
            tr.distance_px = float(tr.distance_px or 0.0) + step_dist

        n_prev = int(tr.point_count or 0)
        tr.avg_confidence = ((tr.avg_confidence * n_prev) + conf) / (n_prev + 1)
        tr.best_confidence = max(float(tr.best_confidence or 0.0), conf)
        tr.point_count = n_prev + 1
        tr.raw_track_id = item.get("raw_track_id", tr.raw_track_id)
        tr.status = "ACTIVE"
        tr.exit_ts = None
        if rec_id and not tr.recording_id:
            tr.recording_id = rec_id
        tr.last_seen_ts = max(float(tr.last_seen_ts), ts)
        tr.first_seen_ts = min(float(tr.first_seen_ts), ts)
        tr.visible_duration_s = max(0.0, float(tr.last_seen_ts) - float(tr.first_seen_ts))
        if reassoc:
            tr.reassociation_count = int(tr.reassociation_count or 0) + 1

        if zone:
            zones = list(tr.zones_visited_json or [])
            if not zones or zones[-1] != zone:
                zones.append(zone)
                tr.zones_visited_json = zones

        wp = {
            "ts": round(ts, 4),
            "cx": round(float(centroid[0]), 1),
            "cy": round(float(centroid[1]), 1),
            "bbox": [round(float(v), 1) for v in bbox],
            "conf": round(conf, 3),
            "zone": zone,
            "video_offset_s": video_offset_s,
            "reassociated": reassoc,
        }
        prev_traj.append(wp)
        tr.trajectory_summary_json = _downsample_waypoints(prev_traj, max_points=150)

        db.add(PersonTrackPoint(
            person_uid=puid,
            camera_id=camera_id,
            recording_id=rec_id,
            ts=ts,
            video_offset_s=video_offset_s,
            bbox=bbox,
            centroid=centroid,
            confidence=conf,
            zone=zone,
            reassociated=reassoc,
        ))
        _update_activity_events(db, tr, item, ts, video_offset_s, bbox)
        active_people_rows.append((tr, bbox, conf))

    # Apply explicit lifecycle events (entry/exit)
    for ev in (payload.get("events") or []):
        etype = ev.get("event_type")
        pnum = int(ev.get("person_num", 0))
        if pnum <= 0:
            continue
        puid = f"{camera_id}:{session_id}:P{pnum}"
        tr = db.get(PersonSessionTrack, puid)
        if tr is None:
            continue
        if etype == "person_entered":
            ev_ts = float(ev.get("first_seen_ts") or ev.get("ts") or ts)
            tr.entry_ts = ev_ts if tr.entry_ts is None else min(tr.entry_ts, ev_ts)
        elif etype == "person_left":
            ev_ts = float(ev.get("last_seen_ts") or ev.get("ts") or ts)
            tr.status = "LEFT"
            tr.exit_ts = ev_ts
            tr.last_seen_ts = max(float(tr.last_seen_ts), ev_ts)
            tr.visible_duration_s = max(0.0, float(tr.last_seen_ts) - float(tr.first_seen_ts))
            active_events = list(db.execute(
                select(ActivityEvent).where(
                    ActivityEvent.person_uid == tr.person_uid,
                    ActivityEvent.status == "ACTIVE",
                )
            ).scalars())
            for activity_event in active_events:
                activity_event.status = "ENDED"
                activity_event.ts_end = ev_ts

    interactions = _update_interactions(
        db, camera_id, ts, video_offset_s, rec_id,
        active_people_rows, payload.get("objects") or [],
    )
    db.commit()

    return {
        "status": "ok",
        "camera_id": camera_id,
        "session_id": session_id,
        "recording_id": rec_id,
        "video_offset_s": video_offset_s,
        "people_updated": len(active_people_rows),
        "interactions": interactions,
    }


def list_people(
    db: Session,
    camera_id: str | None = None,
    recording_id: str | None = None,
    session_id: str | None = None,
    limit: int = 100,
) -> list[dict]:
    q = select(PersonSessionTrack)
    if camera_id:
        q = q.where(PersonSessionTrack.camera_id == camera_id)
    if recording_id:
        q = q.where(PersonSessionTrack.recording_id == recording_id)
    if session_id:
        q = q.where(PersonSessionTrack.session_id == session_id)
    rows = db.execute(q.order_by(PersonSessionTrack.first_seen_ts.desc()).limit(limit)).scalars()
    return [person_track_dict(r) for r in rows]


def get_person_timeline(db: Session, person_uid: str) -> dict | None:
    tr = db.get(PersonSessionTrack, person_uid)
    if tr is None:
        return None
    pts = list(db.execute(
        select(PersonTrackPoint)
        .where(PersonTrackPoint.person_uid == person_uid)
        .order_by(PersonTrackPoint.ts.asc())
    ).scalars())
    inters = list(db.execute(
        select(PersonObjectInteraction)
        .where(PersonObjectInteraction.person_uid == person_uid)
        .order_by(PersonObjectInteraction.first_ts.asc())
    ).scalars())
    activities = list(db.execute(
        select(ActivityEvent)
        .where(ActivityEvent.person_uid == person_uid)
        .order_by(ActivityEvent.ts_start.asc())
    ).scalars())

    rec = db.get(VideoRecording, tr.recording_id) if tr.recording_id else None
    timeline_events: list[dict] = []
    entry_t = tr.entry_ts or tr.first_seen_ts
    timeline_events.append({
        "kind": "person_entered",
        "ts": entry_t,
        "video_offset_s": round(max(0.0, entry_t - rec.start_ts), 3) if rec else None,
        "summary": f"{tr.person_label} entered view on {tr.camera_id} at {_fmt_ts(entry_t)}.",
    })
    prev_zone = None
    for pt in pts:
        if pt.reassociated:
            timeline_events.append({
                "kind": "occlusion_reassociated",
                "ts": pt.ts,
                "video_offset_s": pt.video_offset_s,
                "summary": f"{tr.person_label} re-acquired after temporary occlusion at {_fmt_ts(pt.ts)}.",
            })
        if pt.zone and pt.zone != prev_zone:
            timeline_events.append({
                "kind": "zone_visited",
                "ts": pt.ts,
                "zone": pt.zone,
                "video_offset_s": pt.video_offset_s,
                "summary": f"{tr.person_label} moved into zone '{pt.zone}' at {_fmt_ts(pt.ts)}.",
            })
            prev_zone = pt.zone
    for activity in activities:
        timeline_events.append({
            "kind": "activity",
            "activity": activity.activity,
            "ts": activity.ts_start,
            "ts_end": activity.ts_end,
            "video_offset_s": activity.video_offset_s,
            "confidence": round(float(activity.confidence or 0.0), 3),
            "model_version": activity.model_version,
            "evidence_frame_url": activity.evidence_frame_url,
            "summary": (
                f"{tr.person_label} activity inferred as {activity.activity.upper()} "
                f"from {_fmt_ts(activity.ts_start)} to {_fmt_ts(activity.ts_end)} "
                f"(confidence {float(activity.confidence or 0.0):.2f})."
            ),
        })
    if tr.exit_ts is not None:
        timeline_events.append({
            "kind": "person_left",
            "ts": tr.exit_ts,
            "video_offset_s": round(max(0.0, tr.exit_ts - rec.start_ts), 3) if rec else None,
            "summary": f"{tr.person_label} left view on {tr.camera_id} at {_fmt_ts(tr.exit_ts)}.",
        })

    timeline_events.sort(key=lambda event: float(event.get("ts") or 0.0))

    return {
        "person": person_track_dict(tr),
        "recording": {
            "recording_id": rec.recording_id,
            "start_ts": rec.start_ts,
            "duration_s": rec.duration_s,
            "video_url": f"/api/recordings/{rec.recording_id}/video" if rec.file_path else None,
        } if rec else None,
        "timeline_events": timeline_events,
        "points": [
            {
                "ts": p.ts,
                "video_offset_s": p.video_offset_s,
                "bbox": p.bbox,
                "centroid": p.centroid,
                "confidence": round(p.confidence, 3),
                "zone": p.zone,
                "reassociated": p.reassociated,
            }
            for p in pts
        ],
        "interactions": [interaction_dict(i) for i in inters],
        "privacy_note": PRIVACY_NOTICE,
    }


def _find_person_tracks(
    db: Session,
    person_num: int | None = None,
    camera_id: str | None = None,
    recording_id: str | None = None,
) -> list[PersonSessionTrack]:
    q = select(PersonSessionTrack)
    if person_num is not None:
        q = q.where(PersonSessionTrack.person_num == person_num)
    if camera_id:
        q = q.where(PersonSessionTrack.camera_id == camera_id)
    if recording_id:
        q = q.where(PersonSessionTrack.recording_id == recording_id)
    return list(db.execute(q.order_by(PersonSessionTrack.last_seen_ts.desc())).scalars())


def answer_person_query(
    db: Session,
    query: str,
    camera_ids: list[str] | None = None,
    recording_id: str | None = None,
) -> dict | None:
    """Answer person-tracking NL queries strictly from stored PersonSessionTrack DB records."""
    ql = query.lower().strip()
    m_person = re.search(r"\bperson\s*#?(\d+)\b", ql)
    p_num = int(m_person.group(1)) if m_person else None

    asks_count = bool(re.search(r"\bhow many (?:people|persons)\b", ql))
    asks_enter = bool(re.search(r"\b(enter|entered|arrive|arrived|first seen)\b", ql))
    asks_leave = bool(re.search(r"\b(leave|left|exit|exited|depart|departed)\b", ql))
    asks_duration = bool(re.search(r"\bhow long\b|\bvisible\b|\bduration\b", ql))
    asks_move = bool(re.search(r"\b(move|moved|movement|path|trajectory|timeline|where did)\b", ql))

    if p_num is None and not asks_count and not asks_move:
        return None

    cam_filter = camera_ids[0] if camera_ids else None
    cams = {c.camera_id: c.name for c in db.execute(select(Camera)).scalars()}

    if asks_count and p_num is None:
        tracks = _find_person_tracks(db, person_num=None, camera_id=cam_filter, recording_id=recording_id)
        if not tracks:
            return {
                "answer": "No tracked people were found in ECHO's stored camera sessions.",
                "provenance": None,
                "confidence": None,
                "grounded_on": [],
                "results": [],
                "person_results": [],
            }
        labels = sorted({(t.camera_id, t.session_id, t.person_num, t.person_label) for t in tracks},
                        key=lambda x: (x[0], x[1], x[2]))
        summary_parts = [f"{lbl} ({cams.get(cid, cid)})" for cid, _, _, lbl in labels]
        return {
            "answer": (
                f"{len(tracks)} tracked person session(s) appeared in stored observations: "
                + ", ".join(summary_parts[:8])
                + f". Note: {PRIVACY_NOTICE}"
            ),
            "provenance": "OBSERVED",
            "confidence": round(max(t.best_confidence for t in tracks), 3),
            "grounded_on": [t.person_uid for t in tracks],
            "results": [_person_search_card(db, t, cams) for t in tracks],
            "person_results": [person_track_dict(t) for t in tracks],
        }

    # Handle generic "Show the movement timeline." scoped to a recording without Person #N
    if p_num is None and asks_move:
        tracks = _find_person_tracks(db, person_num=None, camera_id=cam_filter, recording_id=recording_id)
        if not tracks:
            return {
                "answer": "No tracked person movement timeline was found for this selection.",
                "provenance": None,
                "confidence": None,
                "grounded_on": [],
                "results": [],
                "person_results": [],
            }
        tracks.sort(key=lambda t: t.person_num)
        parts = [
            f"{t.person_label}: {_fmt_ts(t.first_seen_ts)} -> {_fmt_ts(t.last_seen_ts)} "
            f"({t.visible_duration_s:.1f}s, ~{t.distance_px:.0f}px)"
            for t in tracks[:5]
        ]
        tl = get_person_timeline(db, tracks[0].person_uid)
        return {
            "answer": "Movement timeline from stored tracking observations: " + "; ".join(parts) + ".",
            "provenance": "OBSERVED",
            "confidence": round(max(t.best_confidence for t in tracks), 3),
            "grounded_on": [t.person_uid for t in tracks],
            "results": [_person_search_card(db, t, cams) for t in tracks],
            "person_results": [person_track_dict(t) for t in tracks],
            "person_timeline": tl,
        }

    matches = _find_person_tracks(db, person_num=p_num, camera_id=cam_filter, recording_id=recording_id)
    if not matches:
        return {
            "answer": (
                f"No stored tracking record for Person #{p_num} was found. "
                f"ECHO only reports what its cameras actually observed."
            ),
            "provenance": None,
            "confidence": None,
            "grounded_on": [],
            "results": [],
            "person_results": [],
        }

    tr = matches[0]
    cam_name = cams.get(tr.camera_id, tr.camera_id)
    timeline = get_person_timeline(db, tr.person_uid)
    rec = timeline["recording"] if timeline else None
    entry_t = tr.entry_ts or tr.first_seen_ts
    exit_t = tr.exit_ts
    zones = tr.zones_visited_json or []
    traj = tr.trajectory_summary_json or []

    if asks_enter:
        offset_s = round(max(0.0, entry_t - rec["start_ts"]), 1) if rec else None
        rec_note = f" (recording {rec['recording_id']} @ {offset_s:.1f}s)" if rec and offset_s is not None else ""
        answer = (
            f"{tr.person_label} entered view on {cam_name} (camera {tr.camera_id}) "
            f"at {_fmt_ts(entry_t)}{rec_note} (confidence {tr.best_confidence:.2f})."
        )
    elif asks_leave:
        if exit_t is None:
            answer = (
                f"{tr.person_label} on {cam_name} (camera {tr.camera_id}) has not yet recorded an exit "
                f"(status: {tr.status}, last seen at {_fmt_ts(tr.last_seen_ts)})."
            )
        else:
            offset_s = round(max(0.0, exit_t - rec["start_ts"]), 1) if rec else None
            rec_note = f" (recording {rec['recording_id']} @ {offset_s:.1f}s)" if rec and offset_s is not None else ""
            answer = (
                f"{tr.person_label} left view on {cam_name} (camera {tr.camera_id}) "
                f"at {_fmt_ts(exit_t)}{rec_note}."
            )
    elif asks_duration:
        answer = (
            f"{tr.person_label} was visible on {cam_name} (camera {tr.camera_id}) for "
            f"{tr.visible_duration_s:.1f}s (from {_fmt_ts(tr.first_seen_ts)} to {_fmt_ts(tr.last_seen_ts)}, "
            f"{tr.point_count} tracked frames)."
        )
    elif asks_move:
        zone_str = " -> ".join(zones) if zones else "no named zones configured"
        start_pt = f"({traj[0]['cx']}, {traj[0]['cy']})" if traj else "unknown"
        end_pt = f"({traj[-1]['cx']}, {traj[-1]['cy']})" if traj else "unknown"
        answer = (
            f"{tr.person_label} movement timeline on {cam_name} ({_fmt_ts(tr.first_seen_ts)} -> {_fmt_ts(tr.last_seen_ts)}): "
            f"moved ~{tr.distance_px:.0f}px from {start_pt} to {end_pt} across {tr.point_count} frames "
            f"(zones: {zone_str})."
        )
    else:
        answer = (
            f"{tr.person_label} on {cam_name} was observed from {_fmt_ts(tr.first_seen_ts)} to "
            f"{_fmt_ts(tr.last_seen_ts)} ({tr.visible_duration_s:.1f}s, {tr.point_count} frames)."
        )

    if len(matches) > 1:
        answer += f" Note: {len(matches)} separate camera-session tracks used label {tr.person_label}; tracking IDs are session-local only."

    card = _person_search_card(db, tr, cams)
    return {
        "answer": answer,
        "provenance": "OBSERVED",
        "confidence": round(tr.best_confidence, 3),
        "grounded_on": [tr.person_uid],
        "results": [card],
        "person_results": [person_track_dict(t) for t in matches],
        "person_timeline": timeline,
    }


def _person_search_card(db: Session, tr: PersonSessionTrack, cams: dict[str, str]) -> dict:
    rec = db.get(VideoRecording, tr.recording_id) if tr.recording_id else None
    entry_t = tr.entry_ts or tr.first_seen_ts
    offset_s = round(max(0.0, entry_t - rec.start_ts), 3) if rec else None
    ev = []
    if rec is not None and offset_s is not None:
        ev.append({
            "kind": "frame",
            "mime": "image/jpeg",
            "url": f"/api/recordings/{rec.recording_id}/frame?t={offset_s}",
        })
        if rec.file_path:
            ev.append({
                "kind": "clip",
                "mime": rec.mime_type or "video/mp4",
                "url": f"/api/recordings/{rec.recording_id}/video",
            })
    cam_name = cams.get(tr.camera_id, tr.camera_id)
    zones = tr.zones_visited_json or []
    return {
        "provenance": "OBSERVED",
        "match_confidence": round(tr.best_confidence, 3),
        "attribute_note": PRIVACY_NOTICE,
        "event_id": tr.person_uid,
        "person_uid": tr.person_uid,
        "recording_id": tr.recording_id,
        "video_offset_s": offset_s,
        "event_type": "person_session_track",
        "object_class": "person",
        "person_label": tr.person_label,
        "description": (
            f"{tr.person_label} on {cam_name}: visible {tr.visible_duration_s:.1f}s "
            f"({_fmt_ts(tr.first_seen_ts)} -> {_fmt_ts(tr.last_seen_ts)}), "
            f"moved ~{tr.distance_px:.0f}px"
            + (f", zones: {', '.join(zones)}" if zones else "")
        ),
        "ts": tr.last_seen_ts,
        "camera": {"id": tr.camera_id, "name": cam_name},
        "zone": zones[-1] if zones else None,
        "position_hint": f"distance {tr.distance_px:.0f}px",
        "confidence": round(tr.best_confidence, 3),
        "score": round(tr.best_confidence, 3),
        "match_debug": {"person_num": tr.person_num, "session_id": tr.session_id},
        "evidence": ev,
    }
