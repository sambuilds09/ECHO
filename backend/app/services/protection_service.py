"""Intelligent Object Protection service.

Implements:
- Monitoring modes: PROTECTED, TRACK_ONLY, IGNORE
- Expected zones and missing-object confirmation periods
- Multi-frame confirmation, confidence thresholds, visibility checks, cooldowns
- Neutral zone-exit and missing-object event/alert recording (never labels
  disappearance as theft)
"""
from __future__ import annotations

import time
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import (
    Camera, Event, Evidence, Observation, PhysicalObject, ProtectionAlert, Zone,
)
from .describer import describe
from .embedder import get_embedder
from .graph_service import record_event_in_graph
from .object_identity import make_canonical_name, resolve_zone
from .vector_store import get_vector_store

MONITORING_MODES = ("PROTECTED", "TRACK_ONLY", "IGNORE")
UNAVAILABLE_CAM_STATUSES = {"disconnected", "reconnecting", "no_signal"}


# ---------------------------------------------------------------------------
# Zones
# ---------------------------------------------------------------------------
def upsert_zone(db: Session, camera_id: str, name: str,
                bbox: list[float] | None = None,
                description: str | None = None,
                zone_id: str | None = None) -> dict:
    if db.get(Camera, camera_id) is None:
        db.add(Camera(camera_id=camera_id, name=camera_id))
        db.flush()
    slug = "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")
    zid = zone_id or f"{camera_id}:{slug}"
    z = db.get(Zone, zid)
    if z is None:
        z = Zone(zone_id=zid, camera_id=camera_id, name=name, bbox=bbox,
                 description=description)
        db.add(z)
    else:
        z.name = name
        if bbox is not None:
            z.bbox = bbox
        if description is not None:
            z.description = description
    db.commit()
    return zone_dict(z)


def list_zones(db: Session, camera_id: str | None = None) -> list[dict]:
    q = select(Zone)
    if camera_id:
        q = q.where(Zone.camera_id == camera_id)
    return [zone_dict(z) for z in db.execute(q.order_by(Zone.name)).scalars()]


def zone_dict(z: Zone) -> dict:
    return {
        "zone_id": z.zone_id,
        "camera_id": z.camera_id,
        "name": z.name,
        "bbox": z.bbox,
        "description": z.description,
    }


# ---------------------------------------------------------------------------
# Persistent Physical Objects & Protection Settings
# ---------------------------------------------------------------------------
def object_dict(o: PhysicalObject) -> dict:
    return {
        "object_id": o.object_id,
        "canonical_name": o.canonical_name,
        "object_class": o.object_class,
        "color": o.color,
        "camera_id": o.camera_id,
        "expected_zone": o.expected_zone,
        "monitoring_mode": o.monitoring_mode,
        "missing_confirm_s": o.missing_confirm_s,
        "min_frames_confirm": o.min_frames_confirm,
        "conf_threshold": o.conf_threshold,
        "cooldown_s": o.cooldown_s,
        "last_seen_ts": o.last_seen_ts,
        "last_camera_id": o.last_camera_id,
        "last_zone": o.last_zone,
        "last_bbox": o.last_bbox,
        "last_centroid": o.last_centroid,
        "last_confidence": o.last_confidence,
        "last_snapshot_url": f"/snapshots/{o.last_snapshot_path}" if o.last_snapshot_path else None,
        "status": o.status,
        "missing_since_ts": o.missing_since_ts,
        "missing_frames": o.missing_frames,
        "zone_exit_frames": o.zone_exit_frames,
        "last_alert_ts": o.last_alert_ts,
        "attributes": o.attributes or {},
    }


def list_physical_objects(db: Session, camera_id: str | None = None,
                          mode: str | None = None) -> list[dict]:
    q = select(PhysicalObject)
    if camera_id:
        q = q.where((PhysicalObject.camera_id == camera_id) | (PhysicalObject.last_camera_id == camera_id))
    if mode:
        q = q.where(PhysicalObject.monitoring_mode == mode)
    rows = db.execute(q.order_by(PhysicalObject.updated_at_ts.desc())).scalars()
    return [object_dict(o) for o in rows]


def upsert_physical_object(db: Session, payload: dict) -> dict:
    now = time.time()
    oid = payload.get("object_id")
    obj = db.get(PhysicalObject, oid) if oid else None
    mode = payload.get("monitoring_mode", "TRACK_ONLY")
    if mode not in MONITORING_MODES:
        raise ValueError(f"monitoring_mode must be one of {MONITORING_MODES}")

    cls = (payload.get("object_class") or (obj.object_class if obj else "object")).lower().strip()
    color = payload.get("color", obj.color if obj else None)
    color = color.lower().strip() if isinstance(color, str) and color.strip() else None
    name = payload.get("canonical_name") or (obj.canonical_name if obj else make_canonical_name(cls, color))

    if obj is None:
        slug = f"{color}_{cls}" if color else cls
        slug = "".join(ch if ch.isalnum() else "_" for ch in slug).strip("_")
        oid = oid or f"obj_{slug}_{uuid.uuid4().hex[:6]}"
        obj = PhysicalObject(
            object_id=oid,
            canonical_name=name,
            object_class=cls,
            color=color,
            camera_id=payload.get("camera_id"),
            expected_zone=payload.get("expected_zone"),
            monitoring_mode=mode,
            missing_confirm_s=float(payload.get("missing_confirm_s", 15.0)),
            min_frames_confirm=int(payload.get("min_frames_confirm", 3)),
            conf_threshold=float(payload.get("conf_threshold", 0.50)),
            cooldown_s=float(payload.get("cooldown_s", 60.0)),
            status="PRESENT",
            created_at_ts=now,
            updated_at_ts=now,
        )
        db.add(obj)
    else:
        for field in ("canonical_name", "object_class", "color", "camera_id",
                      "expected_zone", "monitoring_mode"):
            if field in payload and payload[field] is not None:
                setattr(obj, field, payload[field])
        for num_f, cast in (("missing_confirm_s", float), ("min_frames_confirm", int),
                            ("conf_threshold", float), ("cooldown_s", float)):
            if num_f in payload and payload[num_f] is not None:
                setattr(obj, num_f, cast(payload[num_f]))
        obj.updated_at_ts = now
    db.commit()
    return object_dict(obj)


def update_object_protection(db: Session, object_id: str, updates: dict) -> dict | None:
    obj = db.get(PhysicalObject, object_id)
    if obj is None:
        return None
    if "monitoring_mode" in updates and updates["monitoring_mode"] is not None:
        if updates["monitoring_mode"] not in MONITORING_MODES:
            raise ValueError(f"monitoring_mode must be one of {MONITORING_MODES}")
        obj.monitoring_mode = updates["monitoring_mode"]
        if obj.monitoring_mode == "IGNORE":
            obj.missing_frames = 0
            obj.missing_since_ts = None
            obj.zone_exit_frames = 0
    for field in ("canonical_name", "expected_zone", "camera_id"):
        if field in updates:
            setattr(obj, field, updates[field])
    for num_f, cast in (("missing_confirm_s", float), ("min_frames_confirm", int),
                        ("conf_threshold", float), ("cooldown_s", float)):
        if num_f in updates and updates[num_f] is not None:
            setattr(obj, num_f, cast(updates[num_f]))
    obj.updated_at_ts = time.time()
    db.commit()
    return object_dict(obj)


# ---------------------------------------------------------------------------
# Alerts & Rule Evaluation
# ---------------------------------------------------------------------------
def alert_dict(a: ProtectionAlert) -> dict:
    return {
        "alert_id": a.alert_id,
        "object_id": a.object_id,
        "camera_id": a.camera_id,
        "zone": a.zone,
        "alert_type": a.alert_type,
        "status": a.status,
        "severity": a.severity,
        "message": a.message,
        "evidence_snapshot_url": f"/snapshots/{a.evidence_snapshot}" if a.evidence_snapshot else None,
        "confidence": a.confidence,
        "frames_confirmed": a.frames_confirmed,
        "ts": a.ts,
        "meta": a.meta or {},
    }


def list_alerts(db: Session, status: str | None = None,
                camera_id: str | None = None,
                object_id: str | None = None, limit: int = 50) -> list[dict]:
    q = select(ProtectionAlert)
    if status:
        q = q.where(ProtectionAlert.status == status)
    if camera_id:
        q = q.where(ProtectionAlert.camera_id == camera_id)
    if object_id:
        q = q.where(ProtectionAlert.object_id == object_id)
    rows = db.execute(q.order_by(ProtectionAlert.ts.desc()).limit(limit)).scalars()
    return [alert_dict(a) for a in rows]


def acknowledge_alert(db: Session, alert_id: str, new_status: str = "ACKNOWLEDGED") -> dict | None:
    if new_status not in ("CONFIRMED", "ACKNOWLEDGED", "RESOLVED"):
        raise ValueError("status must be CONFIRMED, ACKNOWLEDGED, or RESOLVED")
    a = db.get(ProtectionAlert, alert_id)
    if a is None:
        return None
    a.status = new_status
    db.commit()
    return alert_dict(a)


def _emit_protection_event(
    db: Session,
    obj: PhysicalObject,
    alert: ProtectionAlert,
    event_type: str,
    zone: str | None,
    confidence: float | None,
) -> None:
    """Persist a corresponding timeline/search Event for a confirmed protection alert."""
    cam = db.get(Camera, alert.camera_id)
    cam_name = cam.name if cam else alert.camera_id
    eid = f"EVT_{uuid.uuid4().hex[:16].upper()}"
    ev = Event(
        event_id=eid,
        event_type=event_type,
        object_class=obj.object_class,
        attributes={"dominant_color": obj.color} if obj.color else {},
        track_uid=None,
        camera_id=alert.camera_id,
        zone=zone,
        ts=alert.ts,
        confidence=confidence,
        bbox=obj.last_bbox,
        position_hint=f"zone '{zone}'" if zone else None,
        description=alert.message,
        meta={
            "source": "object_protection",
            "alert_id": alert.alert_id,
            "object_id": obj.object_id,
            "monitoring_mode": obj.monitoring_mode,
            "frames_confirmed": alert.frames_confirmed,
            "snapshot_url": f"/snapshots/{alert.evidence_snapshot}" if alert.evidence_snapshot else None,
        },
    )
    if not ev.description:
        ev.description = describe({
            "event_type": event_type, "object_class": obj.object_class,
            "attributes": ev.attributes, "camera_id": alert.camera_id,
            "zone": zone, "ts": alert.ts, "meta": ev.meta,
        }, cam_name)
    db.add(ev)
    db.flush()
    record_event_in_graph(db, ev, obj)
    try:
        vec = get_embedder().encode(ev.description)
        get_vector_store().upsert(ev.event_id, vec, {
            "event_id": ev.event_id, "event_type": ev.event_type,
            "object_class": ev.object_class, "camera_id": ev.camera_id,
            "zone": ev.zone, "ts": ev.ts, "description": ev.description,
        })
    except Exception:
        pass


def evaluate_observation(
    db: Session,
    obs: Observation,
    resolved_pairs: list[tuple[dict, PhysicalObject]],
    camera_live_status: str | None = None,
) -> dict:
    """Evaluate all monitored objects for obs.camera_id against this observation.

    Applies:
    1. Visibility check (skip missing escalation if camera signal unavailable).
    2. Confidence threshold gate (`obj.conf_threshold`).
    3. Multi-frame confirmation (`obj.min_frames_confirm`).
    4. Confirmation window (`obj.missing_confirm_s`).
    5. Alert cooldown (`obj.cooldown_s`).
    """
    if camera_live_status in UNAVAILABLE_CAM_STATUSES:
        return {"evaluated": 0, "alerts": [], "skipped_reason": f"camera_{camera_live_status}"}

    cam = db.get(Camera, obs.camera_id)
    cam_name = cam.name if cam else obs.camera_id

    # Map detected persistent objects that pass each object's confidence gate
    detected_by_id: dict[str, dict] = {}
    for det, phys in resolved_pairs:
        detected_by_id[phys.object_id] = det

    monitored = list(db.execute(
        select(PhysicalObject).where(
            PhysicalObject.monitoring_mode != "IGNORE",
            (PhysicalObject.camera_id == obs.camera_id) | (PhysicalObject.last_camera_id == obs.camera_id),
        )
    ).scalars())

    generated_alerts: list[dict] = []
    for obj in monitored:
        det = detected_by_id.get(obj.object_id)
        det_conf = float(det.get("confidence", 0.0)) if det else 0.0
        is_visible_confidently = det is not None and det_conf >= obj.conf_threshold

        if obj.monitoring_mode == "TRACK_ONLY":
            if is_visible_confidently:
                det_zone = resolve_zone(db, obs.camera_id, det.get("bbox"),
                                        det.get("zone") or obs.zone_name)
                obj.missing_frames = 0
                obj.missing_since_ts = None
                obj.zone_exit_frames = 0
                if obj.expected_zone and det_zone and det_zone != obj.expected_zone:
                    obj.status = "ZONE_EXITED"
                else:
                    obj.status = "PRESENT"
            continue

        # mode == "PROTECTED"
        if is_visible_confidently:
            obj.missing_frames = 0
            obj.missing_since_ts = None
            det_zone = resolve_zone(db, obs.camera_id, det.get("bbox"),
                                    det.get("zone") or obs.zone_name)

            # Check expected zone exit
            if obj.expected_zone and det_zone != obj.expected_zone:
                obj.zone_exit_frames += 1
                if obj.zone_exit_frames >= obj.min_frames_confirm:
                    obj.status = "ZONE_EXITED"
                    in_cooldown = (obj.last_alert_ts is not None
                                   and (obs.ts - obj.last_alert_ts) < obj.cooldown_s)
                    if not in_cooldown:
                        aid = f"ALT_{uuid.uuid4().hex[:14].upper()}"
                        msg = (f"Protected object '{obj.canonical_name}' was observed outside "
                               f"expected zone '{obj.expected_zone}' "
                               f"(current zone: '{det_zone or 'outside'}') on {cam_name} "
                               f"for {obj.zone_exit_frames} consecutive checks "
                               f"(confidence {det_conf:.2f}).")
                        alert = ProtectionAlert(
                            alert_id=aid,
                            object_id=obj.object_id,
                            camera_id=obs.camera_id,
                            zone=det_zone,
                            alert_type="ZONE_EXIT",
                            status="CONFIRMED",
                            severity="ATTENTION",
                            message=msg,
                            evidence_snapshot=obs.snapshot_path,
                            confidence=det_conf,
                            frames_confirmed=obj.zone_exit_frames,
                            ts=obs.ts,
                            meta={"expected_zone": obj.expected_zone,
                                  "observed_zone": det_zone,
                                  "observation_id": obs.observation_id},
                        )
                        db.add(alert)
                        db.flush()
                        obj.last_alert_ts = obs.ts
                        _emit_protection_event(db, obj, alert, "zone_exit",
                                               det_zone, det_conf)
                        generated_alerts.append(alert_dict(alert))
                else:
                    obj.status = "ZONE_EXIT_PENDING"
            else:
                obj.zone_exit_frames = 0
                obj.status = "PRESENT"
        else:
            # Object is absent or below confidence threshold
            obj.missing_frames += 1
            if obj.missing_since_ts is None:
                obj.missing_since_ts = obs.ts
            elapsed_missing = max(0.0, obs.ts - obj.missing_since_ts)

            if (obj.missing_frames >= obj.min_frames_confirm
                    and elapsed_missing >= obj.missing_confirm_s):
                obj.status = "MISSING"
                in_cooldown = (obj.last_alert_ts is not None
                               and (obs.ts - obj.last_alert_ts) < obj.cooldown_s)
                if not in_cooldown:
                    aid = f"ALT_{uuid.uuid4().hex[:14].upper()}"
                    exp_s = f" from expected zone '{obj.expected_zone}'" if obj.expected_zone else ""
                    msg = (f"Protected object '{obj.canonical_name}' is no longer detected"
                           f"{exp_s} on {cam_name} after {obj.missing_frames} consecutive checks "
                           f"over {elapsed_missing:.1f}s (last observed confidence "
                           f"{obj.last_confidence if obj.last_confidence is not None else 'n/a'}).")
                    alert = ProtectionAlert(
                        alert_id=aid,
                        object_id=obj.object_id,
                        camera_id=obs.camera_id,
                        zone=obj.expected_zone or obj.last_zone,
                        alert_type="OBJECT_MISSING",
                        status="CONFIRMED",
                        severity="ATTENTION",
                        message=msg,
                        evidence_snapshot=obs.snapshot_path or obj.last_snapshot_path,
                        confidence=obj.last_confidence,
                        frames_confirmed=obj.missing_frames,
                        ts=obs.ts,
                        meta={"expected_zone": obj.expected_zone,
                              "last_seen_ts": obj.last_seen_ts,
                              "elapsed_missing_s": round(elapsed_missing, 1),
                              "observation_id": obs.observation_id,
                              "reason": "below_conf_threshold" if det is not None else "not_detected"},
                    )
                    db.add(alert)
                    db.flush()
                    obj.last_alert_ts = obs.ts
                    _emit_protection_event(db, obj, alert, "object_missing",
                                           obj.expected_zone or obj.last_zone,
                                           obj.last_confidence)
                    generated_alerts.append(alert_dict(alert))
            else:
                obj.status = "MISSING_PENDING"
        obj.updated_at_ts = obs.ts

    db.flush()
    return {"evaluated": len(monitored), "alerts": generated_alerts, "skipped_reason": None}
