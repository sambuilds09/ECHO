"""Persistent physical object identity resolution & spatial zone mapping.

Decouples temporary per-run ByteTrack IDs from persistent PhysicalObject
identities stored in SQLite/Postgres using class, color, camera, zone, and
spatial proximity matching.
"""
from __future__ import annotations

import math
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import PhysicalObject, Zone


def _bbox_centroid(bbox: list[float] | tuple | None) -> list[float] | None:
    if not bbox or len(bbox) < 4:
        return None
    x, y, w, h = [float(v) for v in bbox[:4]]
    return [round(x + w / 2.0, 1), round(y + h / 2.0, 1)]


def _point_in_bbox(cx: float, cy: float, bbox: list[float] | None) -> bool:
    if not bbox or len(bbox) < 4:
        return False
    x, y, w, h = [float(v) for v in bbox[:4]]
    return x <= cx <= x + w and y <= cy <= y + h


def resolve_zone(db: Session, camera_id: str, bbox: list[float] | None,
                 explicit_zone: str | None = None) -> str | None:
    """Determine zone name for a detection bbox using configured Zone boxes."""
    if explicit_zone:
        return explicit_zone
    c = _bbox_centroid(bbox)
    if c is None:
        return None
    zones = list(db.execute(select(Zone).where(Zone.camera_id == camera_id)).scalars())
    for z in zones:
        if z.bbox and _point_in_bbox(c[0], c[1], z.bbox):
            return z.name
    return None


def make_canonical_name(object_class: str, color: str | None = None,
                        label: str | None = None) -> str:
    if label and label.strip():
        return label.strip()
    return f"{color} {object_class}".strip() if color else object_class


def resolve_physical_object(
    db: Session,
    camera_id: str,
    det: dict,
    ts: float,
    snapshot_path: str | None = None,
    create_if_missing: bool = True,
    recording_id: str | None = None,
) -> PhysicalObject | None:
    """Match a detection dict to an existing persistent PhysicalObject, or create one.

    Matching rules:
    - If `object_id` is explicitly provided and exists, use it.
    - Match on `object_class` and compatible `color` (different non-empty colors
      never merge into the same identity).
    - Score candidates by color match, same camera, same zone, and centroid proximity.
    - Never relies on transient ByteTrack IDs as permanent identity.
    """
    explicit_id = det.get("object_id")
    if explicit_id:
        existing = db.get(PhysicalObject, explicit_id)
        if existing is not None:
            _update_seen(existing, camera_id, det, ts, snapshot_path)
            return existing

    cls = (det.get("object_class") or det.get("class") or "object").lower().strip()
    color = (det.get("color") or (det.get("attributes") or {}).get("dominant_color"))
    color = color.lower().strip() if isinstance(color, str) and color.strip() else None
    bbox = det.get("bbox")
    centroid = det.get("centroid") or _bbox_centroid(bbox)
    zone = resolve_zone(db, camera_id, bbox, det.get("zone"))
    label = make_canonical_name(cls, color, det.get("label"))
    conf = float(det.get("confidence", 0.8))

    q_cand = select(PhysicalObject).where(PhysicalObject.object_class == cls)
    if recording_id is not None:
        q_cand = q_cand.where(PhysicalObject.recording_id == recording_id)
    else:
        q_cand = q_cand.where(PhysicalObject.recording_id.is_(None))
    candidates = list(db.execute(q_cand).scalars())

    best_obj: PhysicalObject | None = None
    best_score = -1e9
    for cand in candidates:
        cand_color = cand.color.lower().strip() if cand.color else None
        # Conflicting colors (e.g. red backpack vs black backpack) never merge
        if color and cand_color and color != cand_color:
            continue
        score = 0.0
        if color and cand_color == color:
            score += 100.0
        elif not color and not cand_color:
            score += 40.0
        elif cand.canonical_name.lower() == label.lower():
            score += 60.0
        if cand.camera_id == camera_id or cand.last_camera_id == camera_id:
            score += 30.0
        if zone and (cand.expected_zone == zone or cand.last_zone == zone):
            score += 15.0
        if centroid and cand.last_centroid:
            dist = math.hypot(centroid[0] - cand.last_centroid[0],
                              centroid[1] - cand.last_centroid[1])
            score += max(0.0, 25.0 - dist / 20.0)
        if score > best_score:
            best_score = score
            best_obj = cand

    # Require minimum compatibility when multiple candidates or color mismatch exists
    if best_obj is not None and best_score >= 30.0:
        _update_seen(best_obj, camera_id, {**det, "zone": zone, "centroid": centroid},
                     ts, snapshot_path)
        return best_obj

    if not create_if_missing:
        return None

    slug = f"{color}_{cls}" if color else cls
    slug = "".join(ch if ch.isalnum() else "_" for ch in slug).strip("_")
    obj_id = explicit_id or f"obj_{slug}_{uuid.uuid4().hex[:6]}"
    obj = PhysicalObject(
        object_id=obj_id,
        canonical_name=label,
        object_class=cls,
        color=color,
        camera_id=camera_id,
        recording_id=recording_id,
        expected_zone=zone,
        monitoring_mode="TRACK_ONLY",
        last_seen_ts=ts,
        last_camera_id=camera_id,
        last_zone=zone,
        last_bbox=bbox,
        last_centroid=centroid,
        last_confidence=conf,
        last_snapshot_path=snapshot_path,
        status="PRESENT",
        attributes=det.get("attributes") or {},
        created_at_ts=ts,
        updated_at_ts=ts,
    )
    db.add(obj)
    db.flush()
    return obj


def _update_seen(obj: PhysicalObject, camera_id: str, det: dict, ts: float,
                 snapshot_path: str | None) -> None:
    bbox = det.get("bbox") or obj.last_bbox
    centroid = det.get("centroid") or _bbox_centroid(bbox) or obj.last_centroid
    zone = det.get("zone") if det.get("zone") is not None else obj.last_zone
    conf = det.get("confidence")
    if obj.last_seen_ts is None or ts >= obj.last_seen_ts:
        obj.last_seen_ts = ts
        obj.last_camera_id = camera_id
        obj.last_zone = zone
        obj.last_bbox = bbox
        obj.last_centroid = centroid
        if conf is not None:
            obj.last_confidence = float(conf)
        if snapshot_path:
            obj.last_snapshot_path = snapshot_path
        obj.updated_at_ts = ts
        if not obj.color and det.get("color"):
            obj.color = det["color"]
