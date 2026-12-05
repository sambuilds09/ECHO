"""Adaptive Physical World Memory service.

Features:
- Learn This Setup: capture a baseline of a room, desk, or zone with detected
  objects, approximate positions, camera, timestamps, confidence & snapshot path.
- Ingest structured observations (from live camera frames, uploaded snapshots,
  YOLO detections, or simulation).
- Compare new observations with any stored baseline (MATCHED / MOVED /
  DISAPPEARED / APPEARED) with before/after snapshot URLs and confidences.
- Editable and repeatable baselines.
"""
from __future__ import annotations

import math
import time
import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import SNAPSHOT_DIR
from ..models import Baseline, BaselineObject, Camera, Observation, PhysicalObject
from . import live_registry
from .graph_service import record_baseline_in_graph, record_observation_in_graph
from .object_identity import _bbox_centroid, make_canonical_name, resolve_physical_object, resolve_zone
from .protection_service import evaluate_observation

MOVE_THRESHOLD_PX = 30.0


def save_snapshot_bytes(camera_id: str, ts: float, jpeg_bytes: bytes,
                        prefix: str = "obs") -> str:
    """Persist JPEG bytes to SNAPSHOT_DIR/YYYY-MM-DD/ and return relative path."""
    day = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")
    folder = SNAPSHOT_DIR / day
    folder.mkdir(parents=True, exist_ok=True)
    fname = f"{prefix}_{camera_id}_{int(ts * 1000)}_{uuid.uuid4().hex[:6]}.jpg"
    rel = f"{day}/{fname}"
    (SNAPSHOT_DIR / rel).write_bytes(jpeg_bytes)
    return rel


def _live_snapshot_bytes(camera_id: str) -> tuple[bytes | None, dict]:
    cam = live_registry.get(camera_id)
    if cam is not None and cam.jpeg:
        return cam.jpeg, cam.meta or {}
    p = SNAPSHOT_DIR / f"{camera_id}.jpg"
    if p.exists():
        return p.read_bytes(), (cam.meta if cam else {})
    return None, (cam.meta if cam else {})


def _normalize_det(d: dict, db: Session, camera_id: str, default_zone: str | None) -> dict:
    cls = (d.get("object_class") or d.get("class") or "object").lower().strip()
    color = d.get("color") or (d.get("attributes") or {}).get("dominant_color")
    color = color.lower().strip() if isinstance(color, str) and color.strip() else None
    bbox = d.get("bbox")
    centroid = d.get("centroid") or _bbox_centroid(bbox)
    zone = resolve_zone(db, camera_id, bbox, d.get("zone") or default_zone)
    label = make_canonical_name(cls, color, d.get("label"))
    return {
        "object_id": d.get("object_id"),
        "object_class": cls,
        "color": color,
        "label": label,
        "bbox": bbox,
        "centroid": centroid,
        "zone": zone,
        "confidence": round(float(d.get("confidence", 0.85)), 4),
        "track_uid": d.get("track_uid") or d.get("track_id"),
        "attributes": {**(d.get("attributes") or {}), **({"dominant_color": color} if color else {})},
    }


def observation_dict(obs: Observation) -> dict:
    return {
        "observation_id": obs.observation_id,
        "camera_id": obs.camera_id,
        "zone_id": obs.zone_id,
        "zone_name": obs.zone_name,
        "recording_id": obs.recording_id,
        "session_id": obs.session_id,
        "video_offset_s": obs.video_offset_s,
        "ts": obs.ts,
        "source": obs.source,
        "snapshot_url": f"/snapshots/{obs.snapshot_path}" if obs.snapshot_path else None,
        "snapshot_path": obs.snapshot_path,
        "frame_w": obs.frame_w,
        "frame_h": obs.frame_h,
        "objects": obs.objects_json or [],
        "notes": obs.notes,
    }


def ingest_observation(
    db: Session,
    camera_id: str,
    ts: float | None = None,
    objects: list[dict] | None = None,
    jpeg_bytes: bytes | None = None,
    source: str = "camera_snapshot",
    zone_id: str | None = None,
    zone_name: str | None = None,
    frame_w: int = 640,
    frame_h: int = 360,
    notes: str | None = None,
    evaluate_protection: bool = True,
    recording_id: str | None = None,
    session_id: str | None = None,
    video_offset_s: float | None = None,
) -> dict:
    ts = float(ts if ts is not None else time.time())
    if db.get(Camera, camera_id) is None:
        db.add(Camera(camera_id=camera_id, name=camera_id))
        db.flush()

    live_bytes, live_meta = _live_snapshot_bytes(camera_id)
    if jpeg_bytes is None:
        jpeg_bytes = live_bytes

    snapshot_path = save_snapshot_bytes(camera_id, ts, jpeg_bytes, "obs") if jpeg_bytes else None

    if objects is None:
        # Use live telemetry detections if present (never fabricate detections)
        objects = live_meta.get("detections") or []

    # Snapshot previous positions before updating PhysicalObject records
    prev_positions: dict[str, tuple[str | None, list[float] | None]] = {}
    for po in db.execute(select(PhysicalObject)).scalars():
        prev_positions[po.object_id] = (po.last_zone, po.last_centroid)

    resolved_items: list[dict] = []
    resolved_pairs: list[tuple[dict, PhysicalObject]] = []
    for raw in objects:
        norm = _normalize_det(raw, db, camera_id, zone_name)
        phys = resolve_physical_object(
            db, camera_id, norm, ts, snapshot_path, recording_id=recording_id,
        )
        if phys is not None:
            norm["object_id"] = phys.object_id
            norm["canonical_name"] = phys.canonical_name
            resolved_pairs.append((norm, phys))
        resolved_items.append(norm)

    obs_id = f"OBS_{uuid.uuid4().hex[:14].upper()}"
    obs = Observation(
        observation_id=obs_id,
        camera_id=camera_id,
        zone_id=zone_id,
        zone_name=zone_name,
        recording_id=recording_id,
        session_id=session_id,
        video_offset_s=video_offset_s,
        ts=ts,
        source=source,
        snapshot_path=snapshot_path,
        frame_w=frame_w,
        frame_h=frame_h,
        objects_json=resolved_items,
        notes=notes,
    )
    db.add(obs)
    db.flush()

    record_observation_in_graph(db, obs, resolved_pairs, prev_positions=prev_positions)

    prot_result = {"evaluated": 0, "alerts": [], "skipped_reason": None}
    if evaluate_protection:
        cam_live_status = live_meta.get("status") if live_meta else None
        prot_result = evaluate_observation(db, obs, resolved_pairs,
                                           camera_live_status=cam_live_status)

    db.commit()
    return {
        "observation": observation_dict(obs),
        "protection": prot_result,
    }


def list_observations(db: Session, camera_id: str | None = None,
                      from_ts: float | None = None, to_ts: float | None = None,
                      limit: int = 100) -> list[dict]:
    q = select(Observation)
    if camera_id:
        q = q.where(Observation.camera_id == camera_id)
    if from_ts is not None:
        q = q.where(Observation.ts >= from_ts)
    if to_ts is not None:
        q = q.where(Observation.ts <= to_ts)
    rows = db.execute(q.order_by(Observation.ts.desc()).limit(limit)).scalars()
    return [observation_dict(o) for o in rows]


# ---------------------------------------------------------------------------
# Baselines ("Learn This Setup")
# ---------------------------------------------------------------------------
def _baseline_obj_dict(bo: BaselineObject) -> dict:
    return {
        "id": bo.id,
        "object_id": bo.object_id,
        "object_key": bo.object_key,
        "object_class": bo.object_class,
        "color": bo.color,
        "label": bo.label,
        "expected_zone": bo.expected_zone,
        "bbox": bo.bbox,
        "centroid": bo.centroid,
        "confidence": bo.confidence,
        "snapshot_url": f"/snapshots/{bo.snapshot_path}" if bo.snapshot_path else None,
        "attributes": bo.attributes or {},
    }


def baseline_dict(b: Baseline) -> dict:
    return {
        "baseline_id": b.baseline_id,
        "name": b.name,
        "camera_id": b.camera_id,
        "zone_id": b.zone_id,
        "zone_name": b.zone_name,
        "observation_id": b.observation_id,
        "snapshot_url": f"/snapshots/{b.snapshot_path}" if b.snapshot_path else None,
        "notes": b.notes,
        "is_active": b.is_active,
        "created_at_ts": b.created_at_ts,
        "updated_at_ts": b.updated_at_ts,
        "objects": [_baseline_obj_dict(o) for o in b.objects],
    }


def learn_baseline(
    db: Session,
    camera_id: str,
    name: str,
    zone_id: str | None = None,
    zone_name: str | None = None,
    observation_id: str | None = None,
    objects: list[dict] | None = None,
    jpeg_bytes: bytes | None = None,
    notes: str | None = None,
    ts: float | None = None,
    activate: bool = True,
) -> dict:
    now = float(ts if ts is not None else time.time())
    obs: Observation | None = None
    if observation_id:
        obs = db.get(Observation, observation_id)
        if obs is None:
            raise ValueError(f"observation '{observation_id}' not found")
        camera_id = obs.camera_id
        zone_id = zone_id or obs.zone_id
        zone_name = zone_name or obs.zone_name
        now = obs.ts
    else:
        res = ingest_observation(
            db, camera_id=camera_id, ts=now, objects=objects,
            jpeg_bytes=jpeg_bytes, source="baseline_capture",
            zone_id=zone_id, zone_name=zone_name, notes=notes,
            evaluate_protection=False,
        )
        obs = db.get(Observation, res["observation"]["observation_id"])

    if activate:
        q_prev = select(Baseline).where(Baseline.camera_id == camera_id, Baseline.is_active.is_(True))
        if zone_name:
            q_prev = q_prev.where(Baseline.zone_name == zone_name)
        for prev in db.execute(q_prev).scalars():
            prev.is_active = False

    bl_id = f"BL_{uuid.uuid4().hex[:12].upper()}"
    bl = Baseline(
        baseline_id=bl_id,
        name=name.strip() or f"Setup {camera_id}",
        camera_id=camera_id,
        zone_id=zone_id,
        zone_name=zone_name,
        observation_id=obs.observation_id if obs else None,
        snapshot_path=obs.snapshot_path if obs else None,
        notes=notes,
        is_active=activate,
        created_at_ts=now,
        updated_at_ts=now,
    )
    db.add(bl)
    db.flush()

    source_objs = objects if (objects is not None and observation_id is not None) else (obs.objects_json or [])
    used_keys: dict[str, int] = {}
    created_objs: list[BaselineObject] = []
    for item in source_objs:
        norm = _normalize_det(item, db, camera_id, zone_name)
        phys = resolve_physical_object(
            db, camera_id, norm, now,
            snapshot_path=obs.snapshot_path if obs else None,
        )
        if phys and zone_name and not phys.expected_zone:
            phys.expected_zone = zone_name
        base_key = "_".join(norm["label"].lower().split())
        idx = used_keys.get(base_key, 0) + 1
        used_keys[base_key] = idx
        key = base_key if idx == 1 else f"{base_key}_{idx}"
        bo = BaselineObject(
            baseline_id=bl.baseline_id,
            object_id=phys.object_id if phys else norm.get("object_id"),
            object_key=key,
            object_class=norm["object_class"],
            color=norm["color"],
            label=norm["label"],
            expected_zone=norm["zone"] or zone_name,
            bbox=norm["bbox"],
            centroid=norm["centroid"],
            confidence=norm["confidence"],
            snapshot_path=obs.snapshot_path if obs else None,
            attributes=norm["attributes"],
        )
        db.add(bo)
        created_objs.append(bo)

    db.flush()
    record_baseline_in_graph(db, bl, created_objs)
    db.commit()
    db.refresh(bl)
    return baseline_dict(bl)


def list_baselines(db: Session, camera_id: str | None = None,
                   active_only: bool = False) -> list[dict]:
    q = select(Baseline)
    if camera_id:
        q = q.where(Baseline.camera_id == camera_id)
    if active_only:
        q = q.where(Baseline.is_active.is_(True))
    rows = db.execute(q.order_by(Baseline.created_at_ts.desc())).scalars()
    return [baseline_dict(b) for b in rows]


def get_baseline(db: Session, baseline_id: str) -> dict | None:
    b = db.get(Baseline, baseline_id)
    return baseline_dict(b) if b else None


def update_baseline(db: Session, baseline_id: str, updates: dict) -> dict | None:
    b = db.get(Baseline, baseline_id)
    if b is None:
        return None
    for f in ("name", "zone_name", "notes"):
        if f in updates and updates[f] is not None:
            setattr(b, f, updates[f])
    if updates.get("is_active") is True:
        q_prev = select(Baseline).where(
            Baseline.camera_id == b.camera_id,
            Baseline.baseline_id != b.baseline_id,
            Baseline.is_active.is_(True),
        )
        if b.zone_name:
            q_prev = q_prev.where(Baseline.zone_name == b.zone_name)
        for prev in db.execute(q_prev).scalars():
            prev.is_active = False
        b.is_active = True
    elif updates.get("is_active") is False:
        b.is_active = False
    b.updated_at_ts = time.time()
    db.commit()
    db.refresh(b)
    return baseline_dict(b)


def upsert_baseline_object(db: Session, baseline_id: str, payload: dict,
                           obj_row_id: int | None = None) -> dict | None:
    b = db.get(Baseline, baseline_id)
    if b is None:
        return None
    if obj_row_id is not None:
        bo = db.get(BaselineObject, obj_row_id)
        if bo is None or bo.baseline_id != baseline_id:
            return None
        for f in ("label", "object_class", "color", "expected_zone", "bbox", "confidence"):
            if f in payload and payload[f] is not None:
                setattr(bo, f, payload[f])
        if bo.bbox:
            bo.centroid = _bbox_centroid(bo.bbox)
    else:
        norm = _normalize_det(payload, db, b.camera_id, b.zone_name)
        phys = resolve_physical_object(db, b.camera_id, norm, time.time(), b.snapshot_path)
        bo = BaselineObject(
            baseline_id=baseline_id,
            object_id=phys.object_id if phys else norm.get("object_id"),
            object_key=payload.get("object_key") or f"{norm['label'].replace(' ', '_')}_{uuid.uuid4().hex[:4]}",
            object_class=norm["object_class"],
            color=norm["color"],
            label=norm["label"],
            expected_zone=payload.get("expected_zone") or norm["zone"] or b.zone_name,
            bbox=norm["bbox"],
            centroid=norm["centroid"],
            confidence=norm["confidence"],
            snapshot_path=b.snapshot_path,
            attributes=norm["attributes"],
        )
        db.add(bo)
    b.updated_at_ts = time.time()
    db.commit()
    db.refresh(b)
    return baseline_dict(b)


def delete_baseline_object(db: Session, baseline_id: str, obj_row_id: int) -> dict | None:
    b = db.get(Baseline, baseline_id)
    if b is None:
        return None
    bo = db.get(BaselineObject, obj_row_id)
    if bo is None or bo.baseline_id != baseline_id:
        return None
    db.delete(bo)
    b.updated_at_ts = time.time()
    db.commit()
    db.refresh(b)
    return baseline_dict(b)


def delete_baseline(db: Session, baseline_id: str) -> bool:
    b = db.get(Baseline, baseline_id)
    if b is None:
        return False
    db.delete(b)
    db.commit()
    return True


# ---------------------------------------------------------------------------
# Baseline vs Observation Comparison
# ---------------------------------------------------------------------------
def _pair_score(base_item: dict, obs_item: dict) -> float | None:
    """Return compatibility distance (lower = better) or None if incompatible."""
    if base_item.get("object_class") != obs_item.get("object_class"):
        return None
    bc = (base_item.get("color") or "").lower().strip()
    oc = (obs_item.get("color") or "").lower().strip()
    if bc and oc and bc != oc:
        return None

    # Exact persistent object_id match strongly preferred
    if base_item.get("object_id") and base_item.get("object_id") == obs_item.get("object_id"):
        id_bonus = -500.0
    else:
        id_bonus = 0.0

    c1 = base_item.get("centroid") or _bbox_centroid(base_item.get("bbox"))
    c2 = obs_item.get("centroid") or _bbox_centroid(obs_item.get("bbox"))
    dist = math.hypot(c1[0] - c2[0], c1[1] - c2[1]) if (c1 and c2) else 0.0
    color_bonus = -50.0 if (bc and oc and bc == oc) else 0.0
    return id_bonus + color_bonus + dist


def diff_object_lists(
    before_objs: list[dict],
    after_objs: list[dict],
    before_meta: dict,
    after_meta: dict,
    move_threshold_px: float = MOVE_THRESHOLD_PX,
) -> dict:
    """Match before_objs against after_objs and classify UNCHANGED/MOVED/DISAPPEARED/APPEARED."""
    pairs: list[tuple[float, int, int]] = []
    for i, b in enumerate(before_objs):
        for j, a in enumerate(after_objs):
            s = _pair_score(b, a)
            if s is not None:
                pairs.append((s, i, j))
    pairs.sort(key=lambda x: x[0])

    matched_b: set[int] = set()
    matched_a: set[int] = set()
    unchanged: list[dict] = []
    moved: list[dict] = []

    for _, i, j in pairs:
        if i in matched_b or j in matched_a:
            continue
        matched_b.add(i)
        matched_a.add(j)
        b = before_objs[i]
        a = after_objs[j]
        c1 = b.get("centroid") or _bbox_centroid(b.get("bbox"))
        c2 = a.get("centroid") or _bbox_centroid(a.get("bbox"))
        dist = round(math.hypot(c1[0] - c2[0], c1[1] - c2[1]), 1) if (c1 and c2) else 0.0
        bz = b.get("expected_zone") or b.get("zone")
        az = a.get("zone") or a.get("expected_zone")
        zone_changed = bool(bz and az and bz != az)

        entry = {
            "object_id": a.get("object_id") or b.get("object_id"),
            "label": b.get("label") or a.get("label"),
            "object_class": b.get("object_class"),
            "color": b.get("color") or a.get("color"),
            "before_zone": bz,
            "after_zone": az,
            "before_bbox": b.get("bbox"),
            "after_bbox": a.get("bbox"),
            "displacement_px": dist,
            "before_confidence": b.get("confidence"),
            "after_confidence": a.get("confidence"),
            "before_snapshot_url": before_meta.get("snapshot_url"),
            "after_snapshot_url": after_meta.get("snapshot_url"),
            "before_ts": before_meta.get("ts"),
            "after_ts": after_meta.get("ts"),
        }
        if dist >= move_threshold_px or zone_changed:
            entry["change_type"] = "MOVED"
            moved.append(entry)
        else:
            entry["change_type"] = "UNCHANGED"
            unchanged.append(entry)

    disappeared = []
    for i, b in enumerate(before_objs):
        if i not in matched_b:
            disappeared.append({
                "change_type": "DISAPPEARED",
                "object_id": b.get("object_id"),
                "label": b.get("label"),
                "object_class": b.get("object_class"),
                "color": b.get("color"),
                "before_zone": b.get("expected_zone") or b.get("zone"),
                "before_bbox": b.get("bbox"),
                "before_confidence": b.get("confidence"),
                "before_snapshot_url": before_meta.get("snapshot_url"),
                "before_ts": before_meta.get("ts"),
            })

    appeared = []
    for j, a in enumerate(after_objs):
        if j not in matched_a:
            appeared.append({
                "change_type": "APPEARED",
                "object_id": a.get("object_id"),
                "label": a.get("label"),
                "object_class": a.get("object_class"),
                "color": a.get("color"),
                "after_zone": a.get("zone"),
                "after_bbox": a.get("bbox"),
                "after_confidence": a.get("confidence"),
                "after_snapshot_url": after_meta.get("snapshot_url"),
                "after_ts": after_meta.get("ts"),
            })

    parts = []
    if moved:
        parts.append("Moved: " + ", ".join(f"{m['label']} ({m['displacement_px']}px)" for m in moved))
    if disappeared:
        parts.append("Disappeared: " + ", ".join(d["label"] for d in disappeared))
    if appeared:
        parts.append("Appeared: " + ", ".join(a["label"] for a in appeared))
    if not parts:
        parts.append(f"No changes detected ({len(unchanged)} object(s) match).")

    return {
        "provenance": "OBSERVED",
        "before": before_meta,
        "after": after_meta,
        "unchanged": unchanged,
        "moved": moved,
        "disappeared": disappeared,
        "appeared": appeared,
        "counts": {
            "unchanged": len(unchanged),
            "moved": len(moved),
            "disappeared": len(disappeared),
            "appeared": len(appeared),
        },
        "summary": "; ".join(parts),
    }


def compare_with_baseline(db: Session, baseline_id: str,
                          observation_id: str | None = None,
                          move_threshold_px: float = MOVE_THRESHOLD_PX) -> dict:
    bl = db.get(Baseline, baseline_id)
    if bl is None:
        raise ValueError(f"baseline '{baseline_id}' not found")

    if observation_id:
        obs = db.get(Observation, observation_id)
        if obs is None:
            raise ValueError(f"observation '{observation_id}' not found")
    else:
        obs = db.execute(
            select(Observation)
            .where(Observation.camera_id == bl.camera_id)
            .order_by(Observation.ts.desc())
            .limit(1)
        ).scalars().first()
        if obs is None:
            raise ValueError(f"no observations stored for camera '{bl.camera_id}'")

    before_objs = [_baseline_obj_dict(o) for o in bl.objects]
    after_objs = list(obs.objects_json or [])
    before_meta = {
        "kind": "baseline",
        "baseline_id": bl.baseline_id,
        "name": bl.name,
        "camera_id": bl.camera_id,
        "zone_name": bl.zone_name,
        "ts": bl.created_at_ts,
        "snapshot_url": f"/snapshots/{bl.snapshot_path}" if bl.snapshot_path else None,
    }
    after_meta = {
        "kind": "observation",
        "observation_id": obs.observation_id,
        "camera_id": obs.camera_id,
        "zone_name": obs.zone_name,
        "ts": obs.ts,
        "snapshot_url": f"/snapshots/{obs.snapshot_path}" if obs.snapshot_path else None,
    }
    diff = diff_object_lists(before_objs, after_objs, before_meta, after_meta, move_threshold_px)
    return {
        "baseline": baseline_dict(bl),
        "observation": observation_dict(obs),
        **diff,
    }
