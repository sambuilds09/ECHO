"""Detection & Media Manager service.

Provides:
- Searchable, filterable gallery of detections (Events & Observations) and
  media files (Evidence frames/clips & Snapshots)
- Metadata-based origin classification (never guesses from image pixels)
- Safe single, multi-select, and testing-only deletion with:
  * Event, Evidence, Observation, VectorStore, and Memory Graph cleanup
  * Shared-image reference checks across all tables before file unlink
  * Strict path validation inside EVIDENCE_DIR / SNAPSHOT_DIR only
  * Full preservation of cameras, credentials, zones, baselines, and unrelated records
"""
from __future__ import annotations

import mimetypes
from pathlib import Path

from sqlalchemy import select, or_
from sqlalchemy.orm import Session

from ..config import EVIDENCE_DIR, SNAPSHOT_DIR
from ..models import (
    Baseline,
    BaselineObject,
    Camera,
    Event,
    Evidence,
    GraphEdge,
    GraphNode,
    Observation,
    PhysicalObject,
    ProtectionAlert,
    QueryLog,
)
from .graph_service import add_edge
from .vector_store import get_vector_store

_TEST_ENGINE_RULES = {"test", "inteltest", "itest"}
_TEST_SOURCES = {"simulation", "simulated", "synthetic", "test", "ai_generated", "demo", "scripted"}
_REAL_OBS_SOURCES = {"camera_snapshot", "event_frame", "baseline_capture"}


# ---------------------------------------------------------------------------
# Path safety
# ---------------------------------------------------------------------------
def resolve_safe_path(base_dir: Path, rel_path: str | None) -> Path | None:
    """Resolve `rel_path` strictly inside `base_dir`. Returns None if invalid or missing."""
    if not rel_path or not isinstance(rel_path, str):
        return None
    clean = rel_path.replace("\\", "/").lstrip("/")
    if not clean or ".." in Path(clean).parts or Path(rel_path).is_absolute():
        return None
    try:
        root = base_dir.resolve()
        target = (root / clean).resolve()
        if target == root or not target.is_relative_to(root):
            return None
        if not target.is_file():
            return None
        return target
    except Exception:
        return None


def _safe_unlink(base_dir: Path, rel_path: str | None) -> bool:
    target = resolve_safe_path(base_dir, rel_path)
    if target is None:
        return False
    try:
        target.unlink()
        # Clean up empty date subdirectory inside base_dir, never base_dir itself
        parent = target.parent
        root = base_dir.resolve()
        if parent != root and parent.is_relative_to(root) and not any(parent.iterdir()):
            parent.rmdir()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Metadata-only origin classification
# ---------------------------------------------------------------------------
def classify_event_origin(ev: Event, cam: Camera | None) -> tuple[str, str]:
    meta = ev.meta or {}
    src = str(meta.get("source") or "").lower().strip()
    rule = str(meta.get("engine_rule") or "").lower().strip()

    if meta.get("synthetic") is True or meta.get("is_test") is True:
        return "test_or_simulated", "Test / Synthetic Asset"
    if src in _TEST_SOURCES:
        return "test_or_simulated", "Test / Simulated Asset"
    if rule in _TEST_ENGINE_RULES:
        return "test_or_simulated", "Test Fixture Event"
    if cam is not None and (cam.mode or "").lower() == "demo":
        if src == "echo_event_model":
            return "test_or_simulated", "AI Model (Demo Simulation)"
        return "test_or_simulated", "Simulated / Demo Mode"
    if cam is not None and (cam.mode or "").lower() == "model":
        if src == "echo_event_model":
            return "real_camera", "Real Camera + AI Model"
        return "real_camera", "Real Camera Capture"
    return "unknown", "Unclassified Source"


def classify_observation_origin(obs: Observation, cam: Camera | None) -> tuple[str, str]:
    src = str(obs.source or "").lower().strip()
    if src in _TEST_SOURCES:
        return "test_or_simulated", "Test / Simulated Asset"
    if cam is not None and (cam.mode or "").lower() == "demo":
        return "test_or_simulated", "Simulated / Demo Mode"
    if cam is not None and (cam.mode or "").lower() == "model" and src in _REAL_OBS_SOURCES:
        return "real_camera", "Real Camera Capture"
    return "unknown", "Unclassified Source"


def _combine_origins(origins: list[tuple[str, str]]) -> tuple[str, str]:
    if not origins:
        return "unknown", "Unreferenced Media"
    cats = {c for c, _ in origins}
    if "real_camera" in cats:
        return "real_camera", "Real Camera Capture"
    if "unknown" in cats:
        return "unknown", "Unclassified Source"
    return "test_or_simulated", origins[0][1]


# ---------------------------------------------------------------------------
# Shared reference inspection
# ---------------------------------------------------------------------------
def _evidence_ref_count(db: Session, rel_path: str,
                        exclude_evidence_ids: set[int] | None = None,
                        exclude_event_ids: set[str] | None = None) -> int:
    q = select(Evidence).where(Evidence.file_path == rel_path)
    rows = list(db.execute(q).scalars())
    cnt = 0
    for r in rows:
        if exclude_evidence_ids and r.evidence_id in exclude_evidence_ids:
            continue
        if exclude_event_ids and r.event_id in exclude_event_ids:
            continue
        cnt += 1
    return cnt


def _snapshot_references(db: Session, rel_path: str,
                         exclude_obs_ids: set[str] | None = None,
                         exclude_event_ids: set[str] | None = None,
                         include_object_cache: bool = False) -> list[dict]:
    refs: list[dict] = []
    norm = rel_path.replace("\\", "/").lstrip("/")

    for obs in db.execute(select(Observation).where(Observation.snapshot_path == norm)).scalars():
        if exclude_obs_ids and obs.observation_id in exclude_obs_ids:
            continue
        refs.append({"table": "observations", "id": obs.observation_id, "camera_id": obs.camera_id})

    for bl in db.execute(select(Baseline).where(Baseline.snapshot_path == norm)).scalars():
        refs.append({"table": "baselines", "id": bl.baseline_id, "camera_id": bl.camera_id})

    for bo in db.execute(select(BaselineObject).where(BaselineObject.snapshot_path == norm)).scalars():
        refs.append({"table": "baseline_objects", "id": str(bo.id), "baseline_id": bo.baseline_id})

    if include_object_cache:
        for po in db.execute(select(PhysicalObject).where(PhysicalObject.last_snapshot_path == norm)).scalars():
            refs.append({"table": "physical_objects", "id": po.object_id, "camera_id": po.camera_id})

    for al in db.execute(select(ProtectionAlert).where(ProtectionAlert.evidence_snapshot == norm)).scalars():
        refs.append({"table": "protection_alerts", "id": al.alert_id, "camera_id": al.camera_id})

    snap_url = f"/snapshots/{norm}"
    for ev in db.execute(select(Event)).scalars():
        if exclude_event_ids and ev.event_id in exclude_event_ids:
            continue
        if (ev.meta or {}).get("snapshot_url") == snap_url:
            refs.append({"table": "events", "id": ev.event_id, "camera_id": ev.camera_id})

    return refs


def _clear_object_snapshot_cache(db: Session, rel_path: str) -> None:
    norm = rel_path.replace("\\", "/").lstrip("/")
    for po in db.execute(select(PhysicalObject).where(PhysicalObject.last_snapshot_path == norm)).scalars():
        po.last_snapshot_path = None


# ---------------------------------------------------------------------------
# Gallery listing (detections + images)
# ---------------------------------------------------------------------------
def _matches_query(q_lower: str, *fields) -> bool:
    if not q_lower:
        return True
    hay = " ".join(str(f) for f in fields if f is not None).lower()
    return q_lower in hay


def list_gallery(
    db: Session,
    q: str = "",
    kind: str = "all",
    origin: str = "all",
    camera_id: str | None = None,
    object_class: str | None = None,
    from_ts: float | None = None,
    to_ts: float | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict:
    q_lower = (q or "").strip().lower()
    cams = {c.camera_id: c for c in db.execute(select(Camera)).scalars()}

    # Precompute evidence file ref counts
    ev_rows_all = list(db.execute(select(Evidence)).scalars())
    ev_path_counts: dict[str, int] = {}
    for er in ev_rows_all:
        ev_path_counts[er.file_path] = ev_path_counts.get(er.file_path, 0) + 1

    # 1. Detections (Events + Observations)
    detections: list[dict] = []

    if kind in ("all", "event"):
        q_ev = select(Event)
        if camera_id:
            q_ev = q_ev.where(Event.camera_id == camera_id)
        if object_class:
            q_ev = q_ev.where(Event.object_class == object_class)
        if from_ts is not None:
            q_ev = q_ev.where(Event.ts >= from_ts)
        if to_ts is not None:
            q_ev = q_ev.where(Event.ts <= to_ts)

        for ev in db.execute(q_ev.order_by(Event.ts.desc())).scalars():
            cam = cams.get(ev.camera_id)
            cam_name = cam.name if cam else ev.camera_id
            cat, lbl = classify_event_origin(ev, cam)
            if origin != "all" and cat != origin:
                continue
            color = (ev.attributes or {}).get("dominant_color")
            obj_name = (f"{color} {ev.object_class}".strip()
                        if (color and ev.object_class and ev.object_class != "person")
                        else (ev.object_class or ev.event_type))
            if not _matches_query(q_lower, ev.event_id, obj_name, ev.object_class,
                                  ev.event_type, ev.camera_id, cam_name, ev.zone,
                                  ev.description, (ev.meta or {}).get("source")):
                continue

            frame_ev = next((e for e in ev.evidence if e.kind == "frame"),
                            ev.evidence[0] if ev.evidence else None)
            preview_url = (f"/evidence/{frame_ev.file_path}" if frame_ev
                           else (ev.meta or {}).get("snapshot_url"))
            media_items = [{
                "media_id": f"evidence:{e.evidence_id}",
                "scope": "evidence",
                "file_path": e.file_path,
                "url": f"/evidence/{e.file_path}",
                "mime_type": e.mime_type,
                "kind": e.kind,
                "shared_count": ev_path_counts.get(e.file_path, 1),
            } for e in ev.evidence]

            detections.append({
                "uid": f"event:{ev.event_id}",
                "kind": "event",
                "detection_id": ev.event_id,
                "event_type": ev.event_type,
                "object_name": obj_name,
                "object_class": ev.object_class,
                "camera_id": ev.camera_id,
                "camera_name": cam_name,
                "zone": ev.zone,
                "ts": ev.ts,
                "source": (ev.meta or {}).get("source") or (ev.meta or {}).get("engine_rule") or "event",
                "confidence": ev.confidence,
                "origin_category": cat,
                "origin_label": lbl,
                "is_test_asset": cat == "test_or_simulated",
                "preview_url": preview_url,
                "media_items": media_items,
                "sub_items": [],
                "description": ev.description,
            })

    if kind in ("all", "observation"):
        q_obs = select(Observation)
        if camera_id:
            q_obs = q_obs.where(Observation.camera_id == camera_id)
        if from_ts is not None:
            q_obs = q_obs.where(Observation.ts >= from_ts)
        if to_ts is not None:
            q_obs = q_obs.where(Observation.ts <= to_ts)

        for obs in db.execute(q_obs.order_by(Observation.ts.desc())).scalars():
            cam = cams.get(obs.camera_id)
            cam_name = cam.name if cam else obs.camera_id
            cat, lbl = classify_observation_origin(obs, cam)
            if origin != "all" and cat != origin:
                continue

            objs = obs.objects_json or []
            if object_class and not any((o.get("object_class") == object_class) for o in objs):
                continue

            obj_labels = [o.get("label") or o.get("object_class") or "object" for o in objs]
            obj_name = ", ".join(obj_labels) if obj_labels else "empty frame"
            confs = [o.get("confidence") for o in objs if o.get("confidence") is not None]
            avg_conf = round(sum(confs) / len(confs), 3) if confs else None

            if not _matches_query(q_lower, obs.observation_id, obj_name, obs.camera_id,
                                  cam_name, obs.zone_name, obs.source, obs.snapshot_path,
                                  obs.notes):
                continue

            snap_url = f"/snapshots/{obs.snapshot_path}" if obs.snapshot_path else None
            media_items = []
            if obs.snapshot_path:
                refs = _snapshot_references(db, obs.snapshot_path)
                media_items.append({
                    "media_id": f"file:snapshot:{obs.snapshot_path}",
                    "scope": "snapshot",
                    "file_path": obs.snapshot_path,
                    "url": snap_url,
                    "mime_type": "image/jpeg",
                    "kind": "snapshot",
                    "shared_count": len(refs),
                })

            detections.append({
                "uid": f"observation:{obs.observation_id}",
                "kind": "observation",
                "detection_id": obs.observation_id,
                "event_type": "observation",
                "object_name": obj_name,
                "object_class": objs[0].get("object_class") if len(objs) == 1 else None,
                "camera_id": obs.camera_id,
                "camera_name": cam_name,
                "zone": obs.zone_name,
                "ts": obs.ts,
                "source": obs.source,
                "confidence": avg_conf,
                "origin_category": cat,
                "origin_label": lbl,
                "is_test_asset": cat == "test_or_simulated",
                "preview_url": snap_url,
                "media_items": media_items,
                "sub_items": [
                    {
                        "index": i,
                        "label": o.get("label") or o.get("object_class"),
                        "object_class": o.get("object_class"),
                        "color": o.get("color"),
                        "confidence": o.get("confidence"),
                        "object_id": o.get("object_id"),
                    }
                    for i, o in enumerate(objs)
                ],
                "description": obs.notes or f"Observation ({obs.source}): {obj_name}",
            })

    detections.sort(key=lambda d: d["ts"], reverse=True)

    # 2. Images / Media Gallery (Evidence records + Snapshot files)
    images: list[dict] = []
    seen_files: set[tuple[str, str]] = set()

    if kind in ("all", "image"):
        # Evidence records
        ev_map = {e.event_id: e for e in db.execute(select(Event)).scalars()}
        for er in ev_rows_all:
            if not (er.mime_type or "").startswith("image/"):
                continue
            ev = ev_map.get(er.event_id)
            if ev is None:
                continue
            if camera_id and ev.camera_id != camera_id:
                continue
            if object_class and ev.object_class != object_class:
                continue
            if from_ts is not None and ev.ts < from_ts:
                continue
            if to_ts is not None and ev.ts > to_ts:
                continue
            cam = cams.get(ev.camera_id)
            cam_name = cam.name if cam else ev.camera_id
            cat, lbl = classify_event_origin(ev, cam)
            if origin != "all" and cat != origin:
                continue
            if not _matches_query(q_lower, er.file_path, ev.event_id, ev.object_class,
                                  ev.camera_id, cam_name, (ev.meta or {}).get("source")):
                continue

            p = resolve_safe_path(EVIDENCE_DIR, er.file_path)
            key = ("evidence", er.file_path)
            seen_files.add(key)
            ref_count = ev_path_counts.get(er.file_path, 1)
            images.append({
                "media_id": f"evidence:{er.evidence_id}",
                "scope": "evidence",
                "file_path": er.file_path,
                "url": f"/evidence/{er.file_path}",
                "mime_type": er.mime_type,
                "size_bytes": p.stat().st_size if p else None,
                "exists_on_disk": p is not None,
                "camera_id": ev.camera_id,
                "camera_name": cam_name,
                "ts": ev.ts,
                "object_name": ev.object_class or ev.event_type,
                "detection_id": ev.event_id,
                "source": (ev.meta or {}).get("source") or "event_evidence",
                "origin_category": cat,
                "origin_label": lbl,
                "is_test_asset": cat == "test_or_simulated",
                "ref_count": ref_count,
                "is_shared": ref_count > 1,
                "references": [{"table": "events", "id": ev.event_id}],
            })

        # Unreferenced physical files in EVIDENCE_DIR (orphans)
        if EVIDENCE_DIR.exists():
            for fp in EVIDENCE_DIR.rglob("*"):
                if not fp.is_file():
                    continue
                mime, _ = mimetypes.guess_type(fp.name)
                if not (mime or "").startswith("image/"):
                    continue
                rel = fp.relative_to(EVIDENCE_DIR).as_posix()
                if ("evidence", rel) in seen_files:
                    continue
                if origin != "all" and origin != "unknown":
                    continue
                if camera_id or object_class:
                    continue
                if not _matches_query(q_lower, rel):
                    continue
                seen_files.add(("evidence", rel))
                images.append({
                    "media_id": f"file:evidence:{rel}",
                    "scope": "evidence",
                    "file_path": rel,
                    "url": f"/evidence/{rel}",
                    "mime_type": mime or "image/jpeg",
                    "size_bytes": fp.stat().st_size,
                    "exists_on_disk": True,
                    "camera_id": None,
                    "camera_name": None,
                    "ts": fp.stat().st_mtime,
                    "object_name": "unreferenced evidence file",
                    "detection_id": None,
                    "source": "orphan_file",
                    "origin_category": "unknown",
                    "origin_label": "Unreferenced Media",
                    "is_test_asset": False,
                    "ref_count": 0,
                    "is_shared": False,
                    "references": [],
                })

        # Snapshot files in SNAPSHOT_DIR + DB-referenced snapshot paths
        obs_by_snap: dict[str, list[Observation]] = {}
        for o in db.execute(select(Observation)).scalars():
            if o.snapshot_path:
                obs_by_snap.setdefault(o.snapshot_path.replace("\\", "/").lstrip("/"), []).append(o)

        all_snap_rels: set[str] = set(obs_by_snap.keys())
        for bl in db.execute(select(Baseline)).scalars():
            if bl.snapshot_path:
                all_snap_rels.add(bl.snapshot_path.replace("\\", "/").lstrip("/"))
        if SNAPSHOT_DIR.exists():
            for fp in SNAPSHOT_DIR.rglob("*"):
                if not fp.is_file():
                    continue
                mime, _ = mimetypes.guess_type(fp.name)
                if not (mime or "").startswith("image/"):
                    continue
                all_snap_rels.add(fp.relative_to(SNAPSHOT_DIR).as_posix())

        for rel in sorted(all_snap_rels):
            p = resolve_safe_path(SNAPSHOT_DIR, rel)
            refs = _snapshot_references(db, rel)
            obs_list = obs_by_snap.get(rel, [])
            origins: list[tuple[str, str]] = []
            for o in obs_list:
                origins.append(classify_observation_origin(o, cams.get(o.camera_id)))
            for rf in refs:
                if rf["table"] == "baselines":
                    cam = cams.get(rf.get("camera_id"))
                    if cam and cam.mode == "demo":
                        origins.append(("test_or_simulated", "Simulated / Demo Mode"))
                    elif cam and cam.mode == "model":
                        origins.append(("real_camera", "Real Camera Capture"))
            # Top-level latest camera frame `<camera_id>.jpg`
            if not origins and "/" not in rel and rel.endswith(".jpg"):
                cid_guess = rel[:-4]
                if cid_guess in cams:
                    cam = cams[cid_guess]
                    origins.append(("test_or_simulated", "Simulated / Demo Mode")
                                   if cam.mode == "demo"
                                   else ("real_camera", "Real Camera Capture"))

            cat, lbl = _combine_origins(origins)
            if origin != "all" and cat != origin:
                continue

            first_obs = obs_list[0] if obs_list else None
            cam_id = (first_obs.camera_id if first_obs
                      else (refs[0].get("camera_id") if refs else None))
            if not cam_id and "/" not in rel and rel.endswith(".jpg") and rel[:-4] in cams:
                cam_id = rel[:-4]
            if camera_id and cam_id != camera_id:
                continue
            ts_val = (first_obs.ts if first_obs else (p.stat().st_mtime if p else None))
            if from_ts is not None and (ts_val is None or ts_val < from_ts):
                continue
            if to_ts is not None and (ts_val is None or ts_val > to_ts):
                continue
            if object_class and first_obs and not any(
                o.get("object_class") == object_class for o in (first_obs.objects_json or [])
            ):
                continue
            if object_class and not first_obs:
                continue

            cam_name = cams[cam_id].name if cam_id and cam_id in cams else cam_id
            obj_name = (", ".join(o.get("label") or o.get("object_class") or "object"
                                  for o in (first_obs.objects_json or []))
                        if first_obs and first_obs.objects_json
                        else ("camera snapshot" if "/" not in rel else "snapshot"))

            if not _matches_query(q_lower, rel, cam_id, cam_name, obj_name,
                                  first_obs.observation_id if first_obs else None,
                                  first_obs.source if first_obs else None):
                continue

            images.append({
                "media_id": f"file:snapshot:{rel}",
                "scope": "snapshot",
                "file_path": rel,
                "url": f"/snapshots/{rel}",
                "mime_type": "image/jpeg",
                "size_bytes": p.stat().st_size if p else None,
                "exists_on_disk": p is not None,
                "camera_id": cam_id,
                "camera_name": cam_name,
                "ts": ts_val,
                "object_name": obj_name,
                "detection_id": first_obs.observation_id if first_obs else None,
                "source": first_obs.source if first_obs else ("live_snapshot" if "/" not in rel else "snapshot"),
                "origin_category": cat,
                "origin_label": lbl,
                "is_test_asset": cat == "test_or_simulated",
                "ref_count": len(refs),
                "is_shared": len(refs) > 1,
                "references": refs,
            })

        images.sort(key=lambda im: im["ts"] or 0.0, reverse=True)

    summary = {
        "total_detections": len(detections),
        "total_images": len(images),
        "test_detections": sum(1 for d in detections if d["is_test_asset"]),
        "real_detections": sum(1 for d in detections if d["origin_category"] == "real_camera"),
        "test_images": sum(1 for im in images if im["is_test_asset"]),
        "real_images": sum(1 for im in images if im["origin_category"] == "real_camera"),
        "shared_images": sum(1 for im in images if im["is_shared"]),
    }

    return {
        "detections": detections[offset:offset + limit] if kind != "image" else [],
        "images": images[offset:offset + limit] if kind in ("all", "image") else [],
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Graph cleanup helper
# ---------------------------------------------------------------------------
def _remove_graph_node_and_bridge(db: Session, node_id: str) -> None:
    node = db.get(GraphNode, node_id)
    incoming_before = list(db.execute(
        select(GraphEdge).where(GraphEdge.dst_node_id == node_id, GraphEdge.relation == "BEFORE")
    ).scalars())
    outgoing_before = list(db.execute(
        select(GraphEdge).where(GraphEdge.src_node_id == node_id, GraphEdge.relation == "BEFORE")
    ).scalars())

    edges = list(db.execute(
        select(GraphEdge).where(or_(GraphEdge.src_node_id == node_id,
                                    GraphEdge.dst_node_id == node_id))
    ).scalars())
    for e in edges:
        db.delete(e)
    db.flush()

    if node is not None:
        db.delete(node)
        db.flush()

    # Bridge chronological BEFORE/AFTER chain between remaining neighbor nodes
    for inc in incoming_before:
        for out in outgoing_before:
            if inc.src_node_id == out.dst_node_id:
                continue
            prev_n = db.get(GraphNode, inc.src_node_id)
            next_n = db.get(GraphNode, out.dst_node_id)
            if prev_n is not None and next_n is not None:
                add_edge(db, prev_n.node_id, next_n.node_id, "BEFORE", ts=next_n.ts)
                add_edge(db, next_n.node_id, prev_n.node_id, "AFTER", ts=next_n.ts)


# ---------------------------------------------------------------------------
# Deletion Operations
# ---------------------------------------------------------------------------
def _delete_event_internal(db: Session, event_id: str, delete_unshared_media: bool = True) -> dict | None:
    ev = db.get(Event, event_id)
    if ev is None:
        return None

    ev_files = [e.file_path for e in ev.evidence]
    snap_url = (ev.meta or {}).get("snapshot_url")

    # Clear QueryLog references without deleting query history
    for ql in db.execute(select(QueryLog).where(QueryLog.top_event_id == event_id)).scalars():
        ql.top_event_id = None

    _remove_graph_node_and_bridge(db, f"event:{event_id}")
    db.delete(ev)
    db.flush()

    try:
        get_vector_store().delete(event_id)
    except Exception:
        pass

    deleted_files: list[str] = []
    preserved_shared: list[str] = []
    if delete_unshared_media:
        for rel in ev_files:
            if _evidence_ref_count(db, rel) == 0:
                if _safe_unlink(EVIDENCE_DIR, rel):
                    deleted_files.append(f"evidence:{rel}")
            else:
                preserved_shared.append(f"evidence:{rel}")
        if isinstance(snap_url, str) and snap_url.startswith("/snapshots/"):
            rel_s = snap_url[len("/snapshots/"):]
            if not _snapshot_references(db, rel_s):
                _clear_object_snapshot_cache(db, rel_s)
                if _safe_unlink(SNAPSHOT_DIR, rel_s):
                    deleted_files.append(f"snapshot:{rel_s}")
            else:
                preserved_shared.append(f"snapshot:{rel_s}")

    return {
        "kind": "event",
        "detection_id": event_id,
        "deleted_files": deleted_files,
        "preserved_shared_files": preserved_shared,
    }


def _delete_observation_internal(db: Session, obs_id: str, delete_unshared_media: bool = True) -> dict | None:
    obs = db.get(Observation, obs_id)
    if obs is None:
        return None

    snap_rel = obs.snapshot_path.replace("\\", "/").lstrip("/") if obs.snapshot_path else None

    # Preserve Baselines while clearing FK reference to the deleted Observation
    for bl in db.execute(select(Baseline).where(Baseline.observation_id == obs_id)).scalars():
        bl.observation_id = None

    _remove_graph_node_and_bridge(db, f"obs:{obs_id}")
    db.delete(obs)
    db.flush()

    deleted_files: list[str] = []
    preserved_shared: list[str] = []
    if delete_unshared_media and snap_rel:
        refs = _snapshot_references(db, snap_rel)
        if len(refs) == 0:
            _clear_object_snapshot_cache(db, snap_rel)
            if _safe_unlink(SNAPSHOT_DIR, snap_rel):
                deleted_files.append(f"snapshot:{snap_rel}")
        else:
            preserved_shared.append(f"snapshot:{snap_rel}")

    return {
        "kind": "observation",
        "detection_id": obs_id,
        "deleted_files": deleted_files,
        "preserved_shared_files": preserved_shared,
    }


def _delete_observation_item_internal(db: Session, composite_id: str) -> dict | None:
    if "#" not in composite_id:
        return None
    obs_id, idx_s = composite_id.rsplit("#", 1)
    try:
        idx = int(idx_s)
    except ValueError:
        return None
    obs = db.get(Observation, obs_id)
    if obs is None:
        return None
    objs = list(obs.objects_json or [])
    if idx < 0 or idx >= len(objs):
        return None
    removed = objs.pop(idx)
    obs.objects_json = objs

    obj_id = removed.get("object_id")
    if obj_id:
        obs_nid = f"obs:{obs_id}"
        obj_nid = f"object:{obj_id}"
        for edge in db.execute(
            select(GraphEdge).where(
                GraphEdge.src_node_id == obj_nid,
                GraphEdge.dst_node_id == obs_nid,
            )
        ).scalars():
            db.delete(edge)

    db.flush()
    return {
        "kind": "observation_item",
        "detection_id": composite_id,
        "deleted_files": [],
        "preserved_shared_files": ([f"snapshot:{obs.snapshot_path}"] if obs.snapshot_path else []),
    }


def delete_detection(db: Session, kind: str, detection_id: str,
                     delete_unshared_media: bool = True) -> dict | None:
    if kind == "event":
        res = _delete_event_internal(db, detection_id, delete_unshared_media)
    elif kind == "observation":
        res = _delete_observation_internal(db, detection_id, delete_unshared_media)
    elif kind == "observation_item":
        res = _delete_observation_item_internal(db, detection_id)
    else:
        raise ValueError("kind must be 'event', 'observation', or 'observation_item'")

    if res is None:
        return None
    db.commit()
    return res


def bulk_delete_detections(db: Session, items: list[dict],
                           delete_unshared_media: bool = True) -> dict:
    deleted: list[dict] = []
    not_found: list[dict] = []
    deleted_files: list[str] = []
    preserved_shared: list[str] = []

    for item in items:
        kind = item.get("kind")
        did = item.get("detection_id")
        if not kind or not did:
            continue
        if kind == "event":
            res = _delete_event_internal(db, did, delete_unshared_media)
        elif kind == "observation":
            res = _delete_observation_internal(db, did, delete_unshared_media)
        elif kind == "observation_item":
            res = _delete_observation_item_internal(db, did)
        else:
            raise ValueError(f"unsupported kind '{kind}'")

        if res is None:
            not_found.append({"kind": kind, "detection_id": did})
        else:
            deleted.append({"kind": kind, "detection_id": did})
            deleted_files.extend(res["deleted_files"])
            preserved_shared.extend(res["preserved_shared_files"])

    db.commit()
    return {
        "deleted_count": len(deleted),
        "deleted": deleted,
        "not_found": not_found,
        "deleted_files": sorted(set(deleted_files)),
        "preserved_shared_files": sorted(set(preserved_shared)),
    }


def delete_images(db: Session, media_ids: list[str]) -> dict:
    """Safely delete selected image files/records after verifying shared references."""
    deleted_files: list[str] = []
    detached_records: list[str] = []
    preserved_shared: list[dict] = []
    invalid_or_missing: list[str] = []

    for mid in media_ids:
        if mid.startswith("evidence:"):
            try:
                ev_row_id = int(mid.split(":", 1)[1])
            except ValueError:
                invalid_or_missing.append(mid)
                continue
            ev_row = db.get(Evidence, ev_row_id)
            if ev_row is None:
                invalid_or_missing.append(mid)
                continue
            rel = ev_row.file_path
            other_refs = _evidence_ref_count(db, rel, exclude_evidence_ids={ev_row_id})
            if other_refs > 0:
                # Remove only this Evidence row; preserve shared file for other events
                db.delete(ev_row)
                db.flush()
                detached_records.append(mid)
                preserved_shared.append({
                    "media_id": mid,
                    "file_path": rel,
                    "reason": "shared_by_other_evidence",
                    "remaining_refs": other_refs,
                })
            else:
                db.delete(ev_row)
                db.flush()
                detached_records.append(mid)
                if _safe_unlink(EVIDENCE_DIR, rel):
                    deleted_files.append(f"evidence:{rel}")

        elif mid.startswith("file:evidence:"):
            rel = mid[len("file:evidence:"):]
            if resolve_safe_path(EVIDENCE_DIR, rel) is None:
                invalid_or_missing.append(mid)
                continue
            refs = _evidence_ref_count(db, rel)
            if refs > 0:
                preserved_shared.append({
                    "media_id": mid,
                    "file_path": rel,
                    "reason": "referenced_by_evidence",
                    "remaining_refs": refs,
                })
            elif _safe_unlink(EVIDENCE_DIR, rel):
                deleted_files.append(f"evidence:{rel}")

        elif mid.startswith("file:snapshot:"):
            rel = mid[len("file:snapshot:"):]
            if resolve_safe_path(SNAPSHOT_DIR, rel) is None:
                # Still allow clearing broken path if no refs? No, invalid/missing
                invalid_or_missing.append(mid)
                continue
            norm = rel.replace("\\", "/").lstrip("/")
            refs = _snapshot_references(db, norm)
            if len(refs) == 0:
                _clear_object_snapshot_cache(db, norm)
                if _safe_unlink(SNAPSHOT_DIR, norm):
                    deleted_files.append(f"snapshot:{norm}")
            elif len(refs) == 1 and refs[0]["table"] == "observations":
                # Single observation owns this snapshot (not shared with Baselines/Alerts/other Obs)
                obs = db.get(Observation, refs[0]["id"])
                if obs is not None:
                    obs.snapshot_path = None
                    db.flush()
                    detached_records.append(f"observation:{obs.observation_id}")
                _clear_object_snapshot_cache(db, norm)
                if _safe_unlink(SNAPSHOT_DIR, norm):
                    deleted_files.append(f"snapshot:{norm}")
            else:
                preserved_shared.append({
                    "media_id": mid,
                    "file_path": norm,
                    "reason": "shared_by_records",
                    "remaining_refs": len(refs),
                    "references": refs,
                })
        else:
            invalid_or_missing.append(mid)

    db.commit()
    return {
        "deleted_files": sorted(set(deleted_files)),
        "detached_records": detached_records,
        "preserved_shared": preserved_shared,
        "invalid_or_missing": invalid_or_missing,
    }


def clear_testing_detections(db: Session, camera_id: str | None = None,
                             delete_unshared_media: bool = True) -> dict:
    """Delete ONLY detections classified by stored metadata as test/simulated/AI-generated."""
    cams = {c.camera_id: c for c in db.execute(select(Camera)).scalars()}
    items: list[dict] = []

    q_ev = select(Event)
    if camera_id:
        q_ev = q_ev.where(Event.camera_id == camera_id)
    for ev in db.execute(q_ev).scalars():
        cat, _ = classify_event_origin(ev, cams.get(ev.camera_id))
        if cat == "test_or_simulated":
            items.append({"kind": "event", "detection_id": ev.event_id})

    q_obs = select(Observation)
    if camera_id:
        q_obs = q_obs.where(Observation.camera_id == camera_id)
    for obs in db.execute(q_obs).scalars():
        cat, _ = classify_observation_origin(obs, cams.get(obs.camera_id))
        if cat == "test_or_simulated":
            items.append({"kind": "observation", "detection_id": obs.observation_id})

    res = bulk_delete_detections(db, items, delete_unshared_media=delete_unshared_media)
    return {"cleared_kind": "testing_detections", **res}


def clear_test_media(db: Session, camera_id: str | None = None) -> dict:
    """Delete ONLY media files whose metadata classifies them as test/simulated,
    and that are NOT shared with real camera captures, unclassified records, or baselines."""
    gallery = list_gallery(db, kind="image", origin="test_or_simulated",
                           camera_id=camera_id, limit=5000)
    candidate_ids: list[str] = []
    skipped_baselines: list[dict] = []

    for im in gallery["images"]:
        refs = im.get("references") or []
        if any(r.get("table") in ("baselines", "baseline_objects", "protection_alerts") for r in refs):
            skipped_baselines.append({
                "media_id": im["media_id"],
                "file_path": im["file_path"],
                "reason": "referenced_by_baseline_or_alert",
            })
            continue
        candidate_ids.append(im["media_id"])

    res = delete_images(db, candidate_ids)
    res["preserved_shared"].extend(skipped_baselines)
    return {"cleared_kind": "test_generated_media", **res}
