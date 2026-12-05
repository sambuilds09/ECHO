"""Physical World Memory Graph service (SQLite/SQLAlchemy backed).

Nodes:
  OBJECT, CAMERA, ZONE, OBSERVATION, EVENT, BASELINE
Edges:
  OBSERVED_IN, ASSOCIATED_WITH, MOVED_TO, BEFORE, AFTER, BASELINE_OF

All graph relationships are derived strictly from stored observations,
baselines, events, and persistent PhysicalObject identities — never from
temporary tracker IDs alone.
"""
from __future__ import annotations

import math
from sqlalchemy import select, or_
from sqlalchemy.orm import Session

from ..models import (
    Baseline, BaselineObject, Camera, Event, GraphEdge, GraphNode,
    Observation, PhysicalObject, Zone,
)


def upsert_node(db: Session, node_id: str, node_type: str, label: str,
                ref_id: str, ts: float | None = None, props: dict | None = None) -> GraphNode:
    node = db.get(GraphNode, node_id)
    if node is None:
        node = GraphNode(
            node_id=node_id, node_type=node_type, label=label,
            ref_id=ref_id, ts=ts, props=props or {},
        )
        db.add(node)
        db.flush()
    else:
        node.label = label
        if ts is not None:
            node.ts = ts
        if props:
            node.props = {**(node.props or {}), **props}
    return node


def add_edge(db: Session, src_node_id: str, dst_node_id: str, relation: str,
             ts: float | None = None, weight: float = 1.0,
             props: dict | None = None) -> GraphEdge:
    existing = db.execute(select(GraphEdge).where(
        GraphEdge.src_node_id == src_node_id,
        GraphEdge.dst_node_id == dst_node_id,
        GraphEdge.relation == relation,
        GraphEdge.ts == ts if ts is not None else GraphEdge.ts.is_(None),
    )).scalars().first()
    if existing is not None:
        if props:
            existing.props = {**(existing.props or {}), **props}
        return existing
    edge = GraphEdge(
        src_node_id=src_node_id, dst_node_id=dst_node_id, relation=relation,
        ts=ts, weight=weight, props=props or {},
    )
    db.add(edge)
    db.flush()
    return edge


def _ensure_camera_node(db: Session, camera_id: str) -> str:
    cam = db.get(Camera, camera_id)
    label = cam.name if cam else camera_id
    nid = f"camera:{camera_id}"
    upsert_node(db, nid, "CAMERA", label, camera_id, props={"camera_id": camera_id})
    return nid


def _ensure_zone_node(db: Session, camera_id: str, zone_name: str) -> str:
    nid = f"zone:{camera_id}:{zone_name}"
    upsert_node(db, nid, "ZONE", zone_name, f"{camera_id}:{zone_name}",
                props={"camera_id": camera_id, "zone": zone_name})
    cam_nid = _ensure_camera_node(db, camera_id)
    add_edge(db, nid, cam_nid, "ASSOCIATED_WITH")
    return nid


def _ensure_object_node(db: Session, obj: PhysicalObject) -> str:
    nid = f"object:{obj.object_id}"
    upsert_node(db, nid, "OBJECT", obj.canonical_name, obj.object_id, ts=obj.last_seen_ts,
                props={"object_class": obj.object_class, "color": obj.color,
                       "monitoring_mode": obj.monitoring_mode, "status": obj.status})
    return nid


def record_observation_in_graph(
    db: Session,
    obs: Observation,
    resolved_pairs: list[tuple[dict, PhysicalObject]],
    prev_positions: dict[str, tuple[str | None, list[float] | None]] | None = None,
) -> None:
    """Update graph nodes & edges for a newly persisted Observation."""
    cam_nid = _ensure_camera_node(db, obs.camera_id)
    obs_nid = f"obs:{obs.observation_id}"
    upsert_node(db, obs_nid, "OBSERVATION", f"Obs @ {obs.camera_id}", obs.observation_id,
                ts=obs.ts, props={"camera_id": obs.camera_id, "source": obs.source,
                                  "snapshot_path": obs.snapshot_path})
    add_edge(db, obs_nid, cam_nid, "ASSOCIATED_WITH", ts=obs.ts)

    # Chronological BEFORE/AFTER link with immediately preceding observation on same camera
    prev_obs = db.execute(
        select(Observation).where(
            Observation.camera_id == obs.camera_id,
            Observation.observation_id != obs.observation_id,
            Observation.ts <= obs.ts,
        ).order_by(Observation.ts.desc()).limit(1)
    ).scalars().first()
    if prev_obs is not None:
        prev_nid = f"obs:{prev_obs.observation_id}"
        upsert_node(db, prev_nid, "OBSERVATION", f"Obs @ {prev_obs.camera_id}",
                    prev_obs.observation_id, ts=prev_obs.ts)
        add_edge(db, prev_nid, obs_nid, "BEFORE", ts=obs.ts)
        add_edge(db, obs_nid, prev_nid, "AFTER", ts=obs.ts)

    if obs.zone_name:
        zn_nid = _ensure_zone_node(db, obs.camera_id, obs.zone_name)
        add_edge(db, obs_nid, zn_nid, "OBSERVED_IN", ts=obs.ts)

    for det, phys in resolved_pairs:
        obj_nid = _ensure_object_node(db, phys)
        conf = det.get("confidence")
        add_edge(db, obj_nid, obs_nid, "OBSERVED_IN", ts=obs.ts,
                 props={"confidence": conf, "bbox": det.get("bbox")})
        add_edge(db, obj_nid, cam_nid, "OBSERVED_IN", ts=obs.ts,
                 props={"confidence": conf})

        det_zone = det.get("zone") or obs.zone_name
        if det_zone:
            zn_nid = _ensure_zone_node(db, obs.camera_id, det_zone)
            add_edge(db, obj_nid, zn_nid, "OBSERVED_IN", ts=obs.ts,
                     props={"confidence": conf})

        # Detect movement relative to previous recorded position
        if prev_positions and phys.object_id in prev_positions:
            old_zone, old_c = prev_positions[phys.object_id]
            new_c = det.get("centroid") or phys.last_centroid
            moved_dist = (math.hypot(new_c[0] - old_c[0], new_c[1] - old_c[1])
                          if (old_c and new_c) else 0.0)
            if (old_zone and det_zone and old_zone != det_zone) or moved_dist >= 30.0:
                if det_zone:
                    zn_nid = _ensure_zone_node(db, obs.camera_id, det_zone)
                    add_edge(db, obj_nid, zn_nid, "MOVED_TO", ts=obs.ts,
                             props={"from_zone": old_zone, "to_zone": det_zone,
                                    "displacement_px": round(moved_dist, 1)})
                else:
                    add_edge(db, obj_nid, obs_nid, "MOVED_TO", ts=obs.ts,
                             props={"displacement_px": round(moved_dist, 1)})


def record_baseline_in_graph(db: Session, baseline: Baseline,
                             bl_objects: list[BaselineObject]) -> None:
    bl_nid = f"baseline:{baseline.baseline_id}"
    upsert_node(db, bl_nid, "BASELINE", baseline.name, baseline.baseline_id,
                ts=baseline.created_at_ts,
                props={"camera_id": baseline.camera_id, "zone": baseline.zone_name,
                       "is_active": baseline.is_active})
    cam_nid = _ensure_camera_node(db, baseline.camera_id)
    add_edge(db, bl_nid, cam_nid, "ASSOCIATED_WITH", ts=baseline.created_at_ts)
    if baseline.zone_name:
        zn_nid = _ensure_zone_node(db, baseline.camera_id, baseline.zone_name)
        add_edge(db, bl_nid, zn_nid, "ASSOCIATED_WITH", ts=baseline.created_at_ts)

    for bo in bl_objects:
        if bo.object_id:
            phys = db.get(PhysicalObject, bo.object_id)
            if phys is not None:
                obj_nid = _ensure_object_node(db, phys)
                add_edge(db, obj_nid, bl_nid, "ASSOCIATED_WITH",
                         ts=baseline.created_at_ts,
                         props={"expected_zone": bo.expected_zone, "bbox": bo.bbox})


def record_event_in_graph(db: Session, ev: Event,
                          phys: PhysicalObject | None = None) -> None:
    cam_nid = _ensure_camera_node(db, ev.camera_id)
    ev_nid = f"event:{ev.event_id}"
    upsert_node(db, ev_nid, "EVENT", f"{ev.event_type}: {ev.object_class or 'scene'}",
                ev.event_id, ts=ev.ts,
                props={"event_type": ev.event_type, "object_class": ev.object_class,
                       "camera_id": ev.camera_id, "confidence": ev.confidence})
    add_edge(db, ev_nid, cam_nid, "OBSERVED_IN", ts=ev.ts)

    if ev.zone:
        zn_nid = _ensure_zone_node(db, ev.camera_id, ev.zone)
        add_edge(db, ev_nid, zn_nid, "OBSERVED_IN", ts=ev.ts)

    if phys is not None:
        obj_nid = _ensure_object_node(db, phys)
        add_edge(db, obj_nid, ev_nid, "ASSOCIATED_WITH", ts=ev.ts)
        if ev.event_type in ("object_moved", "zone_exit") and ev.zone:
            zn_nid = _ensure_zone_node(db, ev.camera_id, ev.zone)
            add_edge(db, obj_nid, zn_nid, "MOVED_TO", ts=ev.ts)

    prev_ev = db.execute(
        select(Event).where(
            Event.camera_id == ev.camera_id,
            Event.event_id != ev.event_id,
            Event.ts <= ev.ts,
        ).order_by(Event.ts.desc()).limit(1)
    ).scalars().first()
    if prev_ev is not None:
        prev_nid = f"event:{prev_ev.event_id}"
        upsert_node(db, prev_nid, "EVENT",
                    f"{prev_ev.event_type}: {prev_ev.object_class or 'scene'}",
                    prev_ev.event_id, ts=prev_ev.ts,
                    props={"event_type": prev_ev.event_type, "object_class": prev_ev.object_class,
                           "camera_id": prev_ev.camera_id, "confidence": prev_ev.confidence})
        add_edge(db, prev_nid, ev_nid, "BEFORE", ts=ev.ts)
        add_edge(db, ev_nid, prev_nid, "AFTER", ts=ev.ts)


def rebuild_graph(db: Session) -> dict:
    """Idempotently populate the memory graph from all stored DB records."""
    for cam in db.execute(select(Camera)).scalars():
        _ensure_camera_node(db, cam.camera_id)
    for z in db.execute(select(Zone)).scalars():
        _ensure_zone_node(db, z.camera_id, z.name)
    for obj in db.execute(select(PhysicalObject)).scalars():
        _ensure_object_node(db, obj)
    for bl in db.execute(select(Baseline)).scalars():
        record_baseline_in_graph(db, bl, list(bl.objects))
    for obs in db.execute(select(Observation).order_by(Observation.ts.asc())).scalars():
        pairs = []
        for item in (obs.objects_json or []):
            oid = item.get("object_id")
            if oid:
                phys = db.get(PhysicalObject, oid)
                if phys:
                    pairs.append((item, phys))
        record_observation_in_graph(db, obs, pairs)
    for ev in db.execute(select(Event).order_by(Event.ts.asc())).scalars():
        phys = None
        if ev.meta and ev.meta.get("object_id"):
            phys = db.get(PhysicalObject, ev.meta["object_id"])
        record_event_in_graph(db, ev, phys)
    db.commit()
    return graph_stats(db)


def graph_stats(db: Session) -> dict:
    nodes = list(db.execute(select(GraphNode)).scalars())
    edges = list(db.execute(select(GraphEdge)).scalars())
    by_type: dict[str, int] = {}
    for n in nodes:
        by_type[n.node_type] = by_type.get(n.node_type, 0) + 1
    by_rel: dict[str, int] = {}
    for e in edges:
        by_rel[e.relation] = by_rel.get(e.relation, 0) + 1
    return {"nodes": len(nodes), "edges": len(edges),
            "node_types": by_type, "relations": by_rel}


def query_graph(db: Session, camera_id: str | None = None,
                object_id: str | None = None,
                relation: str | None = None, limit: int = 200) -> dict:
    edge_q = select(GraphEdge)
    if relation:
        edge_q = edge_q.where(GraphEdge.relation == relation)
    if object_id:
        nid = f"object:{object_id}"
        edge_q = edge_q.where(or_(GraphEdge.src_node_id == nid, GraphEdge.dst_node_id == nid))
    edges = list(db.execute(edge_q.order_by(GraphEdge.edge_id.desc()).limit(limit)).scalars())

    node_ids = {e.src_node_id for e in edges} | {e.dst_node_id for e in edges}
    if object_id:
        node_ids.add(f"object:{object_id}")

    if node_ids:
        nodes = list(db.execute(select(GraphNode).where(GraphNode.node_id.in_(node_ids))).scalars())
    else:
        nodes = list(db.execute(select(GraphNode).limit(limit)).scalars())

    if camera_id:
        keep_ids = set()
        for n in nodes:
            props = n.props or {}
            if n.node_id == f"camera:{camera_id}" or props.get("camera_id") == camera_id or n.node_type == "OBJECT":
                keep_ids.add(n.node_id)
        edges = [e for e in edges if e.src_node_id in keep_ids and e.dst_node_id in keep_ids]
        used = {e.src_node_id for e in edges} | {e.dst_node_id for e in edges}
        nodes = [n for n in nodes if n.node_id in used or n.node_id == f"camera:{camera_id}"]

    return {
        "nodes": [{"node_id": n.node_id, "node_type": n.node_type, "label": n.label,
                   "ref_id": n.ref_id, "ts": n.ts, "props": n.props or {}} for n in nodes],
        "edges": [{"edge_id": e.edge_id, "src": e.src_node_id, "dst": e.dst_node_id,
                   "relation": e.relation, "ts": e.ts, "props": e.props or {}} for e in edges],
        "stats": graph_stats(db),
    }


def object_graph(db: Session, object_id: str) -> dict:
    sub = query_graph(db, object_id=object_id, limit=300)
    obj = db.get(PhysicalObject, object_id)
    timeline = sorted(
        [e for e in sub["edges"] if e.get("ts") is not None],
        key=lambda e: e["ts"],
    )
    return {
        "object_id": object_id,
        "object": {
            "object_id": obj.object_id, "canonical_name": obj.canonical_name,
            "object_class": obj.object_class, "color": obj.color,
            "monitoring_mode": obj.monitoring_mode, "status": obj.status,
            "expected_zone": obj.expected_zone, "last_zone": obj.last_zone,
            "last_seen_ts": obj.last_seen_ts,
        } if obj else None,
        **sub,
        "chronological_edges": timeline,
    }
