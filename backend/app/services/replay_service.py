"""Reality Replay service.

Compares stored observations across selected time periods (or explicit
observation pairs), identifies objects that appeared, disappeared, moved, or
remained unchanged, attaches before/after snapshots, timestamps, and
confidences, and returns a chronological event & observation timeline.
"""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Camera, Event, Observation, ProtectionAlert
from .memory_service import MOVE_THRESHOLD_PX, diff_object_lists, observation_dict


def replay_timeline(
    db: Session,
    camera_id: str | None = None,
    from_ts: float | None = None,
    to_ts: float | None = None,
    limit: int = 200,
) -> dict:
    """Chronological history combining stored Observations, Events, and ProtectionAlerts."""
    cams = {c.camera_id: c.name for c in db.execute(select(Camera)).scalars()}
    items: list[dict] = []

    q_obs = select(Observation)
    if camera_id:
        q_obs = q_obs.where(Observation.camera_id == camera_id)
    if from_ts is not None:
        q_obs = q_obs.where(Observation.ts >= from_ts)
    if to_ts is not None:
        q_obs = q_obs.where(Observation.ts <= to_ts)
    for obs in db.execute(q_obs.order_by(Observation.ts.asc()).limit(limit)).scalars():
        objs = obs.objects_json or []
        items.append({
            "kind": "observation",
            "id": obs.observation_id,
            "ts": obs.ts,
            "camera_id": obs.camera_id,
            "camera_name": cams.get(obs.camera_id, obs.camera_id),
            "zone": obs.zone_name,
            "source": obs.source,
            "summary": f"{len(objs)} object(s) observed: " + ", ".join(
                f"{o.get('label', o.get('object_class'))} ({o.get('confidence', '?')})"
                for o in objs
            ) if objs else "0 objects observed in frame",
            "snapshot_url": f"/snapshots/{obs.snapshot_path}" if obs.snapshot_path else None,
            "objects": objs,
        })

    q_ev = select(Event)
    if camera_id:
        q_ev = q_ev.where(Event.camera_id == camera_id)
    if from_ts is not None:
        q_ev = q_ev.where(Event.ts >= from_ts)
    if to_ts is not None:
        q_ev = q_ev.where(Event.ts <= to_ts)
    for ev in db.execute(q_ev.order_by(Event.ts.asc()).limit(limit)).scalars():
        snap = None
        if ev.evidence:
            frame = next((e for e in ev.evidence if e.kind == "frame"), ev.evidence[0])
            snap = f"/evidence/{frame.file_path}"
        elif ev.meta and ev.meta.get("snapshot_url"):
            snap = ev.meta["snapshot_url"]
        items.append({
            "kind": "event",
            "id": ev.event_id,
            "event_type": ev.event_type,
            "object_class": ev.object_class,
            "ts": ev.ts,
            "camera_id": ev.camera_id,
            "camera_name": cams.get(ev.camera_id, ev.camera_id),
            "zone": ev.zone,
            "confidence": ev.confidence,
            "summary": ev.description,
            "snapshot_url": snap,
        })

    q_alt = select(ProtectionAlert)
    if camera_id:
        q_alt = q_alt.where(ProtectionAlert.camera_id == camera_id)
    if from_ts is not None:
        q_alt = q_alt.where(ProtectionAlert.ts >= from_ts)
    if to_ts is not None:
        q_alt = q_alt.where(ProtectionAlert.ts <= to_ts)
    for al in db.execute(q_alt.order_by(ProtectionAlert.ts.asc()).limit(limit)).scalars():
        items.append({
            "kind": "alert",
            "id": al.alert_id,
            "alert_type": al.alert_type,
            "status": al.status,
            "ts": al.ts,
            "camera_id": al.camera_id,
            "camera_name": cams.get(al.camera_id, al.camera_id),
            "zone": al.zone,
            "confidence": al.confidence,
            "summary": al.message,
            "snapshot_url": f"/snapshots/{al.evidence_snapshot}" if al.evidence_snapshot else None,
        })

    items.sort(key=lambda x: x["ts"])
    return {
        "provenance": "OBSERVED",
        "camera_id": camera_id,
        "from_ts": from_ts,
        "to_ts": to_ts,
        "total": len(items),
        "timeline": items,
    }


def _pick_obs_for_period(db: Session, camera_id: str | None,
                         t0: float, t1: float, pick: str = "first") -> Observation | None:
    q = select(Observation).where(Observation.ts >= t0, Observation.ts <= t1)
    if camera_id:
        q = q.where(Observation.camera_id == camera_id)
    q = q.order_by(Observation.ts.asc() if pick == "first" else Observation.ts.desc())
    return db.execute(q.limit(1)).scalars().first()


def replay_diff(
    db: Session,
    camera_id: str | None = None,
    obs_a_id: str | None = None,
    obs_b_id: str | None = None,
    period_a: tuple[float, float] | None = None,
    period_b: tuple[float, float] | None = None,
    from_ts: float | None = None,
    to_ts: float | None = None,
    move_threshold_px: float = MOVE_THRESHOLD_PX,
) -> dict:
    """Compare before/after scene state across two observations or two time periods."""
    obs_a: Observation | None = None
    obs_b: Observation | None = None

    if obs_a_id and obs_b_id:
        obs_a = db.get(Observation, obs_a_id)
        obs_b = db.get(Observation, obs_b_id)
    elif period_a and period_b:
        obs_a = _pick_obs_for_period(db, camera_id, period_a[0], period_a[1], "last")
        if obs_a is None:
            obs_a = _pick_obs_for_period(db, camera_id, period_a[0], period_a[1], "first")
        obs_b = _pick_obs_for_period(db, camera_id, period_b[0], period_b[1], "last")
    else:
        q = select(Observation)
        if camera_id:
            q = q.where(Observation.camera_id == camera_id)
        if from_ts is not None:
            q = q.where(Observation.ts >= from_ts)
        if to_ts is not None:
            q = q.where(Observation.ts <= to_ts)
        all_obs = list(db.execute(q.order_by(Observation.ts.asc())).scalars())
        if len(all_obs) >= 2:
            obs_a, obs_b = all_obs[0], all_obs[-1]

    t_lo = from_ts if from_ts is not None else (period_a[0] if period_a else (obs_a.ts if obs_a else None))
    t_hi = to_ts if to_ts is not None else (period_b[1] if period_b else (obs_b.ts if obs_b else None))
    tl = replay_timeline(db, camera_id=camera_id, from_ts=t_lo, to_ts=t_hi)

    if obs_a is None or obs_b is None:
        return {
            "provenance": "OBSERVED",
            "sufficient_evidence": False,
            "reason": "Fewer than two stored observation snapshots found for the selected scope/periods.",
            "before": observation_dict(obs_a) if obs_a else None,
            "after": observation_dict(obs_b) if obs_b else None,
            "unchanged": [],
            "moved": [],
            "disappeared": [],
            "appeared": [],
            "counts": {"unchanged": 0, "moved": 0, "disappeared": 0, "appeared": 0},
            "summary": "Insufficient observation snapshots in the selected range to perform visual diff.",
            "timeline": tl["timeline"],
        }

    before_meta = {
        "kind": "observation",
        "observation_id": obs_a.observation_id,
        "camera_id": obs_a.camera_id,
        "zone_name": obs_a.zone_name,
        "ts": obs_a.ts,
        "snapshot_url": f"/snapshots/{obs_a.snapshot_path}" if obs_a.snapshot_path else None,
    }
    after_meta = {
        "kind": "observation",
        "observation_id": obs_b.observation_id,
        "camera_id": obs_b.camera_id,
        "zone_name": obs_b.zone_name,
        "ts": obs_b.ts,
        "snapshot_url": f"/snapshots/{obs_b.snapshot_path}" if obs_b.snapshot_path else None,
    }
    diff = diff_object_lists(
        list(obs_a.objects_json or []),
        list(obs_b.objects_json or []),
        before_meta,
        after_meta,
        move_threshold_px=move_threshold_px,
    )
    return {
        "sufficient_evidence": True,
        "before_observation": observation_dict(obs_a),
        "after_observation": observation_dict(obs_b),
        **diff,
        "timeline": tl["timeline"],
    }
