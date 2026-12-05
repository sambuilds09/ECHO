"""What-If Physical Intelligence service.

Supports:
1. Crowd scenarios (delegating/preserving analytics.what_if behavior).
2. Hypothetical physical object movement, removal, and zone exits evaluated
   against stored baselines, object protection settings, and monitoring rules.

Every output is strictly labelled SIMULATED — never persisted as an actual
event, alert, or observation.
"""
from __future__ import annotations

import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Baseline, PhysicalObject
from . import analytics
from .query_parser import COLOR_WORDS, SYNONYMS


def _find_matching_object(db: Session, query: str, object_id: str | None = None,
                          camera_id: str | None = None) -> PhysicalObject | None:
    if object_id:
        obj = db.get(PhysicalObject, object_id)
        if obj is not None:
            return obj

    ql = query.lower()
    objs = list(db.execute(select(PhysicalObject)).scalars())
    if camera_id:
        cam_objs = [o for o in objs if o.camera_id == camera_id or o.last_camera_id == camera_id]
        if cam_objs:
            objs = cam_objs

    wanted_colors = [c for c in COLOR_WORDS if re.search(rf"\b{c}\b", ql)]
    wanted_classes: list[str] = []
    for term, classes in SYNONYMS.items():
        if re.search(rf"\b{re.escape(term)}s?\b", ql):
            for c in classes:
                if c not in wanted_classes:
                    wanted_classes.append(c)

    best: PhysicalObject | None = None
    best_score = -1
    for o in objs:
        score = 0
        if o.canonical_name.lower() in ql:
            score += 100
        if o.object_class in wanted_classes or re.search(rf"\b{re.escape(o.object_class)}\b", ql):
            score += 50
        if o.color and o.color.lower() in wanted_colors:
            score += 40
        elif wanted_colors and o.color and o.color.lower() not in wanted_colors:
            score -= 20
        if score > best_score and score > 0:
            best_score = score
            best = o
    return best


def _find_active_baseline(db: Session, camera_id: str | None) -> Baseline | None:
    q = select(Baseline).where(Baseline.is_active.is_(True))
    if camera_id:
        q = q.where(Baseline.camera_id == camera_id)
    return db.execute(q.order_by(Baseline.created_at_ts.desc()).limit(1)).scalars().first()


def simulate_physical_scenario(
    db: Session,
    action: str,
    object_id: str | None = None,
    object_query: str = "",
    camera_id: str | None = None,
    target_zone: str | None = None,
    duration_absent_s: float | None = None,
    frames_absent: int | None = None,
) -> dict:
    """Simulate hypothetical 'remove', 'move', or 'zone_exit' without mutating DB."""
    action = action.lower().strip()
    if action not in ("remove", "move", "zone_exit"):
        return {
            "provenance": "SIMULATED",
            "is_simulation": True,
            "understood": False,
            "answer": "SIMULATION — unsupported physical action. Supported: remove, move, zone_exit.",
        }

    obj = _find_matching_object(db, object_query, object_id=object_id, camera_id=camera_id)
    if obj is None:
        return {
            "provenance": "SIMULATED",
            "is_simulation": True,
            "understood": False,
            "action": action,
            "answer": (
                "SIMULATION — no matching stored object found in Physical World Memory "
                "to simulate against. Learn a setup or ingest observations first."
            ),
        }

    cam_id = camera_id or obj.last_camera_id or obj.camera_id
    baseline = _find_active_baseline(db, cam_id)
    in_baseline = None
    if baseline:
        in_baseline = next(
            (bo for bo in baseline.objects
             if bo.object_id == obj.object_id
             or (bo.object_class == obj.object_class and (not obj.color or bo.color == obj.color))),
            None,
        )

    expected_outcomes: list[str] = []
    potential_alerts: list[dict] = []
    mode = obj.monitoring_mode
    exp_zone = obj.expected_zone or (in_baseline.expected_zone if in_baseline else None)
    cur_zone = obj.last_zone or exp_zone

    if in_baseline:
        if action == "remove":
            expected_outcomes.append(
                f"Baseline '{baseline.name}' drift: '{in_baseline.label}' would be flagged as DISAPPEARED."
            )
        elif action == "move":
            dest = target_zone or "a new position"
            expected_outcomes.append(
                f"Baseline '{baseline.name}' drift: '{in_baseline.label}' would be flagged as MOVED "
                f"(from {cur_zone or 'initial position'} to {dest})."
            )
        elif action == "zone_exit":
            dest = target_zone or "outside expected zone"
            expected_outcomes.append(
                f"Baseline '{baseline.name}' drift: '{in_baseline.label}' would be flagged as MOVED / ZONE_CHANGED ({dest})."
            )
    else:
        expected_outcomes.append(
            f"No active baseline expectation found for '{obj.canonical_name}' on camera '{cam_id}'."
        )

    # Evaluate against protection rules
    if mode == "IGNORE":
        expected_outcomes.append(
            f"Monitoring mode is IGNORE: ECHO will not track protection state or emit alerts for '{obj.canonical_name}'."
        )
    elif mode == "TRACK_ONLY":
        expected_outcomes.append(
            f"Monitoring mode is TRACK_ONLY: ECHO would record the position/observation change in the Memory Graph "
            f"and Timeline without generating a protection alert."
        )
    else:  # PROTECTED
        if action == "remove":
            dur = duration_absent_s if duration_absent_s is not None else obj.missing_confirm_s
            frm = frames_absent if frames_absent is not None else obj.min_frames_confirm
            meets_time = dur >= obj.missing_confirm_s
            meets_frames = frm >= obj.min_frames_confirm
            if meets_time and meets_frames:
                expected_outcomes.append(
                    f"Protection rule (PROTECTED): after {frm} consecutive missing frames and {dur:.1f}s "
                    f"(thresholds: {obj.min_frames_confirm} frames, {obj.missing_confirm_s:.1f}s), "
                    f"status would transition to MISSING."
                )
                potential_alerts.append({
                    "alert_type": "OBJECT_MISSING",
                    "severity": "ATTENTION",
                    "would_trigger": True,
                    "reason": (
                        f"SIMULATED ALERT: Protected object '{obj.canonical_name}' not detected "
                        f"for {dur:.1f}s across {frm} checks (cooldown: {obj.cooldown_s:.0f}s)."
                    ),
                })
            else:
                expected_outcomes.append(
                    f"Protection rule (PROTECTED): status would enter MISSING_PENDING only — "
                    f"confirmation requires >= {obj.min_frames_confirm} frames and >= {obj.missing_confirm_s:.1f}s "
                    f"(simulated: {frm} frames, {dur:.1f}s)."
                )
                potential_alerts.append({
                    "alert_type": "OBJECT_MISSING",
                    "severity": "INFO",
                    "would_trigger": False,
                    "reason": "Below multi-frame or confirmation period threshold; suppressed until confirmed.",
                })
        elif action in ("move", "zone_exit"):
            dest = target_zone or ("outside" if action == "zone_exit" else cur_zone)
            leaves_expected = bool(exp_zone and dest and dest != exp_zone)
            frm = frames_absent if frames_absent is not None else obj.min_frames_confirm
            if leaves_expected or action == "zone_exit":
                if frm >= obj.min_frames_confirm:
                    expected_outcomes.append(
                        f"Protection rule (PROTECTED): leaving expected zone '{exp_zone}' to '{dest}' "
                        f"for {frm} frames would confirm a ZONE_EXIT."
                    )
                    potential_alerts.append({
                        "alert_type": "ZONE_EXIT",
                        "severity": "ATTENTION",
                        "would_trigger": True,
                        "reason": (
                            f"SIMULATED ALERT: Protected object '{obj.canonical_name}' exited "
                            f"expected zone '{exp_zone}' toward '{dest}'."
                        ),
                    })
                else:
                    expected_outcomes.append(
                        f"Protection rule (PROTECTED): zone exit pending ({frm} < {obj.min_frames_confirm} frames)."
                    )
                    potential_alerts.append({
                        "alert_type": "ZONE_EXIT",
                        "severity": "INFO",
                        "would_trigger": False,
                        "reason": "Below multi-frame confirmation count.",
                    })
            else:
                expected_outcomes.append(
                    f"Protection rule (PROTECTED): movement within expected zone '{exp_zone or 'any'}' "
                    f"would update position in Memory Graph without triggering a ZONE_EXIT alert."
                )

    summary = (
        f"SIMULATION (hypothetical — not an actual event or prediction) for '{obj.canonical_name}' "
        f"(mode: {mode}, expected zone: {exp_zone or 'unset'}): "
        + " ".join(expected_outcomes)
    )
    return {
        "provenance": "SIMULATED",
        "is_simulation": True,
        "understood": True,
        "scenario_type": "physical_object",
        "action": action,
        "object": {
            "object_id": obj.object_id,
            "canonical_name": obj.canonical_name,
            "object_class": obj.object_class,
            "color": obj.color,
            "monitoring_mode": mode,
            "expected_zone": exp_zone,
            "current_zone": cur_zone,
            "current_status": obj.status,
            "missing_confirm_s": obj.missing_confirm_s,
            "min_frames_confirm": obj.min_frames_confirm,
            "cooldown_s": obj.cooldown_s,
        },
        "baseline": {
            "baseline_id": baseline.baseline_id,
            "name": baseline.name,
            "object_in_baseline": in_baseline is not None,
        } if baseline else None,
        "expected_outcomes": expected_outcomes,
        "potential_alerts": potential_alerts,
        "answer": summary,
    }


def what_if(db: Session, query: str, camera_id: str | None = None) -> dict:
    """Unified NL What-If entry point: physical object scenarios + crowd scenarios."""
    ql = query.lower()

    # Check physical object/zone scenario intents first
    if re.search(r"\b(remov|take|pick(?:ed)? up|miss|disappear|delet|absent)", ql):
        obj = _find_matching_object(db, query, camera_id=camera_id)
        if obj is not None:
            return simulate_physical_scenario(db, action="remove", object_id=obj.object_id,
                                              object_query=query, camera_id=camera_id)

    if re.search(r"\b(exit|leav|left the zone|outside|out of)", ql):
        obj = _find_matching_object(db, query, camera_id=camera_id)
        if obj is not None:
            tz_m = re.search(r"\bto\s+(?:the\s+)?([a-z0-9_ ]+)$", ql)
            tz = tz_m.group(1).strip() if tz_m else None
            return simulate_physical_scenario(db, action="zone_exit", object_id=obj.object_id,
                                              object_query=query, camera_id=camera_id,
                                              target_zone=tz)

    if re.search(r"\b(move|relocat|shift|place)", ql):
        obj = _find_matching_object(db, query, camera_id=camera_id)
        if obj is not None:
            tz_m = re.search(r"\bto\s+(?:the\s+)?([a-z0-9_ ]+?)(?:\?|$)", ql)
            tz = tz_m.group(1).strip() if tz_m else None
            return simulate_physical_scenario(db, action="move", object_id=obj.object_id,
                                              object_query=query, camera_id=camera_id,
                                              target_zone=tz)

    # Fall back to crowd arithmetic simulations (preserves all existing tests)
    res = analytics.what_if(db, query, camera_id)
    res["is_simulation"] = True
    return res
