"""Hybrid search: strict SQL arm + loose vector arm + stored Observations ->
RRF fusion -> intent-aware ranking -> evidence attach -> grounded answer."""
from __future__ import annotations

import math
import re
import time
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Baseline, Camera, Event, Observation, PhysicalObject, VideoRecording, Zone
from . import analytics, memory_service, person_tracking_service, replay_service, whatif_service
from .embedder import get_embedder
from .query_parser import ParsedQuery, parse
from .vector_store import get_vector_store

RRF_K = 60
IST = timezone(timedelta(hours=5, minutes=30))


def _fmt_dt(ts: float) -> str:
    if ts < 86_400_000:
        return f"+{ts:.1f}s into video"
    dt = datetime.fromtimestamp(ts, IST)
    hour12 = dt.hour % 12 or 12
    ampm = "AM" if dt.hour < 12 else "PM"
    return f"{hour12}:{dt.minute:02d} {ampm} on {dt.strftime('%A, %B')} {dt.day}"


def _known_zones(db: Session) -> list[str]:
    names: set[str] = set()
    for z in db.execute(select(Zone.name)).scalars():
        if z:
            names.add(z)
    for z in db.execute(select(Baseline.zone_name)).scalars():
        if z:
            names.add(z)
    for z in db.execute(select(Observation.zone_name)).scalars():
        if z:
            names.add(z)
    return sorted(names)


def _known_object_classes(db: Session, recording_id: str | None = None) -> list[str]:
    classes: set[str] = set()
    if recording_id is None:
        for c in db.execute(select(PhysicalObject.object_class)).scalars():
            if c:
                classes.add(c.lower().strip())
        for c in db.execute(select(Event.object_class)).scalars():
            if c:
                classes.add(c.lower().strip())
    q_obs = select(Observation.objects_json)
    if recording_id is not None:
        q_obs = q_obs.where(Observation.recording_id == recording_id)
    for objs in db.execute(q_obs).scalars():
        for item in (objs or []):
            c = (item.get("object_class") or "").lower().strip()
            if c:
                classes.add(c)
    return sorted(classes)


def _sql_arm(db: Session, p: ParsedQuery, limit=20) -> list[Event]:
    q = select(Event)
    if p.event_types:
        q = q.where(Event.event_type.in_(p.event_types))
    if p.mapped_classes:
        q = q.where(Event.object_class.in_(p.mapped_classes))
    if p.camera_ids:
        q = q.where(Event.camera_id.in_(p.camera_ids))
    if p.zones:
        q = q.where(Event.zone.in_(p.zones))
    if p.time_range:
        q = q.where(Event.ts >= p.time_range[0], Event.ts <= p.time_range[1])
    q = q.order_by(Event.ts.desc()).limit(limit)
    return list(db.execute(q).scalars())


def _vector_arm(p: ParsedQuery, limit=20) -> list[dict]:
    vec = get_embedder().encode(p.semantic_text)
    return get_vector_store().search(
        vec, limit=limit,
        event_types=p.event_types, camera_ids=p.camera_ids, ts_range=p.time_range)


def _observation_candidates(db: Session, p: ParsedQuery, cam_map: dict,
                            limit: int = 20,
                            recording_id: str | None = None) -> list[dict]:
    """Retrieve matching object sightings directly from stored Observations."""
    if p.intent in ("crowd_query", "what_if", "compare_query", "track_query"):
        return []
    q = select(Observation)
    if recording_id is not None:
        q = q.where(Observation.recording_id == recording_id)
    elif p.camera_ids:
        q = q.where(Observation.camera_id.in_(p.camera_ids))
    if p.relative_time_range:
        lo = p.relative_time_range[0]
        hi = p.relative_time_range[1]
        if lo is not None:
            q = q.where(Observation.video_offset_s >= lo)
        if hi is not None:
            q = q.where(Observation.video_offset_s <= hi)
    elif p.time_range:
        q = q.where(Observation.ts >= p.time_range[0], Observation.ts <= p.time_range[1])
    obs_list = list(db.execute(q.order_by(Observation.ts.desc()).limit(100)).scalars())

    wanted = set(p.mapped_classes) | set(p.object_terms)
    hits: list[dict] = []
    for obs in obs_list:
        for item in (obs.objects_json or []):
            cls = (item.get("object_class") or "").lower()
            color = (item.get("color") or "").lower()
            zone = item.get("zone") or obs.zone_name
            if wanted and cls not in wanted:
                continue
            if p.zones and zone not in p.zones:
                continue
            if p.colors and color and not any(c in color for c in p.colors):
                pass
            label = item.get("label") or (f"{color} {cls}".strip() if color else cls)
            cam_name = cam_map.get(obs.camera_id, obs.camera_id)
            zone_s = f" in zone '{zone}'" if zone else ""
            conf = item.get("confidence")
            offset_s = f" ({obs.video_offset_s:.1f}s into video)" if obs.video_offset_s is not None else ""
            desc = (f"{label.capitalize()} was observed on {cam_name} (camera {obs.camera_id})"
                    f"{zone_s} at {_fmt_dt(obs.ts)}{offset_s}"
                    + (f" (confidence {conf:.2f})." if conf is not None else "."))
            ev_list = []
            if obs.recording_id and obs.video_offset_s is not None:
                ev_list.append({
                    "kind": "frame",
                    "mime": "image/jpeg",
                    "url": f"/api/recordings/{obs.recording_id}/frame?t={obs.video_offset_s}",
                })
            elif obs.snapshot_path:
                ev_list.append({
                    "kind": "frame",
                    "mime": "image/jpeg",
                    "url": f"/snapshots/{obs.snapshot_path}",
                })
            hits.append({
                "kind": "observation",
                "event_id": obs.observation_id,
                "observation_id": obs.observation_id,
                "recording_id": obs.recording_id,
                "video_offset_s": obs.video_offset_s,
                "object_id": item.get("object_id"),
                "event_type": "observation_detected",
                "object_class": cls,
                "color": color or None,
                "label": label,
                "description": desc,
                "ts": obs.ts,
                "camera": {"id": obs.camera_id, "name": cam_name},
                "zone": zone,
                "position_hint": f"zone '{zone}'" if zone else (
                    f"video offset {obs.video_offset_s:.1f}s" if obs.video_offset_s is not None else None
                ),
                "confidence": conf,
                "attributes": {"dominant_color": color} if color else {},
                "evidence": ev_list,
            })
            if len(hits) >= limit:
                return hits
    return hits


def _fuse_and_rank(p: ParsedQuery, sql_events: list[Event], vec_hits: list[dict],
                   now: float) -> list[tuple[str, float, dict]]:
    scores: dict[str, float] = {}
    debug: dict[str, dict] = {}
    for rank, ev in enumerate(sql_events):
        scores[ev.event_id] = scores.get(ev.event_id, 0) + 1 / (RRF_K + rank + 1)
        debug.setdefault(ev.event_id, {})["sql_rank"] = rank + 1
    for rank, hit in enumerate(vec_hits):
        eid = hit["event_id"]
        scores[eid] = scores.get(eid, 0) + 1 / (RRF_K + rank + 1)
        d = debug.setdefault(eid, {})
        d["vec_rank"] = rank + 1
        d["cosine"] = round(hit.get("score", 0), 3)

    ranked = []
    for eid, s in scores.items():
        meta = debug[eid]
        boost = 1.0
        hit_ts = next((h["ts"] for h in vec_hits if h["event_id"] == eid), None)
        ev = next((e for e in sql_events if e.event_id == eid), None)
        ts = ev.ts if ev else hit_ts
        etype = ev.event_type if ev else next(
            (h["event_type"] for h in vec_hits if h["event_id"] == eid), None)
        conf = ev.confidence if ev else 0.7
        obj_cls = ev.object_class if ev else next(
            (h.get("object_class") for h in vec_hits if h["event_id"] == eid), None)
        if obj_cls and obj_cls in p.object_terms:
            boost *= 2.0
            meta["exact_class_match"] = True
        if p.colors and ev is not None:
            stored = ((ev.attributes or {}).get("dominant_color") or "").lower()
            if stored and any(c in stored for c in p.colors):
                boost *= 1.8
                meta["color_match"] = True
        meta["ts"] = ts
        meta["object_class"] = obj_cls
        if p.intent in ("locate_last", "temporal_lookup"):
            if ts:
                boost *= math.exp(-max(0.0, (now - ts) / 3600) / 72)
            if etype == "object_last_seen":
                boost *= 1.5
        if p.intent == "crowd_query" and etype == "crowd_formed":
            boost *= 1.5
        boost *= (0.5 + 0.5 * (conf or 0.7))
        ranked.append((eid, s * boost, meta))
    ranked.sort(key=lambda r: -r[1])

    if p.intent in ("locate_last", "temporal_lookup") and (p.object_terms or p.mapped_classes):
        wanted = set(p.object_terms) | set(p.mapped_classes)
        exact = [r for r in ranked if r[2].get("object_class") in set(p.object_terms)]
        pool = exact if exact else [r for r in ranked
                                    if r[2].get("object_class") in wanted]
        rest = [r for r in ranked if r not in pool]
        pool.sort(key=lambda r: -(r[2].get("ts") or 0))
        ranked = pool + rest
    return ranked


def _answer_sentence(p: ParsedQuery, top_item: dict | None) -> str:
    if top_item is None:
        scope = f" {p.time_label}" if p.time_label else ""
        obj = f" about '{p.object_terms[0]}'" if p.object_terms else ""
        return (f"No matching event or observation{obj}{scope} was found in ECHO's memory. "
                f"ECHO only reports what its cameras actually observed.")
    return top_item["description"] + (
        f" (This may be the '{p.object_terms[0]}' you asked about — detected as "
        f"'{top_item['object_class']}'.)"
        if p.object_terms and top_item.get("object_class")
        and p.object_terms[0] != top_item["object_class"]
        and top_item["object_class"] not in ("book", "laptop")
        else "")


def _handle_compare_query(db: Session, query: str, p: ParsedQuery, t0: float,
                          now: float, cameras: list[dict]) -> dict:
    cam = p.camera_ids[0] if p.camera_ids else None
    cam_map = {c["camera_id"]: c["name"] for c in cameras}

    # If there is an active baseline matching the queried zone/camera (and no explicit
    # period comparison keywords like "morning", "yesterday", "am/pm"), prefer
    # comparing the latest observation against the active baseline.
    explicit_time_cmp = any(k in query.lower() for k in ("morning", "yesterday", "am", "pm", "hour"))
    bl = None
    if not explicit_time_cmp:
        q_bl = select(Baseline).where(Baseline.is_active.is_(True))
        if cam:
            q_bl = q_bl.where(Baseline.camera_id == cam)
        if p.zones:
            q_bl = q_bl.where(Baseline.zone_name.in_(p.zones))
        bl = db.execute(q_bl.order_by(Baseline.created_at_ts.desc()).limit(1)).scalars().first()

    if bl is not None:
        try:
            bdiff = memory_service.compare_with_baseline(db, bl.baseline_id)
            obs_info = bdiff["observation"]
            obs_id = obs_info["observation_id"]
            cam_id = obs_info["camera_id"]
            cam_name = cam_map.get(cam_id, cam_id)
            snap_url = obs_info.get("snapshot_url")
            evidence = [{"kind": "frame", "mime": "image/jpeg", "url": snap_url}] if snap_url else []
            if bdiff["before"].get("snapshot_url"):
                evidence.append({"kind": "frame_last", "mime": "image/jpeg",
                                 "url": bdiff["before"]["snapshot_url"]})
            res_card = {
                "provenance": "OBSERVED",
                "match_confidence": 1.0,
                "attribute_note": None,
                "event_id": obs_id,
                "event_type": "baseline_comparison",
                "object_class": None,
                "description": f"Comparison vs baseline '{bl.name}': {bdiff['summary']}",
                "ts": obs_info["ts"],
                "camera": {"id": cam_id, "name": cam_name},
                "zone": bl.zone_name or obs_info.get("zone_name"),
                "position_hint": bl.zone_name or obs_info.get("zone_name"),
                "confidence": 1.0,
                "score": 1.0,
                "match_debug": {"baseline_id": bl.baseline_id, "observation_id": obs_id},
                "evidence": evidence,
            }
            return {
                "query": query,
                "parsed": p.dict(),
                "answer": f"Observed changes vs baseline '{bl.name}' ({_fmt_dt(obs_info['ts'])}): {bdiff['summary']}",
                "provenance": "OBSERVED",
                "confidence": 1.0,
                "grounded_on": [obs_id, bl.baseline_id],
                "results": [res_card],
                "baseline_diff": bdiff,
                "latency_ms": int((time.time() - t0) * 1000),
                "memory_size": get_vector_store().count(),
            }
        except ValueError:
            pass

    # If >= 2 observations exist and not an explicit event-window compare, use replay_diff
    if not explicit_time_cmp:
        rdiff = replay_service.replay_diff(db, camera_id=cam)
        if rdiff.get("sufficient_evidence"):
            after_obs = rdiff["after_observation"]
            before_obs = rdiff["before_observation"]
            snap_url = after_obs.get("snapshot_url")
            evidence = [{"kind": "frame", "mime": "image/jpeg", "url": snap_url}] if snap_url else []
            if before_obs.get("snapshot_url"):
                evidence.append({"kind": "frame_last", "mime": "image/jpeg",
                                 "url": before_obs["snapshot_url"]})
            res_card = {
                "provenance": "OBSERVED",
                "match_confidence": 1.0,
                "attribute_note": None,
                "event_id": after_obs["observation_id"],
                "event_type": "replay_comparison",
                "object_class": None,
                "description": rdiff["summary"],
                "ts": after_obs["ts"],
                "camera": {"id": after_obs["camera_id"],
                           "name": cam_map.get(after_obs["camera_id"], after_obs["camera_id"])},
                "zone": after_obs.get("zone_name"),
                "position_hint": after_obs.get("zone_name"),
                "confidence": 1.0,
                "score": 1.0,
                "match_debug": {"before_obs": before_obs["observation_id"],
                                "after_obs": after_obs["observation_id"]},
                "evidence": evidence,
            }
            return {
                "query": query,
                "parsed": p.dict(),
                "answer": f"Observed changes across stored observations: {rdiff['summary']}",
                "provenance": "OBSERVED",
                "confidence": 1.0,
                "grounded_on": [after_obs["observation_id"], before_obs["observation_id"]],
                "results": [res_card],
                "replay_diff": rdiff,
                "latency_ms": int((time.time() - t0) * 1000),
                "memory_size": get_vector_store().count(),
            }

    period_a, period_b = analytics.parse_compare_periods(query, now)
    cmp_ = analytics.compare(db, period_a, period_b, cam)
    if cmp_["before"]["total_events"] == 0 and cmp_["now"]["total_events"] == 0:
        return {
            "query": query,
            "parsed": p.dict(),
            "answer": ("Insufficient stored evidence to determine what changed: "
                       "no matching baselines, observations, or events were found."),
            "provenance": None,
            "confidence": None,
            "grounded_on": [],
            "results": [],
            "comparison": cmp_,
            "latency_ms": int((time.time() - t0) * 1000),
            "memory_size": get_vector_store().count(),
        }

    return {
        "query": query,
        "parsed": p.dict(),
        "answer": "COMPARISON (observed events only) — " + cmp_["summary"],
        "provenance": "OBSERVED",
        "confidence": None,
        "grounded_on": [],
        "results": [],
        "comparison": cmp_,
        "latency_ms": int((time.time() - t0) * 1000),
        "memory_size": get_vector_store().count(),
    }


def _video_summary_query(db: Session, query: str, p: ParsedQuery,
                         recording_id: str, cam_map: dict, t0: float) -> dict | None:
    """Handle video-wide questions ('What objects appeared in this video?',
    'Show the relevant video frame.') strictly from stored observations."""
    ql = query.lower().strip()
    asks_objects = bool(re.search(r"\bwhat objects\b|\bobjects appeared\b|\bobjects detected\b|\blist objects\b", ql))
    asks_frame = bool(re.search(r"\brelevant (?:video )?frame\b|\bshow (?:the )?(?:video )?frame\b", ql))
    if not asks_objects and not asks_frame:
        return None

    rec = db.get(VideoRecording, recording_id)
    obs_list = list(db.execute(
        select(Observation).where(Observation.recording_id == recording_id)
        .order_by(Observation.ts.asc())
    ).scalars())
    if not obs_list:
        msg = (
            f"No processed object observations were found for video {recording_id}. "
            + ("Process the video first." if rec and rec.processing_status != "completed"
               else "ECHO only reports what the video actually contained.")
        )
        return {
            "query": query, "parsed": p.dict(), "answer": msg,
            "provenance": None, "confidence": None, "grounded_on": [],
            "results": [], "latency_ms": int((time.time() - t0) * 1000),
            "memory_size": get_vector_store().count(),
        }

    if asks_frame and p.mapped_classes:
        return None  # Let normal object search return the matching object's frame

    class_stats: dict[str, dict] = {}
    results: list[dict] = []
    for obs in obs_list:
        cam_name = cam_map.get(obs.camera_id, obs.camera_id)
        for item in (obs.objects_json or []):
            cls = (item.get("object_class") or "").lower().strip()
            if not cls:
                continue
            conf = float(item.get("confidence") or 0.0)
            st = class_stats.setdefault(cls, {
                "count": 0, "first_ts": obs.ts, "last_ts": obs.ts,
                "best_conf": conf, "best_obs": obs,
            })
            st["count"] += 1
            st["last_ts"] = max(st["last_ts"], obs.ts)
            if conf >= st["best_conf"]:
                st["best_conf"] = conf
                st["best_obs"] = obs

    if asks_objects:
        if not class_stats:
            return {
                "query": query, "parsed": p.dict(),
                "answer": f"No objects were detected in stored observations for video {recording_id}.",
                "provenance": None, "confidence": None, "grounded_on": [],
                "results": [], "latency_ms": int((time.time() - t0) * 1000),
                "memory_size": get_vector_store().count(),
            }
        parts = [
            f"{cls} ({info['count']} frame(s), max conf {info['best_conf']:.2f})"
            for cls, info in sorted(class_stats.items(), key=lambda kv: -kv[1]["count"])
        ]
        for cls, info in sorted(class_stats.items(), key=lambda kv: -kv[1]["best_conf"]):
            obs = info["best_obs"]
            cam_name = cam_map.get(obs.camera_id, obs.camera_id)
            ev = []
            if obs.video_offset_s is not None:
                ev.append({"kind": "frame", "mime": "image/jpeg",
                           "url": f"/api/recordings/{recording_id}/frame?t={obs.video_offset_s}"})
            elif obs.snapshot_path:
                ev.append({"kind": "frame", "mime": "image/jpeg",
                           "url": f"/snapshots/{obs.snapshot_path}"})
            results.append({
                "provenance": "OBSERVED",
                "match_confidence": round(info["best_conf"], 3),
                "attribute_note": None,
                "event_id": obs.observation_id,
                "observation_id": obs.observation_id,
                "recording_id": recording_id,
                "video_offset_s": obs.video_offset_s,
                "event_type": "observation_detected",
                "object_class": cls,
                "description": (
                    f"{cls.capitalize()} appeared in {cam_name} across {info['count']} observation(s) "
                    f"({_fmt_dt(info['first_ts'])} -> {_fmt_dt(info['last_ts'])}, best conf {info['best_conf']:.2f})."
                ),
                "ts": info["best_obs"].ts,
                "camera": {"id": obs.camera_id, "name": cam_name},
                "zone": obs.zone_name,
                "position_hint": f"video offset {obs.video_offset_s:.1f}s" if obs.video_offset_s is not None else None,
                "confidence": round(info["best_conf"], 3),
                "score": round(info["best_conf"], 3),
                "match_debug": {"source": "imported_video_summary", "count": info["count"]},
                "evidence": ev,
            })
        return {
            "query": query, "parsed": p.dict(),
            "answer": f"Objects observed in video {recording_id}: " + ", ".join(parts) + ".",
            "provenance": "OBSERVED",
            "confidence": results[0]["confidence"],
            "grounded_on": [r["event_id"] for r in results],
            "results": results,
            "latency_ms": int((time.time() - t0) * 1000),
            "memory_size": get_vector_store().count(),
        }

    # asks_frame without specific class -> show frame with richest detections
    best_obs = max(obs_list, key=lambda o: len(o.objects_json or []))
    cam_name = cam_map.get(best_obs.camera_id, best_obs.camera_id)
    ev = []
    if best_obs.video_offset_s is not None:
        ev.append({"kind": "frame", "mime": "image/jpeg",
                   "url": f"/api/recordings/{recording_id}/frame?t={best_obs.video_offset_s}"})
    elif best_obs.snapshot_path:
        ev.append({"kind": "frame", "mime": "image/jpeg",
                   "url": f"/snapshots/{best_obs.snapshot_path}"})
    objs_lbl = ", ".join((o.get("label") or o.get("object_class") or "object") for o in (best_obs.objects_json or []))
    return {
        "query": query, "parsed": p.dict(),
        "answer": f"Relevant video frame from {recording_id} at {_fmt_dt(best_obs.ts)} showing: {objs_lbl or 'observed scene'}.",
        "provenance": "OBSERVED",
        "confidence": 0.9,
        "grounded_on": [best_obs.observation_id],
        "results": [{
            "provenance": "OBSERVED", "match_confidence": 0.9, "attribute_note": None,
            "event_id": best_obs.observation_id, "observation_id": best_obs.observation_id,
            "recording_id": recording_id, "video_offset_s": best_obs.video_offset_s,
            "event_type": "observation_detected",
            "object_class": (best_obs.objects_json[0].get("object_class") if best_obs.objects_json else None),
            "description": f"Frame @ {_fmt_dt(best_obs.ts)}: {objs_lbl}",
            "ts": best_obs.ts,
            "camera": {"id": best_obs.camera_id, "name": cam_name},
            "zone": best_obs.zone_name,
            "position_hint": f"video offset {best_obs.video_offset_s:.1f}s" if best_obs.video_offset_s is not None else None,
            "confidence": 0.9, "score": 0.9,
            "match_debug": {"source": "imported_video_frame"},
            "evidence": ev,
        }],
        "latency_ms": int((time.time() - t0) * 1000),
        "memory_size": get_vector_store().count(),
    }


def search(db: Session, query: str, limit: int = 8, recording_id: str | None = None) -> dict:
    t0 = time.time()
    now = time.time()
    cameras = [{"camera_id": c.camera_id, "name": c.name}
               for c in db.execute(select(Camera)).scalars()]
    zones = _known_zones(db)
    known_classes = _known_object_classes(db, recording_id=recording_id)
    p = parse(query, cameras, now, zones=zones, known_classes=known_classes)

    if p.relative_time_error:
        return {
            "query": query,
            "parsed": p.dict(),
            "answer": f"Invalid video timestamp range: {p.relative_time_error}",
            "provenance": None,
            "confidence": None,
            "grounded_on": [],
            "results": [],
            "latency_ms": int((time.time() - t0) * 1000),
            "memory_size": get_vector_store().count(),
        }

    if recording_id is not None:
        cam_map = {c["camera_id"]: c["name"] for c in cameras}
        vsum = _video_summary_query(db, query, p, recording_id, cam_map, t0)
        if vsum is not None:
            return vsum

    if p.intent == "what_if":
        cam = p.camera_ids[0] if p.camera_ids else None
        sim = whatif_service.what_if(db, query, cam)
        return {"query": query, "parsed": p.dict(), "answer": sim["answer"],
                "provenance": "SIMULATED", "confidence": None,
                "grounded_on": [], "results": [], "simulation": sim,
                "latency_ms": int((time.time() - t0) * 1000),
                "memory_size": get_vector_store().count()}

    if p.intent == "person_query":
        pres = person_tracking_service.answer_person_query(
            db, query, camera_ids=p.camera_ids, recording_id=recording_id,
        )
        if pres is not None:
            return {
                "query": query,
                "parsed": p.dict(),
                **pres,
                "latency_ms": int((time.time() - t0) * 1000),
                "memory_size": get_vector_store().count(),
            }

    if p.intent == "compare_query":
        return _handle_compare_query(db, query, p, t0, now, cameras)

    if p.intent == "track_query" and p.track_number is not None:
        return _track_query(db, query, p, t0, cameras)

    cam_map = {c["camera_id"]: c["name"] for c in cameras}
    if recording_id is not None:
        # Strict video-session isolation: never search global events or global vectors
        sql_events = []
        vec_hits = []
        ranked = []

    else:
      sql_events = _sql_arm(db, p, limit=max(limit, 1))
      if p.intent == "event_list":
        vec_hits = []
        ranked = [
            (ev.event_id, 1.0, {
                "source": "event_list_sql",
                "sql_rank": i + 1,
            })
            for i, ev in enumerate(sql_events)
        ]
      else:
        vec_hits = _vector_arm(p)
        ranked = _fuse_and_rank(p, sql_events, vec_hits, now)

    results = []
    top_fused = ranked[0][1] if ranked else 0.0
    for eid, score, dbg in ranked[:limit]:
        ev = db.get(Event, eid)
        if ev is None:
            continue
        color_note = None
        if p.colors:
            stored = ((ev.attributes or {}).get("dominant_color") or "").lower()
            if stored and any(c in stored for c in p.colors):
                color_note = f"colour matches ('{stored}')"
            elif stored:
                color_note = f"colour differs (observed '{stored}')"
            else:
                color_note = "colour not recorded for this event"
        match_conf = round(min(1.0, (score / top_fused) if top_fused else 0.0)
                           * (ev.confidence or 0.7), 3)
        model_derived = (ev.meta or {}).get("source") == "echo_event_model"
        results.append({
            "provenance": "MODEL-DERIVED EVENT" if model_derived else "OBSERVED",
            "match_confidence": match_conf,
            "attribute_note": color_note,
            "event_id": ev.event_id,
            "event_type": ev.event_type,
            "object_class": ev.object_class,
            "description": ev.description,
            "ts": ev.ts,
            "camera": {"id": ev.camera_id, "name": cam_map.get(ev.camera_id, ev.camera_id)},
            "zone": ev.zone,
            "position_hint": ev.position_hint,
            "confidence": ev.confidence,
            "score": round(score, 5),
            "match_debug": dbg,
            "evidence": [{"kind": e.kind, "mime": e.mime_type, "url": f"/evidence/{e.file_path}"}
                         for e in ev.evidence],
        })

    # Merge stored Observation sightings when no unknown_object guard fired
    honest_miss = p.unknown_object is not None and not p.mapped_classes
    if not honest_miss and p.intent != "event_list":
        obs_hits = _observation_candidates(db, p, cam_map, limit=limit, recording_id=recording_id)
        for oh in obs_hits:
            color_note = None
            if p.colors:
                stored = (oh.get("color") or "").lower()
                if stored and any(c in stored for c in p.colors):
                    color_note = f"colour matches ('{stored}')"
                elif stored:
                    color_note = f"colour differs (observed '{stored}')"
                else:
                    color_note = "colour not recorded for this observation"
            c_match = bool(p.colors and oh.get("color") and any(c in oh["color"] for c in p.colors))
            results.append({
                "provenance": "OBSERVED",
                "match_confidence": oh["confidence"] or 0.8,
                "attribute_note": color_note,
                "event_id": oh["event_id"],
                "observation_id": oh["observation_id"],
                "recording_id": oh.get("recording_id"),
                "video_offset_s": oh.get("video_offset_s"),
                "object_id": oh.get("object_id"),
                "event_type": oh["event_type"],
                "object_class": oh["object_class"],
                "color": oh.get("color"),
                "label": oh.get("label"),
                "description": oh["description"],
                "ts": oh["ts"],
                "camera": oh["camera"],
                "zone": oh["zone"],
                "position_hint": oh["position_hint"],
                "confidence": oh["confidence"],
                "score": round((oh["confidence"] or 0.8) * (1.2 if c_match else 1.0), 5),
                "match_debug": {"source": "observation", "color_match": c_match},
                "evidence": oh["evidence"],
            })

        # For locate_last / temporal_lookup / fuzzy_memory queries when specific object
        # classes were requested, require matching object_class rather than leaking
        # unrelated semantic-vector hits from other classes.
        if (p.object_terms or p.mapped_classes) and p.intent in (
            "locate_last", "temporal_lookup", "fuzzy_memory", "general_search"
        ):
            wanted = set(p.object_terms) | set(p.mapped_classes)
            exact = [r for r in results if r.get("object_class") in set(p.object_terms)]
            pool = exact if exact else [r for r in results if r.get("object_class") in wanted]
            if p.colors:
                colored = [r for r in pool if (r.get("attribute_note") or "").startswith("colour matches")]
                if colored:
                    pool = colored
            pool.sort(key=lambda r: -(r.get("ts") or 0))
            results = pool[:limit]
        else:
            results = results[:limit]

    top_item = results[0] if results else None

    if honest_miss:
        answer = (f"ECHO has no memory of a '{p.unknown_object}' — no camera ever "
                  f"detected that object. Nearest remembered events are shown "
                  f"below for reference.")
        top_item = None
    else:
        answer = _answer_sentence(p, top_item)

    if p.intent == "event_list":
       if p.event_types == ["object_last_seen"]:
        event_label = "disappearance"
       elif p.event_types == ["object_appeared"]:
        event_label = "appearance"
       else:
        event_label = "matching"

       if results:
        answer = (
            f"Found {len(results)} {event_label} event(s), "
            "ordered newest first. Last-seen events mean tracking "
            "ended or an object disappeared from camera view; "
            "they do not confirm physical removal."
        )
       else:
        answer = f"No matching {event_label} events were found."

    provenance = top_item["provenance"] if top_item else None
    if p.intent == "fuzzy_memory" and top_item is not None:
        provenance = "POSSIBLE MATCH"
        note = top_item.get("attribute_note")
        answer = (f"POSSIBLE MATCH (confidence {int((top_item.get('match_confidence') or 0.5) * 100)}%): "
                  f"{top_item['description']}"
                  + (f" Note: {note}." if note else "")
                  + " ECHO is matching your description against remembered "
                    "sightings — please verify with the evidence frame.")

    latency_ms = int((time.time() - t0) * 1000)

    return {
        "query": query,
        "parsed": p.dict(),
        "answer": answer,
        "provenance": None if honest_miss else provenance,
        "confidence": (None if honest_miss or not top_item else top_item.get("confidence")),
        "grounded_on": (
         [r["event_id"] for r in results]
         if p.intent == "event_list"
         else ([] if (honest_miss or not top_item) else [top_item["event_id"]])
    ),
        "results": results,
        "latency_ms": latency_ms,
        "memory_size": get_vector_store().count(),
    }


def _track_query(db: Session, query: str, p: ParsedQuery, t0: float,
                 cameras: list[dict]) -> dict:
    """'Show the last activity of track #12' — same-camera track continuity only."""
    n = p.track_number
    cam_map = {c["camera_id"]: c["name"] for c in cameras}
    q = select(Event).where(Event.track_uid.isnot(None)).order_by(Event.ts.desc())
    if p.camera_ids:
        q = q.where(Event.camera_id.in_(p.camera_ids))
    matches = [ev for ev in db.execute(q).scalars()
               if ev.track_uid and ev.track_uid.split(":")[-1] == str(n)]
    results = []
    seen_cams = []
    for ev in matches[:8]:
        if ev.camera_id not in seen_cams:
            seen_cams.append(ev.camera_id)
        md = (ev.meta or {}).get("source") == "echo_event_model"
        results.append({
            "provenance": "MODEL-DERIVED EVENT" if md else "OBSERVED",
            "match_confidence": ev.confidence,
            "attribute_note": None,
            "event_id": ev.event_id, "event_type": ev.event_type,
            "object_class": ev.object_class, "description": ev.description,
            "ts": ev.ts,
            "camera": {"id": ev.camera_id,
                       "name": cam_map.get(ev.camera_id, ev.camera_id)},
            "zone": ev.zone, "position_hint": ev.position_hint,
            "confidence": ev.confidence, "score": None, "match_debug": {},
            "track_uid": ev.track_uid,
            "evidence": [{"kind": e.kind, "mime": e.mime_type,
                          "url": f"/evidence/{e.file_path}"} for e in ev.evidence],
        })
    if not results:
        answer = (f"No activity found for track #{n}. Track IDs are per-camera "
                  f"and reset when the edge agent restarts.")
    else:
        top = matches[0]
        answer = (f"Last activity of track #{n} ({top.object_class}, camera "
                  f"{cam_map.get(top.camera_id, top.camera_id)}): {top.description} "
                  f"Note: track IDs are per-camera — ECHO does not claim this is "
                  f"the same individual across cameras.")
        if len(seen_cams) > 1:
            answer += (f" Track #{n} exists independently on "
                       f"{len(seen_cams)} cameras: "
                       + ", ".join(cam_map.get(c, c) for c in seen_cams) + ".")
    return {"query": query, "parsed": p.dict(), "answer": answer,
            "provenance": "OBSERVED" if results else None,
            "confidence": matches[0].confidence if matches else None,
            "grounded_on": [results[0]["event_id"]] if results else [],
            "results": results,
            "latency_ms": int((time.time() - t0) * 1000),
            "memory_size": get_vector_store().count()}
