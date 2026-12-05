"""Analytics over ECHO's stored event memory: trends, comparisons, what-if.

Provenance discipline (core rule): everything here is computed ONLY from
stored events and is labelled —
  OBSERVED   : direct aggregation of stored events
  PREDICTED  : extrapolation of an observed trend ("if the trend continues…")
  SIMULATED  : hypothetical scenario arithmetic on top of observed values
No value is ever presented as a new observation.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timedelta, timezone

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from ..models import Event, Camera, Track

IST = timezone(timedelta(hours=5, minutes=30))

CROWD_FORM_THRESHOLD = 4   # mirrors edge CrowdRule default


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _slope(points: list[tuple[float, float]]) -> float:
    """Least-squares slope (units: value per hour). 0 for <2 points."""
    if len(points) < 2:
        return 0.0
    xs = [p[0] / 3600 for p in points]       # hours
    ys = [p[1] for p in points]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


def _cam_names(db: Session) -> dict:
    return {c.camera_id: c.name for c in db.execute(select(Camera)).scalars()}


def _person_count_points(db: Session, t0: float, t1: float,
                         camera_id: str | None) -> list[tuple[float, float]]:
    """Person-count observations over time: crowd events carry person_count;
    person appear events contribute +1 at their timestamp bucket."""
    q = select(Event).where(Event.ts >= t0, Event.ts <= t1)
    if camera_id:
        q = q.where(Event.camera_id == camera_id)
    pts = []
    for ev in db.execute(q.order_by(Event.ts)).scalars():
        meta = ev.meta or {}
        if ev.event_type in ("crowd_formed", "crowd_dispersed") and meta.get("person_count") is not None:
            pts.append((ev.ts, float(meta.get("peak_count") or meta["person_count"])))
    return pts


# ---------------------------------------------------------------------------
# 1. TRENDS (OBSERVED + PREDICTED)
# ---------------------------------------------------------------------------
def trends(db: Session, window_hours: float = 24.0, bucket_minutes: int = 30,
           camera_id: str | None = None) -> dict:
    now = time.time()
    t0 = now - window_hours * 3600
    cams = _cam_names(db)

    # activity per bucket (all events)
    q = select(Event.ts, Event.camera_id, Event.event_type, Event.object_class)\
        .where(Event.ts >= t0)
    if camera_id:
        q = q.where(Event.camera_id == camera_id)
    rows = db.execute(q).all()

    bucket_s = bucket_minutes * 60
    buckets: dict[int, int] = {}
    per_camera: dict[str, int] = {}
    per_class: dict[str, int] = {}
    repeated: dict[tuple, int] = {}
    for ts, cam, etype, cls in rows:
        buckets[int((ts - t0) // bucket_s)] = buckets.get(int((ts - t0) // bucket_s), 0) + 1
        per_camera[cam] = per_camera.get(cam, 0) + 1
        if cls:
            per_class[cls] = per_class.get(cls, 0) + 1
        repeated[(etype, cls, cam)] = repeated.get((etype, cls, cam), 0) + 1

    activity_points = [(t0 + b * bucket_s, n) for b, n in sorted(buckets.items())]
    activity_slope = _slope(activity_points)

    findings = []

    # crowd trend (strongest signal)
    crowd_pts = _person_count_points(db, t0, now, camera_id)
    if len(crowd_pts) >= 2:
        cslope = _slope(crowd_pts)
        last_cam = camera_id or "all cameras"
        direction = ("increasing" if cslope > 0.5
                     else "decreasing" if cslope < -0.5 else "stable")
        findings.append({
            "kind": "crowd_trend", "provenance": "OBSERVED",
            "statement": f"Crowd size observations are {direction} "
                         f"({cslope:+.1f} people/hour over the window).",
            "points": [{"ts": p[0], "value": p[1]} for p in crowd_pts],
        })
        if direction == "increasing":
            nxt = crowd_pts[-1][1] + cslope * 0.5
            findings.append({
                "kind": "crowd_forecast", "provenance": "PREDICTED",
                "statement": (f"If the observed trend continues, crowd size may reach "
                              f"~{max(0, round(nxt))} people within 30 minutes. "
                              f"This is a forecast, not an observation."),
            })

    # overall activity trend
    if len(activity_points) >= 3:
        direction = ("increasing" if activity_slope > 1 else
                     "decreasing" if activity_slope < -1 else "stable")
        findings.append({
            "kind": "activity_trend", "provenance": "OBSERVED",
            "statement": f"Overall event activity is {direction} "
                         f"({activity_slope:+.1f} events/hour).",
            "points": [{"ts": p[0], "value": p[1]} for p in activity_points],
        })

    # frequently visited areas
    if per_camera:
        top = sorted(per_camera.items(), key=lambda kv: -kv[1])[:3]
        findings.append({
            "kind": "hotspots", "provenance": "OBSERVED",
            "statement": "Most active areas: " + ", ".join(
                f"{cams.get(c, c)} ({n} events)" for c, n in top) + ".",
            "data": [{"camera_id": c, "camera_name": cams.get(c, c), "events": n}
                     for c, n in top],
        })

    # repeated events
    reps = [(k, n) for k, n in repeated.items() if n >= 3]
    reps.sort(key=lambda kv: -kv[1])
    for (etype, cls, cam), n in reps[:3]:
        findings.append({
            "kind": "repeated_event", "provenance": "OBSERVED",
            "statement": f"Repeated pattern: {etype}"
                         + (f" of {cls}" if cls else "")
                         + f" occurred {n}× at {cams.get(cam, cam)}.",
        })

    return {"window_hours": window_hours, "bucket_minutes": bucket_minutes,
            "camera_id": camera_id, "generated_at": now,
            "findings": findings,
            "note": "All findings derive from stored events only. "
                    "PREDICTED items are extrapolations, not observations."}


# ---------------------------------------------------------------------------
# 2. COMPARISON (OBSERVED)
# ---------------------------------------------------------------------------
def _aggregate(db: Session, t0: float, t1: float, camera_id: str | None) -> dict:
    q = select(Event).where(Event.ts >= t0, Event.ts <= t1)
    if camera_id:
        q = q.where(Event.camera_id == camera_id)
    events = list(db.execute(q).scalars())
    classes: dict[str, int] = {}
    peak_crowd = 0
    for ev in events:
        if ev.event_type == "object_appeared" and ev.object_class:
            classes[ev.object_class] = classes.get(ev.object_class, 0) + 1
        meta = ev.meta or {}
        if meta.get("peak_count"):
            peak_crowd = max(peak_crowd, int(meta["peak_count"]))
        elif meta.get("person_count"):
            peak_crowd = max(peak_crowd, int(meta["person_count"]))
    return {"from": t0, "to": t1, "total_events": len(events),
            "objects_appeared": classes, "peak_crowd": peak_crowd,
            "event_types": _count_types(events)}


def _count_types(events) -> dict:
    out: dict[str, int] = {}
    for e in events:
        out[e.event_type] = out.get(e.event_type, 0) + 1
    return out


def compare(db: Session, period_a: tuple[float, float],
            period_b: tuple[float, float], camera_id: str | None = None) -> dict:
    a = _aggregate(db, *period_a, camera_id)
    b = _aggregate(db, *period_b, camera_id)
    all_classes = sorted(set(a["objects_appeared"]) | set(b["objects_appeared"]))
    changes = []
    for cls in all_classes:
        before = a["objects_appeared"].get(cls, 0)
        now_ = b["objects_appeared"].get(cls, 0)
        if before != now_:
            changes.append({"object_class": cls, "before": before, "now": now_,
                            "change": now_ - before})
    appeared_since = [c["object_class"] for c in changes
                      if c["before"] == 0 and c["now"] > 0]
    cams = _cam_names(db)
    return {
        "provenance": "OBSERVED",
        "camera_id": camera_id,
        "camera_name": cams.get(camera_id) if camera_id else "all cameras",
        "before": a, "now": b, "changes": changes,
        "new_object_classes": appeared_since,
        "crowd_change": b["peak_crowd"] - a["peak_crowd"],
        "summary": _compare_summary(a, b, changes, appeared_since),
    }


def _compare_summary(a, b, changes, new_classes) -> str:
    parts = [f"Events: {a['total_events']} → {b['total_events']} "
             f"({b['total_events'] - a['total_events']:+d})."]
    if a["peak_crowd"] or b["peak_crowd"]:
        parts.append(f"Peak crowd: {a['peak_crowd']} → {b['peak_crowd']} "
                     f"({b['peak_crowd'] - a['peak_crowd']:+d}).")
    for c in changes[:5]:
        parts.append(f"{c['object_class']}: {c['before']} → {c['now']} "
                     f"({c['change']:+d}).")
    if new_classes:
        parts.append("Newly seen: " + ", ".join(new_classes) + ".")
    if len(parts) == 1 and not changes:
        parts.append("No object-level changes between the two periods.")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# 3. WHAT-IF (SIMULATED)
# ---------------------------------------------------------------------------
def current_person_estimate(db: Session, camera_id: str | None = None) -> tuple[int, str]:
    """Best observed basis for 'current' people count + description of source."""
    q = select(Event).where(Event.event_type.in_(["crowd_formed", "crowd_dispersed"]))
    if camera_id:
        q = q.where(Event.camera_id == camera_id)
    ev = db.execute(q.order_by(Event.ts.desc()).limit(1)).scalars().first()
    if ev and (ev.meta or {}).get("person_count") is not None:
        n = int((ev.meta or {}).get("peak_count") or ev.meta["person_count"])
        return n, f"last crowd observation at {_fmt(ev.ts)} ({ev.camera_id})"
    q2 = select(func.count()).select_from(Track).where(
        Track.object_class == "person", Track.status == "active")
    n = db.scalar(q2) or 0
    return int(n), "currently active person tracks"


def _fmt(ts: float) -> str:
    dt = datetime.fromtimestamp(ts, IST)
    hour12 = dt.hour % 12 or 12
    ampm = "AM" if dt.hour < 12 else "PM"
    return f"{hour12}:{dt.minute:02d} {ampm}"


def what_if(db: Session, query: str, camera_id: str | None = None) -> dict:
    ql = query.lower()
    current, basis = current_person_estimate(db, camera_id)
    scenario = None
    estimated = None

    if m := re.search(r"(?:another|add|plus|\+)\s*(\d+)\s*(?:more\s*)?(?:people|persons)", ql):
        delta = int(m.group(1))
        scenario = f"+{delta} people"
        estimated = current + delta
    elif "double" in ql or "doubles" in ql or "twice" in ql:
        scenario = "count doubles"
        estimated = current * 2
    elif m := re.search(r"(\d+)\s*(?:x|times)", ql):
        scenario = f"count ×{m.group(1)}"
        estimated = current * int(m.group(1))
    elif "keep" in ql and ("increas" in ql or "grow" in ql):
        tr = trends(db, window_hours=24, camera_id=camera_id)
        slope = 0.0
        for f in tr["findings"]:
            if f["kind"] == "crowd_trend":
                m2 = re.search(r"\(([-+][\d.]+) people/hour", f["statement"])
                if m2:
                    slope = float(m2.group(1))
        scenario = "observed trend continues for 1 hour"
        estimated = max(0, round(current + slope))
    elif m := re.search(r"(?:minus|-|leave|left)\s*(\d+)", ql):
        delta = int(m.group(1))
        scenario = f"-{delta} people"
        estimated = max(0, current - delta)

    if scenario is None:
        return {"provenance": "SIMULATED", "understood": False,
                "current": current, "current_basis": basis,
                "answer": ("Could not parse the scenario. Try: 'what if another "
                           "10 people enter?', 'what if the crowd doubles?', "
                           "'what if the crowd keeps increasing?'")}

    context = []
    if estimated is not None and estimated >= CROWD_FORM_THRESHOLD:
        context.append(f"{estimated} people is {estimated / CROWD_FORM_THRESHOLD:.1f}× "
                       f"ECHO's crowd-formation threshold ({CROWD_FORM_THRESHOLD}).")
    return {
        "provenance": "SIMULATED",
        "understood": True,
        "current": current,
        "current_basis": basis,
        "scenario": scenario,
        "estimated": estimated,
        "context": context,
        "answer": (f"SIMULATION — current observed basis: {current} people "
                   f"({basis}). Scenario: {scenario}. Estimated result: "
                   f"{estimated} people. "
                   + " ".join(context) +
                   " This is a hypothetical calculation, not an observation."),
    }


# ---------------------------------------------------------------------------
# time parsing for compare queries ("at 10 am and 2 pm", "since this morning")
# ---------------------------------------------------------------------------
def parse_compare_periods(query: str, now: float | None = None):
    now = now or time.time()
    ql = query.lower()
    dt_now = datetime.fromtimestamp(now, IST)
    day0 = dt_now.replace(hour=0, minute=0, second=0, microsecond=0)

    times = re.findall(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)", ql)
    if len(times) >= 2:
        def to_ts(h, mn, ap):
            h = int(h) % 12 + (12 if ap == "pm" else 0)
            return day0.replace(hour=h, minute=int(mn or 0)).timestamp()
        a_mid = to_ts(*times[0])
        b_mid = to_ts(*times[1])
        half = 45 * 60
        return (a_mid - half, a_mid + half), (b_mid - half, b_mid + half)
    if "since this morning" in ql or "since morning" in ql:
        return ((day0.replace(hour=6).timestamp(), day0.replace(hour=12).timestamp()),
                (day0.replace(hour=12).timestamp(), now))
    if "yesterday" in ql:
        y0 = (day0 - timedelta(days=1)).timestamp()
        return ((y0, y0 + 86400), (day0.timestamp(), now))
    # default: previous window vs recent window (12 h each)
    return ((now - 24 * 3600, now - 12 * 3600), (now - 12 * 3600, now))
