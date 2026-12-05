"""Deterministic event -> sentence templates (Phase 5.4).
These sentences are what gets embedded; no LLM in the write path."""
from __future__ import annotations

from datetime import datetime, timezone, timedelta

IST = timezone(timedelta(hours=5, minutes=30))

ARTICLES = {"person": "A person"}


def _when(ts: float) -> str:
    dt = datetime.fromtimestamp(ts, IST)
    hour12 = dt.hour % 12 or 12
    ampm = "AM" if dt.hour < 12 else "PM"
    return f"{hour12}:{dt.minute:02d} {ampm} on {dt.strftime('%A, %B')} {dt.day}"


def _obj(event: dict) -> str:
    cls = event.get("object_class") or "object"
    color = (event.get("attributes") or {}).get("dominant_color")
    if cls == "person":        # never describe people by colour (see edge note)
        color = None
    return f"a {color + ' ' if color else ''}{cls}"


def describe(event: dict, camera_name: str) -> str:
    et = event["event_type"]
    where = f"the {camera_name} (camera {event['camera_id']})"
    hint = event.get("position_hint")
    hint_s = f", {hint}," if hint else ""
    when = _when(event["ts"])
    meta = event.get("meta") or {}

    if et == "object_appeared":
        return f"{_obj(event).capitalize()} appeared in {where}{hint_s} at {when}."
    if et == "object_last_seen":
        vis = meta.get("visible_seconds")
        vis_s = f" after being visible for {int(vis // 60)} minutes" if vis and vis > 90 else ""
        return (f"{_obj(event).capitalize()} was last seen in {where}{hint_s} "
                f"at {when}{vis_s}. It then disappeared from view.")
    if et == "crowd_formed":
        n = meta.get("person_count", "several")
        return (f"A crowd of {n} people formed near the {camera_name} "
                f"(camera {event['camera_id']}) at {when}.")
    if et == "crowd_dispersed":
        dur = meta.get("crowd_duration_s", 0)
        return (f"The crowd near the {camera_name} dispersed at {when} "
                f"after about {max(1, int(dur // 60))} minutes.")
    # ---- event types produced by the trained ECHO Event Model ----
    # Wording is deliberately classification-framed, never plain observation.
    if et == "object_left_behind":
        return (f"Observed visual evidence was classified by the ECHO Event Model "
                f"as OBJECT_LEFT_BEHIND: {_obj(event)} was left behind in {where}"
                f"{hint_s} around {when} after the person near it moved away.")
    if et == "object_picked_up":
        return (f"Observed visual evidence was classified by the ECHO Event Model "
                f"as OBJECT_PICKED_UP: {_obj(event)} in {where}{hint_s} was picked "
                f"up around {when}.")
    if et == "object_dropped":
        return (f"Observed visual evidence was classified by the ECHO Event Model "
                f"as OBJECT_DROPPED: {_obj(event)} was set down in {where}{hint_s} "
                f"around {when}, with a person remaining nearby.")
    if et == "object_stationary":
        return (f"Observed visual evidence was classified by the ECHO Event Model "
                f"as OBJECT_STATIONARY: {_obj(event)} remained stationary in "
                f"{where}{hint_s} as of {when}.")
    if et == "object_moved":
        return (f"Observed visual evidence was classified by the ECHO Event Model "
                f"as OBJECT_MOVED: {_obj(event)} changed position in {where}"
                f"{hint_s} around {when}.")
    if et in ("zone_entry", "zone_exit"):
        z = event.get("zone") or "a zone"
        verb = "entered" if et == "zone_entry" else "exited"
        return f"{_obj(event).capitalize()} {verb} the {z} area of {where} at {when}."
    if et == "object_missing":
        z = event.get("zone")
        zs = f" from zone '{z}'" if z else ""
        return f"{_obj(event).capitalize()} was not detected{zs} in {where} as of {when}."
    return f"Event {et} involving {_obj(event)} in {where} at {when}."
