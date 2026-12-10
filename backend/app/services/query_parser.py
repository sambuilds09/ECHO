"""Tier-1 deterministic NL query parser (Phase 7.2 + Physical World Memory).

No LLM required: intent patterns + synonym map + lightweight time-expression
parsing + camera-name & zone-name matching against the DB registry.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))

SYNONYMS = {
    # "projector" maps to itself (custom-labelled events) plus COCO proxies
    "projector": ["projector", "tv", "laptop"],
    "vehicle": ["car", "truck", "bus", "motorcycle"],
    "car": ["car"], "bike": ["motorcycle", "bicycle"],
    "bicycle": ["bicycle"], "motorcycle": ["motorcycle"], "bus": ["bus"],
    "truck": ["truck"], "train": ["train"], "boat": ["boat"], "airplane": ["airplane"],
    "traffic light": ["traffic light"], "fire hydrant": ["fire hydrant"],
    "stop sign": ["stop sign"], "parking meter": ["parking meter"], "bench": ["bench"],
    "bird": ["bird"], "cat": ["cat"], "dog": ["dog"],
    "screen": ["tv"], "monitor": ["tv"], "television": ["tv"], "display": ["tv"],
    "laptop": ["laptop"], "computer": ["laptop"], "macbook": ["laptop"],
    "notebook": ["book", "laptop"],
    "mouse": ["mouse"], "remote": ["remote"], "keyboard": ["keyboard"],
    "book": ["book"], "journal": ["book"], "diary": ["book"], "planner": ["book"],
    "bottle": ["bottle"], "water bottle": ["bottle"], "flask": ["bottle"], "thermos": ["bottle"],
    "wine glass": ["wine glass"], "cup": ["cup"], "mug": ["cup", "mug"],
    "fork": ["fork"], "knife": ["knife"], "spoon": ["spoon"], "bowl": ["bowl"],
    "banana": ["banana"], "apple": ["apple"], "sandwich": ["sandwich"], "orange": ["orange"],
    "broccoli": ["broccoli"], "carrot": ["carrot"], "hot dog": ["hot dog"],
    "pizza": ["pizza"], "donut": ["donut"], "cake": ["cake"],
    "bag": ["backpack", "handbag", "suitcase"], "backpack": ["backpack"],
    "handbag": ["handbag"], "suitcase": ["suitcase"], "luggage": ["suitcase"],
    "umbrella": ["umbrella"], "tie": ["tie"],
    "frisbee": ["frisbee"], "skis": ["skis"], "snowboard": ["snowboard"],
    "sports ball": ["sports ball"], "ball": ["sports ball"], "kite": ["kite"],
    "baseball bat": ["baseball bat"], "baseball glove": ["baseball glove"],
    "skateboard": ["skateboard"], "surfboard": ["surfboard"], "tennis racket": ["tennis racket"],
    "phone": ["cell phone"], "mobile": ["cell phone"], "cellphone": ["cell phone"],
    "smartphone": ["cell phone"], "cell phone": ["cell phone"],
    "person": ["person"], "people": ["person"], "someone": ["person"],
    "chair": ["chair"], "tv": ["tv"],
    "couch": ["couch"], "sofa": ["couch"], "potted plant": ["potted plant"], "plant": ["potted plant"],
    "bed": ["bed"], "dining table": ["dining table"], "table": ["dining table"], "toilet": ["toilet"],
    "microwave": ["microwave"], "oven": ["oven"], "toaster": ["toaster"], "sink": ["sink"],
    "refrigerator": ["refrigerator"], "fridge": ["refrigerator"],
    "clock": ["clock"], "vase": ["vase"], "scissors": ["scissors"],
    "teddy bear": ["teddy bear"], "hair drier": ["hair drier"], "toothbrush": ["toothbrush"],
}

INTENTS = [
    # order matters: scenario / fuzzy / person / track / compare intents must win over
    # the generic locate/crowd patterns they often contain as substrings.
    ("what_if",         r"\bwhat if\b|\bwhat happens if\b|\bsuppose\b|\bsimulat"),
    ("person_query",    r"\bperson\s*#?\d+\b|\bhow many (?:people|persons)\b|\bmovement timeline\b"),
    ("compare_query",   r"\bcompare\b|\bwhat (?:has )?changed\b|\bdifference between\b|\bchanged since\b|\bversus\b|\bvs\.?\b"),
    ("track_query",     r"\btrack\s*#?\d+\b"),
    ("event_list", r"\b(?:show|list|display|find|get)\b.*\b(?:all|everything|events?|disappear(?:ance|ed|ing)?|appear(?:ance|ed|ing)?)\b|\b(?:all|everything)\b.*\b(?:disappear(?:ance|ed|ing)?|appear(?:ance|ed|ing)?)\b"),
    ("fuzzy_memory",    r"\b(?:don'?t|do not|can'?t|cannot) (?:remember|recall|find)\b|\bforgot\b|\bmisplaced\b|\bsomewhere\b|\blost my\b"),
    ("crowd_query",     r"\bcrowd|gather|group of people|crowded\b"),
    ("locate_last",     r"\b(last seen|last detected|last observed|last observation|where (was|is|did)|left|location of|find (my|the))\b"),
    ("temporal_lookup", r"\b(when (did|was)|what time|at what)\b"),
    ("access_query",    r"\b(who )?(entered|exited|came in|went out|entry|exit)\b"),
]

# model-derived & protection event types participate in locate/fuzzy searches
_LOCATE_TYPES = ["object_last_seen", "object_appeared", "object_moved",
                 "object_left_behind", "object_dropped", "object_picked_up",
                 "object_stationary", "zone_exit", "object_missing"]

EVENT_TYPES_BY_INTENT = {
    "event_list": None,
    "locate_last":     _LOCATE_TYPES,
    "temporal_lookup": None,   # no restriction
    "crowd_query":     ["crowd_formed", "crowd_dispersed"],
    "access_query":    ["zone_entry", "zone_exit", "object_appeared", "object_last_seen"],
    "general_search":  None,
    # fuzzy memory behaves like locate_last but is answered as POSSIBLE MATCH
    "fuzzy_memory":    _LOCATE_TYPES,
    "compare_query":   None,
    "person_query":    None,
    "what_if":         None,
    "track_query":     None,
}

COLOR_WORDS = ["black", "white", "red", "blue", "green", "yellow", "brown",
               "grey", "gray", "orange", "purple", "pink", "dark", "light"]


@dataclass
class ParsedQuery:
    intent: str = "general_search"
    object_terms: list = field(default_factory=list)
    mapped_classes: list = field(default_factory=list)
    event_types: list | None = None
    time_range: tuple | None = None       # (unix_start, unix_end)
    relative_time_range: tuple | None = None  # (video_start_s, video_end_s)
    relative_time_error: str | None = None
    time_label: str | None = None
    camera_ids: list | None = None
    zones: list | None = None
    semantic_text: str = ""
    unknown_object: str | None = None
    colors: list = field(default_factory=list)      # attribute hints from query
    track_number: int | None = None                 # "track #12" -> 12

    def dict(self):
        return asdict(self)


def _parse_time(q: str, now: float) -> tuple[tuple[float, float] | None, str | None]:
    dt_now = datetime.fromtimestamp(now, IST)
    day0 = dt_now.replace(hour=0, minute=0, second=0, microsecond=0)

    def ts(dt):
        return dt.timestamp()

    if re.search(r"\byesterday\b", q):
        lo, hi = day0 - timedelta(days=1), day0
        label = "yesterday"
    elif re.search(r"\bthis morning\b", q):
        lo, hi = day0.replace(hour=5), day0.replace(hour=12)
        label = "this morning"
    elif re.search(r"\btoday\b", q):
        lo, hi = day0, dt_now + timedelta(minutes=1)
        label = "today"
    elif m := re.search(r"\blast (\d+)?\s*hours?\b", q):
        n = int(m.group(1) or 1)
        lo, hi = dt_now - timedelta(hours=n), dt_now
        label = f"last {n} hour(s)"
    elif re.search(r"\blast hour\b", q):
        lo, hi = dt_now - timedelta(hours=1), dt_now
        label = "last hour"
    else:
        lo = hi = None
        label = None
    # "after 6 pm" refines within today or the already-detected day
    if m := re.search(r"\bafter (\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", q):
        h = int(m.group(1)) + (12 if m.group(3) == "pm" and int(m.group(1)) < 12 else 0)
        base_day = lo if isinstance(lo, datetime) else (
            datetime.fromtimestamp(lo, IST) if lo else day0)
        lo = base_day.replace(hour=min(h, 23), minute=int(m.group(2) or 0),
                              second=0, microsecond=0)
        hi = hi or dt_now
        label = (label + " " if label else "") + m.group(0)
    if lo is None:
        return None, None
    return (ts(lo) if isinstance(lo, datetime) else lo,
            ts(hi) if isinstance(hi, datetime) else hi), label


def parse(query: str, cameras: list[dict], now: float | None = None,
          zones: list[str] | None = None,
          known_classes: list[str] | set[str] | None = None) -> ParsedQuery:
    now = now or time.time()
    q = query.lower().strip()
    p = ParsedQuery(semantic_text=q)

    for intent, pat in INTENTS:
        if re.search(pat, q):
            p.intent = intent
            break
    p.event_types = EVENT_TYPES_BY_INTENT[p.intent]

    if p.intent == "event_list":
        if re.search(r"\b(disappear(?:ance|ed|ing)?|last seen|vanished)\b", q):
            p.event_types = ["object_last_seen"]
        elif re.search(r"\b(appear(?:ance|ed|ing)?|arrived)\b", q):
            p.event_types = ["object_appeared"]

    if m := re.search(r"\btrack\s*#?(\d+)\b", q):
        p.track_number = int(m.group(1))

    for color in COLOR_WORDS:
        if re.search(rf"\b{color}\b", q):
            canon = "grey" if color == "gray" else color
            if canon not in p.colors:
                p.colors.append(canon)

    for term, classes in SYNONYMS.items():
        if re.search(rf"\b{re.escape(term)}s?\b", q):
            p.object_terms.append(term)
            for c in classes:
                if c not in p.mapped_classes:
                    p.mapped_classes.append(c)

    # Also match any object classes dynamically observed in ECHO's database
    # (covers rare COCO classes or future specialized everyday classes).
    for cls in (known_classes or ()):
        cl = str(cls).lower().strip()
        if not cl or cl == "unknown":
            continue
        if re.search(rf"\b{re.escape(cl)}(?:e?s)?\b", q):
            if cl not in p.object_terms:
                p.object_terms.append(cl)
            if cl not in p.mapped_classes:
                p.mapped_classes.append(cl)

    # unknown-object guard (Rule 7/10): the user clearly asked about a specific
    # object ("where was the X ...") but X maps to no known class -> flag it so
    # the search service can answer honestly instead of guessing.
    if not p.object_terms and p.intent in ("locate_last", "temporal_lookup"):
        m = re.search(r"\b(?:where|when) (?:was|is|did) (?:the |my |a )?([a-z]+)", q)
        if m and m.group(1) not in ("it", "that", "this", "a", "the"):
            p.unknown_object = m.group(1)

    tr, label = _parse_time(q, now)
    p.time_range, p.time_label = tr, label

    # Relative video ranges are independent of wall-clock time. They are
    # converted to Observation.video_offset_s only in recording-scoped search.
    between = re.search(
        r"\b(?:find\s+)?(?:evidence\s+)?between\s+(\d+(?:\.\d+)?)\s*(?:and|to|-)\s*(\d+(?:\.\d+)?)\s*(?:seconds?|s)\b",
        q,
    )
    before = re.search(
        r"\b(?:before|up to)\s+(?:the\s+)?(\d+(?:\.\d+)?)\s*(?:seconds?|s)\b",
        q,
    )
    after = re.search(
        r"\b(?:after|from)\s+(?:the\s+)?(\d+(?:\.\d+)?)\s*(?:seconds?|s)\b",
        q,
    )
    if between:
        lo, hi = float(between.group(1)), float(between.group(2))
        if lo < 0 or hi < 0:
            p.relative_time_error = "Video range values must be non-negative."
        elif hi < lo:
            p.relative_time_error = "Invalid video range: end timestamp is before start timestamp."
        else:
            p.relative_time_range = (lo, hi)
            p.time_label = f"between {lo:g} and {hi:g} seconds"
    elif before:
        hi = float(before.group(1))
        if hi < 0:
            p.relative_time_error = "Video range values must be non-negative."
        else:
            p.relative_time_range = (0.0, hi)
            p.time_label = f"before {hi:g} seconds"
    elif after:
        lo = float(after.group(1))
        if lo < 0:
            p.relative_time_error = "Video range values must be non-negative."
        else:
            p.relative_time_range = (lo, None)
            p.time_label = f"after {lo:g} seconds"
    elif re.search(r"\b(?:between|before|after|up to|from)\b", q) and re.search(
        r"\b(?:range|seconds?|timestamp|time)\b", q
    ):
        p.relative_time_error = (
            "Video timestamp range is malformed; use numeric seconds such "
            "as 'between 4 and 10 seconds', 'before 8 seconds', or 'after 12 seconds'."
        )

    cams = []
    for cam in cameras:
        name_tokens = re.findall(r"[a-z]+", cam["name"].lower())
        if any(tok in q for tok in name_tokens if len(tok) > 3) or cam["camera_id"] in q:
            cams.append(cam["camera_id"])
    p.camera_ids = cams or None

    matched_zones = []
    for z in (zones or []):
        zl = z.lower().strip()
        if zl and re.search(rf"\b{re.escape(zl)}\b", q):
            if z not in matched_zones:
                matched_zones.append(z)
    p.zones = matched_zones or None
    return p
