"""Event engine: evaluates all rules each processed frame and ships events
(+ ring-buffer evidence) through the uplink.

Also attaches an HONEST `dominant_color` attribute computed from the actual
evidence-frame pixels inside the detection bbox (never guessed), so fuzzy
queries like "my black bag" can be matched against observed data.
"""
from __future__ import annotations

from rules import ALL_RULES

# simple named anchors in RGB; nearest anchor (with sat/lum gates) wins
_COLOR_ANCHORS = {
    "red": (190, 40, 40), "orange": (220, 130, 40), "yellow": (210, 200, 50),
    "green": (60, 150, 70), "blue": (50, 90, 190), "purple": (130, 70, 160),
    "pink": (220, 130, 170), "brown": (120, 80, 50),
}


def dominant_color(frame, bbox) -> str | None:
    """Mean colour of the central half of the bbox crop, mapped to a name.
    Returns None when the crop is unusable — attribute is then omitted."""
    try:
        x, y, w, h = [int(v) for v in bbox]
        if w < 8 or h < 8:
            return None
        # central region avoids background pixels at the box edges
        crop = frame.crop((x + w // 4, y + h // 4,
                           x + 3 * w // 4, y + 3 * h // 4)).convert("RGB")
        crop = crop.resize((16, 16))
        px = list(crop.getdata())
        n = len(px)
        r = sum(p[0] for p in px) / n
        g = sum(p[1] for p in px) / n
        b = sum(p[2] for p in px) / n
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        sat = max(r, g, b) - min(r, g, b)
        if sat < 28:                      # achromatic
            if lum < 70:
                return "black"
            if lum > 185:
                return "white"
            return "grey"
        best, dist = None, 1e9
        for name, (ar, ag, ab) in _COLOR_ANCHORS.items():
            d = (r - ar) ** 2 + (g - ag) ** 2 + (b - ab) ** 2
            if d < dist:
                best, dist = name, d
        return best
    except Exception:
        return None


class EventEngine:
    def __init__(self, camera_id: str, cfg: dict, ring_buffer, uplink,
                 frame_w: int = 640, frame_h: int = 360):
        self.ctx = {"camera_id": camera_id, "frame_w": frame_w, "frame_h": frame_h,
                    "conf_event": cfg.get("conf_event", 0.55)}
        self.rules = [R(cfg) for R in ALL_RULES]
        # Optional trained ECHO Event Model as one more rule (same engine, no
        # second pipeline). Degrades silently: if the artifact / sklearn is
        # missing the rule disables itself and deterministic behaviour is
        # exactly as before.
        self.model_rule = None
        try:
            from rules.model_events import ModelEventRule
            mr = ModelEventRule(cfg)
            if mr.enabled:
                self.rules.append(mr)
                self.model_rule = mr
        except Exception:
            pass
        self.ring = ring_buffer
        self.uplink = uplink
        self.emitted = 0

    CLIP_WORTHY = {"object_last_seen", "crowd_formed"}

    def on_frame(self, confirmed_tracks, newly_lost, ts):
        for rule in self.rules:
            for event in rule.evaluate(confirmed_tracks, newly_lost, ts, self.ctx):
                self._attach_color(event)
                evidence = self.ring.evidence_jpegs(event)
                if event["event_type"] in self.CLIP_WORTHY:
                    clip = self.ring.clip(event)
                    if clip:
                        evidence.append(clip)
                event.pop("_evidence_ts", None)
                self.uplink.send(event, evidence)
                self.emitted += 1

    def _attach_color(self, event: dict) -> None:
        """Compute dominant_color from the real evidence frame + bbox; silently
        skip (no fabricated attribute) when frame/bbox are unavailable."""
        obj = event.get("object") or {}
        bbox = (event.get("location") or {}).get("bbox")
        ts_list = event.get("_evidence_ts") or []
        # persons are deliberately excluded: a bbox mean colour mixes clothing,
        # skin and background — describing people by colour would be both
        # inaccurate and inappropriate. Colour is for objects (bags, etc.).
        if (not obj.get("class") or obj["class"] == "person"
                or not bbox or not ts_list or ts_list[0] is None):
            return
        near = self.ring.nearest(ts_list[0])
        if near is None:
            return
        color = dominant_color(near[1], bbox)
        if color:
            obj.setdefault("attributes", {})["dominant_color"] = color
