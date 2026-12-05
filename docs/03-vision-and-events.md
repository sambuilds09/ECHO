# ECHO — Phase 4 & 5: Computer Vision Pipeline and Event Engine

---

# PHASE 4 — COMPUTER VISION

## 4.1 Pipeline Overview

```
RTSP/USB stream (15–30 FPS)
  → Frame Sampler (process every k-th frame → 2–5 FPS)
  → Pre-process (resize to 640×640, letterbox — handled by Ultralytics)
  → YOLOv8n inference (COCO, conf ≥ 0.35, NMS IoU 0.45)
  → Class filter (whitelist: person, laptop, backpack, cell phone, tv, chair, handbag, suitcase)
  → ByteTrack association → track_id
  → Track Manager (state machine per track)
  → Event Engine (rules on state transitions)
```

## 4.2 Detection Design

- **Model**: YOLOv8n (3.2M params). Pretrained COCO — no training needed for MVP. Export to ONNX (CPU) or NCNN (Raspberry Pi) for 2–3× speedup.
- **Class whitelist**, not all 80 COCO classes — reduces noise and event spam. Map proxies honestly: COCO has no "projector"; use `tv`/`laptop` as stand-ins in the demo, or fine-tune later (future work).
- **Confidence policy (two thresholds)**:
  - `conf_detect = 0.35` — minimum to be considered at all.
  - `conf_event = 0.55` — a track must have reached this at least once (its `best_conf`) before any event is emitted from it. This kills flicker-false-positives while still letting ByteTrack use low-conf boxes for association (that's ByteTrack's core trick).
- **Minimum track life**: a track must have ≥ `min_hits = 5` detections before it is "confirmed". Unconfirmed tracks that die never produce events.

## 4.3 Frame Sampling

| Stream FPS | Process every | Effective FPS | Rationale |
|---|---|---|---|
| 30 | 6th frame | 5 | Pi 4/CPU can sustain ~3–6 FPS with YOLOv8n-NCNN |
| 30 | 10th frame | 3 | Safe setting for Pi 4 |

Rules:
- Sample by **wall-clock** (process a frame if `now - last_processed ≥ 1/target_fps`), not by frame count — robust to camera FPS drift.
- Always `grab()` every frame and decode only sampled ones (prevents RTSP buffer lag).
- Keep a **ring buffer** of the last ~15 s of *sampled, downscaled* frames (e.g., 45 frames @ 3 FPS, 640px wide ≈ 15 MB RAM) for evidence clips.

## 4.4 Tracking & Object IDs

- **ByteTrack** (via `model.track(persist=True, tracker="bytetrack.yaml")`): two-stage association — high-conf boxes matched first (IoU + Kalman prediction), then low-conf boxes rescue occluded tracks. No appearance model needed → fast on CPU. DeepSORT would add a ReID CNN per object per frame — unnecessary cost for fixed cameras at MVP scale.
- **ID semantics**: `track_id` is unique **per camera per edge-agent run**. Global ID = `{camera_id}:{run_id}:{track_id}`. Cross-camera identity is explicitly out of scope for MVP (stated limitation; future: appearance embeddings).
- **Track state machine**:

```
          det matched              ≥ min_hits
NEW ───────────────────▶ TENTATIVE ───────────▶ CONFIRMED ──┐
 │ unmatched > 2 frames      │                     │        │ matched again
 ▼                           ▼  unmatched          ▼        │ within grace
DISCARDED                DISCARDED            MISSING ◀─────┘
                                                 │ unmatched > lost_timeout (30 s)
                                                 ▼
                                               LOST  → fires object_last_seen
```

- **Track history** kept in memory per track (and summarized to DB): `first_seen_ts, last_seen_ts, class, best_conf, hit_count, bbox_history (last N centroids), best_frame (jpg), last_frame (jpg)`. Centroid history enables movement events and direction ("moving toward the door").

## 4.5 From Detections to Meaning — the Conceptual Jump

This is the slide that separates ECHO from "a YOLO app":

| Level | Data | Example |
|---|---|---|
| Pixels | frame | 921,600 numbers |
| Detection | class+box, one instant | "laptop @ (412,310), conf 0.81" — *forgotten next frame* |
| Track | identity over time | "laptop #47, visible 16:12:03 → 16:12:43, moved left→door" |
| **Event** | **semantic fact** | **"A laptop was last seen near the door of the Seminar Hall at 16:12:43"** |
| Memory | indexed events | queryable forever |

Detections are *perception*; tracks are *short-term memory*; events are *episodic long-term memory*. ECHO persists the top layer only — small, meaningful, searchable.

---

# PHASE 5 — EVENT ENGINE

## 5.1 Universal Event Schema

Every event, regardless of type, is one JSON object:

```json
{
  "event_id": "evt_01J9FXK3QZ8R",            // ULID: sortable by time, unique
  "event_type": "object_last_seen",           // enum, see 5.2
  "object": {
    "class": "laptop",
    "attributes": {"dominant_color": "black"} // good-to-have
  },
  "track_id": "cam_02:r7:47",
  "timestamp": "2026-10-01T16:12:43+05:30",   // when the event became true
  "time_range": {"start": "...16:12:03", "end": "...16:12:43"},  // null for instant events
  "location": {
    "camera_id": "cam_02",
    "camera_name": "Seminar Hall",
    "zone": "near_door",                      // null if zones not configured
    "bbox": [412, 310, 118, 96],              // x,y,w,h in last frame
    "position_hint": "left side of view"      // derived from bbox centroid
  },
  "confidence": 0.81,                         // best detection conf of the track
  "evidence": [
    {"kind": "frame",      "path": "evidence/2026-10-01/evt_01J9FXK3QZ8R_best.jpg"},
    {"kind": "frame_last", "path": "evidence/2026-10-01/evt_01J9FXK3QZ8R_last.jpg"},
    {"kind": "clip",       "path": "evidence/2026-10-01/evt_01J9FXK3QZ8R.mp4"}   // good-to-have
  ],
  "metadata": {
    "hit_count": 118, "person_count": null,
    "related_sensor": null, "engine_rule": "track_lost_v1", "schema_version": 1
  },
  "description": ""   // filled by backend (Phase 7), then embedded
}
```

Design notes:
- **ULID event_id** — lexicographically time-sortable, collision-free across edge nodes without coordination.
- `timestamp` vs `time_range`: "last_seen" is an instant; "crowd_formed" has duration.
- `position_hint` is cheap (bbox centroid → thirds of the frame: left/center/right × top/middle/bottom) but makes descriptions far more useful ("near the left side" beats raw pixels).

## 5.2 Event Type Catalog and Trigger Rules

| event_type | Trigger rule (edge) | timestamp | Key metadata |
|---|---|---|---|
| `object_appeared` | Track reaches CONFIRMED (≥5 hits, best_conf ≥ 0.55) | first_seen of track | class, entry zone |
| `object_last_seen` | CONFIRMED track unmatched for `lost_timeout = 30 s` | last matched detection time | last bbox, direction of last movement |
| `object_moved` | Centroid displacement > 25% of frame width within track, after ≥10 s stationary | time movement started | from_zone → to_zone, displacement px |
| `object_stationary` | (optional) no displacement > 5% for 5 min | start of stillness | duration — enables "unattended bag" |
| `crowd_formed` | `count(person tracks CONFIRMED) ≥ N` (N=4 for demo) sustained ≥ `T=10 s`; hysteresis: dissolves at ≤ N−2 | moment threshold crossed | person_count, peak_count |
| `crowd_dispersed` | count ≤ N−2 sustained 10 s after a crowd_formed | moment dissolved | duration of crowd |
| `zone_entry` / `zone_exit` | Track centroid crosses a configured polygon boundary (point-in-polygon test per frame) | crossing time | zone name, direction |
| `person_entered` / `person_exited` | zone_entry/exit specialization for class=person on a "door" zone | crossing time | direction in/out |
| `sensor_event` | MQTT message from IoT sensor (door open, PIR) | sensor ts | sensor_id, raw value |
| `object_disappearance` (alias of last_seen with flag) | last_seen where the last movement direction crosses an exit zone | last seen | `exited_via` zone |

Anti-spam rules (critical in practice):
- **Debounce**: same (camera, class, zone) event type cannot repeat within 60 s — merge into the previous event (update `time_range.end`, `peak_count`).
- **Flap suppression**: a track that is LOST and a same-class track reappears with IoU > 0.5 within 10 s → treat as the *same* track resumed (cancel the pending last_seen).
- **Crowd hysteresis** (≥N to form, ≤N−2 to disperse) prevents oscillation around the threshold.

## 5.3 Event Engine Implementation Shape

```python
# edge/event_engine.py (conceptual)
class EventEngine:
    def __init__(self, rules: list[Rule], ring_buffer, uplink): ...
    def on_frame(self, tracks: list[TrackState], ts): 
        for rule in self.rules:            # each rule is a small class
            for event in rule.evaluate(tracks, ts):
                event.evidence = self.ring_buffer.snapshot(event)
                self.uplink.send(event)

# rules: AppearRule, LastSeenRule, CrowdRule, ZoneRule — each ~40 lines,
# each independently unit-testable with synthetic track states.
```

Rules are plain Python classes evaluated each processed frame — no ML needed, fully explainable ("the event exists because rule X's condition held"), which judges appreciate.

## 5.4 Worked Example Descriptions (what gets embedded later)

- `object_last_seen` → *"A black laptop was last seen on the left side of the Seminar Hall (camera cam_02) at 4:12 PM on Wednesday, October 1."*
- `crowd_formed` → *"A crowd of 6 people formed near the entrance of the Auditorium (camera cam_01) at 9:41 AM and stayed for 4 minutes."*
- `zone_exit` → *"A person carried out through the door zone of Lab 2 (camera cam_03) at 6:05 PM."*

Deterministic templates per event_type — no LLM in the write path (cheap, reproducible, hallucination-free).
