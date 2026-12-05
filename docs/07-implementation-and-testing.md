# ECHO — Phase 12 & 13: Implementation Milestones and Testing

---

# PHASE 12 — IMPLEMENTATION MILESTONES

Principle: **every milestone ends with something that runs and can be demoed.** Milestones M1–M4 form the smallest honest ECHO; M5–M8 add intelligence.

## M1 — See & Track (the perception spine)
- **Goal:** webcam → YOLOv8n → ByteTrack → annotated window with stable IDs.
- **Files:** `edge/detector.py`, `edge/edge_agent.py` (loop only), `edge/config.yaml`.
- **Tech:** `ultralytics`, `opencv-python`.
- **Steps:** (1) `pip install ultralytics`; (2) `model.track(source=0, stream=True, persist=True, conf=0.35, classes=[0,24,26,28,63,62,67])`; (3) wall-clock frame sampler; (4) draw boxes + track IDs; (5) print per-frame track table.
- **Test:** walk through frame with a bag → ID stays constant; leave frame 5 s, return → new ID appears (expected; note it).
- **Output:** live window, `tracks.log` of track lifecycles.

## M2 — Remember (events exist)
- **Goal:** track lifecycles become `object_appeared` / `object_last_seen` JSON events with evidence JPEGs — **printed and saved locally** (no backend yet).
- **Files:** `edge/track_manager.py`, `edge/event_engine.py`, `edge/rules/appear.py`, `edge/rules/last_seen.py`, `edge/ring_buffer.py`.
- **Steps:** implement track state machine (Phase 4.4); AppearRule + LastSeenRule with debounce & flap suppression; ring buffer; save `evt_*.json` + `evt_*_best.jpg` to `./out/`.
- **Test:** place a bag in view 30 s, remove it → within 30 s a `object_last_seen` JSON with a JPEG showing the bag appears in `./out/`. Wave the bag at the frame edge (flicker) → **no** event spam.
- **Output:** a directory that is literally a primitive event memory. *This is already demoable.*

## M3 — Central memory (backend + Postgres)
- **Goal:** events flow edge → FastAPI → PostgreSQL; evidence served over HTTP.
- **Files:** `backend/app/{main,db,config}.py`, `models/`, `schemas/`, `api/ingest.py`, `api/events.py`, `services/{event_processor,evidence_store}.py`, `docker-compose.yml`, `edge/uplink.py`.
- **Steps:** compose up postgres; SQLAlchemy models per Phase 6.2; multipart ingest endpoint; uplink with sqlite outbox retry; `GET /api/events` paginated.
- **Test:** run edge 10 min; `curl /api/events` lists events; open evidence URL in browser; kill backend 2 min mid-run → events arrive after restart (outbox works).
- **Output:** persistent queryable memory via REST.

## M4 — Search (the magic moment)
- **Goal:** natural-language query returns the right event + evidence.
- **Files:** `services/{describer,embedder,vector_store,query_parser,search_service}.py`, `api/search.py`, `scripts/reindex_qdrant.py`.
- **Steps:** description templates; MiniLM embedder; Qdrant upsert in ingest path; tier-1 parser (intents, synonyms, dateparser); hybrid search + RRF; answer contract.
- **Test:** seed a real session (walk laptop around, remove it); ask `"where was the laptop last seen?"` via `curl` → correct event top-1 with evidence URL. Ask `"where is my computer?"` → synonym map still finds laptop. Ask about an object never seen → honest "no results".
- **Output:** **ECHO's core loop is complete.** Everything after this is polish.

## M5 — Face of the system (React dashboard)
- **Goal:** Search page + timeline + evidence viewer + live snapshots + status.
- **Files:** `frontend/` per Phase 11; `api/{cameras,system,objects}.py`.
- **Steps:** Vite scaffold; SearchBar→AnswerCard→EvidenceViewer; timeline w/ filters; snapshot polling; status page.
- **Test:** full user journey with zero terminal usage; a non-team-member answers "where was the bag last seen?" unaided in <30 s.
- **Output:** demo-ready UI.

## M6 — Richer understanding (crowd + zones + clips)
- **Goal:** `crowd_formed/dispersed`, zone entry/exit, MP4 evidence clips.
- **Files:** `edge/rules/{crowd,zones}.py`, zone polygons in config + DB, clip writer in `ring_buffer.py`.
- **Test:** 4 teammates cluster in view ≥10 s → one crowd_formed (hysteresis verified by milling around the threshold); clip plays in UI showing the 10 s before a laptop vanished.
- **Output:** the "when did a crowd form near the auditorium?" demo query works.

## M7 — Second camera + (optional) MQTT + sensor
- **Goal:** two cameras with distinct locations; prove multi-camera memory ("it moved from Lab to Seminar Hall" appears as two tracks' events). Optional: mosquitto broker, ESP32 door sensor correlated in event metadata.
- **Test:** carry object cam1→cam2; query returns cam2 last-seen; object history page shows both sightings in order.

## M8 — Hardening + grounded LLM answers (optional) + benchmarks
- **Goal:** demo-proofing: restart resilience, reindex script, latency logging; optional tier-2 LLM parser and grounded answer composer (with tier-1 fallback switch).
- **Test:** full test suite (Phase 13); 20-query benchmark sheet (accuracy@1, latency) → numbers for the report.

---

# PHASE 13 — TESTING

## 13.1 Detection & Tracking

| ID | Test | Method | Pass criterion |
|---|---|---|---|
| DT-1 | Known-object detection | 20 placements of laptop/bag/person at 2–6 m, normal light | ≥90% detected within 2 s |
| DT-2 | Low light | repeat at dusk/lab lights off | documented degradation (expect misses — honest limitation) |
| DT-3 | ID stability | person walks figure-8 for 60 s | ≤2 ID switches |
| DT-4 | Occlusion | object occluded 2–3 s by person passing | track survives (ByteTrack low-conf rescue) |
| DT-5 | FPS under load | 30-min soak on target hardware | sustained ≥ target FPS, no memory growth (check RSS) |
| DT-6 | Confidence gate | hold up a confusing object (e.g., tablet) | no event from any track whose best_conf < 0.55 |

## 13.2 Event Generation

| ID | Test | Pass criterion |
|---|---|---|
| EV-1 | appear → last_seen lifecycle | exactly 1 of each per placement/removal; last_seen ts ≈ removal time ± lost_timeout |
| EV-2 | Flap suppression | wave object at frame edge 30 s | ≤1 appear event, no last_seen spam |
| EV-3 | Debounce/merge | re-place same object twice in 60 s | events merged (time_range extended) |
| EV-4 | Crowd hysteresis | 4 people join/leave repeatedly around threshold | 1 crowd_formed, 1 crowd_dispersed |
| EV-5 | Unit tests on rules | synthetic TrackState sequences in pytest (no camera) | all rules deterministic, CI-runnable |

## 13.3 Storage & Pipeline

| ID | Test | Pass criterion |
|---|---|---|
| ST-1 | Ingest integrity | 100 synthetic events POSTed | 100 rows, all FKs valid, evidence files exist & open |
| ST-2 | Dedup | same event POSTed twice | second returns "merged", 1 row |
| ST-3 | Outage resilience | kill backend 5 min during edge run | 0 lost events after recovery (outbox) |
| ST-4 | Reindex | wipe Qdrant, run reindex script | vector count == event count; search identical |

## 13.4 Semantic Search (build a 20-query gold set)

| ID | Query | Expected |
|---|---|---|
| SS-1 | "Where was the laptop last seen?" | correct event top-1 |
| SS-2 | "where is my computer" (synonym) | laptop event top-1 |
| SS-3 | "When did a crowd form near the auditorium?" | crowd event, correct camera |
| SS-4 | "what happened in the seminar hall after 4 pm" | only cam_02 events, ts > 16:00 |
| SS-5 | "where was the elephant last seen" (absent object) | honest empty answer, no fabrication |
| SS-6 | "backpack yesterday morning" | time filter correct (dateparser) |
| SS-7 | gibberish "asdf qwer" | graceful general_search / empty |
| SS-8 | "who took the projector" (beyond capability) | returns last_seen + exit events with honest framing, no invented person identity |

Metric: **accuracy@1 and accuracy@3 over the gold set** (target ≥80% @3), median latency (target <500 ms). Log via `queries_log`.

## 13.5 Evidence & End-to-End

| ID | Test | Pass criterion |
|---|---|---|
| EB-1 | Every answer has evidence | fuzz 50 queries | 100% of returned results carry ≥1 working evidence URL |
| EB-2 | Evidence correctness | manual review of 20 events | frame actually shows the claimed object (bbox on it) |
| EB-3 | Clip window | remove object, check clip | clip contains the removal moment |
| E2E-1 | Cold start | fresh DB → 15-min live session → 5 queries | all correct, UI only |
| E2E-2 | **Demo rehearsal** | full scripted demo (Phase 14) ×3 | zero intervention needed |

## 13.6 Known Failure Modes (document, don't hide)

1. **Identical objects**: two black laptops → class-level identity only; ECHO answers "a laptop", not "Rahul's laptop". Mitigation: color attributes; future ReID/QR.
2. **COCO class gaps**: real projectors often detected as nothing or as "tv". Mitigation: proxy classes in demo + fine-tuning as future work.
3. **Re-entry = new track**: object leaves and returns → two tracks → "object history" shows two episodes, which is *correct behavior*, but "appeared" count inflates.
4. **Camera blind spots**: no detection → no memory. ECHO can only remember what a camera saw — state it.
5. **Lost-timeout latency**: "last seen" is known only 30 s after the fact, by design.
6. **Lighting/motion blur**: fast carrying of small objects at 3 FPS can be missed; mitigation: camera placement at chokepoints (doors).
