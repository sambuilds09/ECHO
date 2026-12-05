# ECHO — Phase 3: System Architecture

## 3.1 High-Level Architecture

```
┌─────────────────────────────── PHYSICAL WORLD ───────────────────────────────┐
│   Rooms, corridors, labs — objects, people, movement                         │
└──────────────┬────────────────────────────────────────────┬──────────────────┘
               │                                            │
      ┌────────▼─────────┐                        ┌─────────▼─────────┐
      │  CAMERAS         │                        │  IoT SENSORS      │
      │  USB / RTSP / Pi │                        │  PIR / door reed  │
      └────────┬─────────┘                        │  (ESP32)          │
               │ frames                           └─────────┬─────────┘
┌──────────────▼───────────────────────────────┐            │ MQTT
│              EDGE NODE (Pi/Jetson/laptop)    │            │ sensors/{id}/event
│  ┌─────────────┐  ┌──────────┐  ┌─────────┐  │            │
│  │ Frame       │→ │ YOLOv8n  │→ │ByteTrack│  │            │
│  │ Sampler     │  │ Detector │  │ Tracker │  │            │
│  │ (2–5 FPS)   │  └──────────┘  └────┬────┘  │            │
│  └─────────────┘                     │       │            │
│                       ┌──────────────▼────┐  │            │
│                       │ Track Manager     │  │            │
│                       │ (state per track) │  │            │
│                       └──────────────┬────┘  │            │
│      ┌──────────────┐ ┌──────────────▼────┐  │            │
│      │ Frame Ring   │ │ EVENT ENGINE      │  │            │
│      │ Buffer       │→│ rules → events    │  │            │
│      │ (evidence)   │ │ + evidence frames │  │            │
│      └──────────────┘ └──────────────┬────┘  │            │
└──────────────────────────────────────┼───────┘            │
                 events (JSON) + evidence JPEGs             │
                 HTTP POST (MVP) / MQTT (v2)                │
┌──────────────────────────────────────▼────────────────────▼──────────────────┐
│                          BACKEND SERVER (FastAPI)                            │
│  ┌────────────────┐   ┌─────────────────┐   ┌──────────────────────────┐     │
│  │ Ingest API     │ → │ Event Processor │ → │ Description Generator    │     │
│  │ /api/ingest    │   │ validate/enrich │   │ "A laptop was last seen  │     │
│  └────────────────┘   └───────┬─────────┘   │  near the door of Lab 2  │     │
│                               │             │  at 16:12 on Wednesday"  │     │
│                               │             └───────────┬──────────────┘     │
│                    ┌──────────▼─────────┐   ┌───────────▼──────────────┐     │
│                    │ PostgreSQL         │   │ Embedder (MiniLM)        │     │
│                    │ cameras, tracks,   │   │ 384-d vector             │     │
│                    │ events, evidence   │   └───────────┬──────────────┘     │
│                    └──────────▲─────────┘   ┌───────────▼──────────────┐     │
│                               │             │ Qdrant (vectors+payload) │     │
│                               │             └───────────▲──────────────┘     │
│  ┌─────────────────────────────────────────────────────┐│                    │
│  │ QUERY ENGINE  /api/search                           ││                    │
│  │ parse NL → filters + semantic text ──────────────────┘                    │
│  │ SQL filter ∩ vector search → fuse → rank → evidence │                     │
│  └───────────────────────────▲─────────────────────────┘                     │
│  ┌──────────────┐            │                                               │
│  │ Evidence     │  static /evidence/*.jpg|.mp4                               │
│  │ Store (FS)   │                                                            │
│  └──────────────┘            │                                               │
└──────────────────────────────┼───────────────────────────────────────────────┘
                               │ REST / JSON
                   ┌───────────▼────────────┐
                   │   REACT DASHBOARD      │
                   │ search · timeline ·    │
                   │ evidence · live view   │
                   └────────────────────────┘
```

## 3.2 Component Responsibilities

### A. Capture Layer
- **Cameras**: USB webcam (MVP), RTSP IP camera, or Pi Camera. Each camera has a registered `camera_id` and `location` (e.g., `cam_01` = "Seminar Hall – facing stage").
- **IoT sensors** (good-to-have): ESP32 + PIR/door sensor publishing JSON to MQTT topic `echo/sensors/{sensor_id}`. Sensor events corroborate visual events (door opened ↔ object left room).

### B. Edge Node (the "SEE + UNDERSTAND (part 1)" layer)
Runs as a single Python process (`edge_agent`):
1. **Frame Sampler** — reads the stream, keeps only every k-th frame (target 2–5 FPS processed). Full FPS is unnecessary: objects don't teleport between 200 ms frames.
2. **Detector** — YOLOv8n ONNX/NCNN. Outputs `[class, confidence, bbox]` per frame.
3. **Tracker (ByteTrack)** — associates detections across frames → persistent `track_id` per physical object instance *within this camera*.
4. **Track Manager** — in-memory state per track: first_seen, last_seen, bbox history, hit count, best (highest-confidence) frame.
5. **Event Engine (edge half)** — rules fire events from track state transitions (appear/disappear/crowd/zone). Attaches evidence: crops + annotated full frame from the **ring buffer** (last ~15 s of frames in RAM).
6. **Uplink** — sends compact JSON events + JPEG evidence to the backend. **Key bandwidth claim for judges:** raw video @ 720p ≈ 2–4 Mbps continuous; ECHO uplink ≈ a few KB per *event* — a 100–1000× reduction, because video stays at the edge and only *meaning* travels.

### C. Backend (the "REMEMBER + SEARCH" layer)
- **Ingest API** — receives events, validates schema (Pydantic), de-duplicates (same track flapping), stores evidence files.
- **Event Processor** — enriches events: resolves camera→location, merges with sensor events in a ±10 s window, updates the `tracks` table ("last known position of object class X").
- **Description Generator** — deterministic template producing a natural-language sentence per event (this is what gets embedded — see Phase 7).
- **Embedder** — Sentence-Transformers `all-MiniLM-L6-v2` → 384-d vector.
- **Storage** — PostgreSQL (facts, relations, time ranges) + Qdrant (semantic vectors with payload mirror of key filter fields) + filesystem (JPEG/MP4 evidence; DB stores paths only — never store blobs in Postgres).
- **Query Engine** — the heart of ECHO's "SEARCH": NL → (filters, semantic text, query intent) → hybrid retrieval → fusion → ranked, evidence-attached results. Detailed in Phase 7.

### D. Frontend (the "SHOW EVIDENCE" layer)
React SPA talking only to the FastAPI REST API. Views: Search, Timeline, Event detail (evidence frame + metadata), Object history, Live snapshot, System status.

## 3.3 Data Flow — One Concrete Trace

1. 16:12:03 — YOLO on `cam_02` detects `laptop` (conf 0.81); ByteTrack assigns `track 47`.
2. Track 47 is updated for 40 s, then no detections for 90 consecutive frames (≈30 s) → Track Manager marks it LOST.
3. Event Engine fires `object_last_seen`: `{object: laptop, track_id: 47, camera: cam_02, ts: 16:12:43, last_bbox: ..., confidence: 0.81}` + best frame + last frame from ring buffer.
4. Edge POSTs `/api/ingest/event` (multipart: JSON + 2 JPEGs).
5. Backend stores evidence files, inserts rows into `events` + `evidence`, generates description: *"A laptop was last seen in the Seminar Hall (camera cam_02) near the center of the room at 4:12 PM on Wednesday, 1 October."*
6. Description embedded → upserted to Qdrant with payload `{event_id, event_type, object_class, camera_id, ts}`.
7. Later, user asks *"where was the laptop last seen?"* → Query Engine → filters `{object_class: laptop, event_type: object_last_seen, order: ts desc}` + vector similarity → event 6 ranked first → response includes evidence URL → React renders the frame with the bounding box.

## 3.4 Why This Architecture (design decisions)

- **Edge/backend split**: inference near the camera (latency + bandwidth); memory and search centralized (one source of truth). In the demo, "edge" can honestly be a laptop process — the *separation of roles* is the architecture.
- **Events, not frames, as the unit of storage**: ~50–500 events/day/camera vs 1.3M frames/day — this is what makes "remembering everything" tractable.
- **HTTP for MVP, MQTT as v2**: HTTP multipart is debuggable and sufficient for 2 cameras; MQTT earns its place when there are many edge nodes/sensors (QoS, pub/sub fan-in). Don't cargo-cult the broker on day 1.
- **Hybrid storage**: SQL answers *exact* constraints (time ranges, camera, type); vectors answer *fuzzy meaning* ("projector" ≈ "the device used for presentations"). Neither alone suffices — see Phase 7.
- **Modularity**: each box communicates via JSON contracts → any component can be swapped (YOLOv8→YOLO11, Qdrant→FAISS, rules→LLM parser) without touching the others.
