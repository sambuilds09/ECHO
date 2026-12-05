# ECHO — Phase 9 & 10: Edge AI and FastAPI Backend

---

# PHASE 9 — EDGE AI

## 9.1 Expected Workload (per camera)

- Decode 720p stream, sample to 2–5 FPS.
- YOLOv8n @ 640×640 per sampled frame.
- ByteTrack (negligible: Kalman + IoU, pure CPU, <2 ms).
- Rule evaluation + ring buffer (negligible).
- JPEG encode on events only.

## 9.2 Raspberry Pi vs NVIDIA Jetson

| Criterion | Raspberry Pi 4/5 (4–8 GB) | Jetson (Nano / Orin Nano) |
|---|---|---|
| Compute | 4× ARM CPU, no usable GPU for inference | CUDA GPU (128 cores Nano → 1024 Orin) |
| YOLOv8n realistic FPS | Pi 4: ~2–4 FPS (NCNN, 640px); Pi 5: ~5–8 FPS | Nano: ~10–15 FPS (TensorRT FP16); Orin Nano: 30+ FPS |
| Model format | NCNN or ONNX-int8 | TensorRT engine |
| Power | 5–7 W | 10–25 W |
| Cost (approx) | ₹4–8k | ₹15k (used Nano) – ₹45k (Orin) |
| Ecosystem pain | easy | JetPack/CUDA version juggling |
| Verdict for ECHO MVP | **Sufficient** — pipeline is designed for 2–5 FPS | Needed only for >2 cameras per node, bigger models, or action recognition |

**Recommendation:** Pi 4/5 with YOLOv8n-NCNN at 3 FPS **is enough** for the MVP, and is the honest budget choice. If a Jetson is available, use it and report the FPS headroom. **For the demo, a laptop running the identical `edge_agent` process is architecturally honest** — the split is logical, not physical; say so openly.

Why low FPS is fine (judge-ready argument): ECHO's job is *event memory*, not collision avoidance. A projector being carried out is visible for 5–15 s → at 3 FPS that's 15–45 detection opportunities. ByteTrack tolerates gaps. Latency budget: event fires ≤ 30 s after the object disappears (the lost-timeout) — perfectly acceptable for retrospective search.

## 9.3 What Runs Where, and Why

| Edge (per camera) | Backend (central) |
|---|---|
| Decode, sample, detect, track | Event validation, enrichment, dedup |
| Event rule evaluation | Description generation + embedding |
| Evidence capture (frames/clips from ring buffer) | PostgreSQL + Qdrant + evidence store |
| Local buffering & retry queue when network is down | Query engine, API, dashboard serving |

Rationale: (1) **bandwidth** — events are KBs, video is Mbps; (2) **latency** — detection near sensor; (3) **privacy** — raw video never leaves the room by default; (4) **robustness** — edge queues events on disk (`sqlite` outbox) and re-sends when the backend returns → no data loss on Wi-Fi drops.

Network requirements: ordinary Wi-Fi suffices. Steady state < 10 kbps; event bursts ~100–500 KB (JPEGs), clip upload ~1–3 MB. MQTT QoS 1 (v2) gives at-least-once delivery; HTTP retry loop achieves the same in MVP.

---

# PHASE 10 — BACKEND DESIGN (FastAPI)

## 10.1 Repository / Folder Structure (monorepo)

```
echo/
├── edge/                          # runs on Pi/Jetson/laptop
│   ├── edge_agent.py              # main loop (capture→detect→track→events→uplink)
│   ├── config.yaml                # camera_id, stream_url, fps, thresholds, backend_url
│   ├── detector.py                # YOLO wrapper (ultralytics / onnx / ncnn)
│   ├── track_manager.py           # track state machine
│   ├── event_engine.py            # Rule base class + rule registry
│   ├── rules/
│   │   ├── appear.py  last_seen.py  crowd.py  zones.py
│   ├── ring_buffer.py             # evidence frame buffer + clip writer
│   ├── uplink.py                  # HTTP POST w/ sqlite outbox retry
│   └── tests/
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI app factory, routers, static mount
│   │   ├── config.py              # pydantic-settings (DB URLs, paths)
│   │   ├── api/
│   │   │   ├── ingest.py          # POST /api/ingest/event
│   │   │   ├── search.py          # POST /api/search
│   │   │   ├── events.py          # GET  /api/events, /api/events/{id}
│   │   │   ├── objects.py         # GET  /api/objects/{class}/history
│   │   │   ├── cameras.py         # GET  /api/cameras, snapshot
│   │   │   └── system.py          # GET  /api/system/status
│   │   ├── models/                # SQLAlchemy ORM (camera, track, event, evidence)
│   │   ├── schemas/               # Pydantic request/response models
│   │   ├── services/
│   │   │   ├── event_processor.py # validate, dedup, enrich, persist, index
│   │   │   ├── describer.py       # event → sentence templates
│   │   │   ├── embedder.py        # MiniLM singleton
│   │   │   ├── vector_store.py    # VectorStore interface + QdrantImpl/FaissImpl
│   │   │   ├── query_parser.py    # tier1 rules (+ tier2 LLM optional)
│   │   │   ├── search_service.py  # hybrid retrieve + RRF + rank
│   │   │   └── evidence_store.py  # file save/path logic
│   │   └── db.py                  # engine/session
│   ├── alembic/                   # migrations
│   ├── scripts/reindex_qdrant.py  # rebuild index from Postgres
│   ├── tests/
│   └── docker-compose.yml         # postgres + qdrant (+ mosquitto v2)
├── frontend/                      # React (Vite)
└── docs/
```

## 10.2 API Endpoints

| Method & path | Purpose | Request → Response |
|---|---|---|
| `POST /api/ingest/event` | Edge → backend event upload | multipart: `event` JSON part + evidence file parts → `{event_id, status: "stored"\|"merged"}` |
| `POST /api/search` | NL query | `{"query": "...", "limit": 10}` → answer contract (Phase 8.4) + `parsed` debug block |
| `GET /api/events?type=&object=&camera=&from=&to=&page=` | Timeline/browse | paginated event list (with thumbnail URLs) |
| `GET /api/events/{event_id}` | Event detail | full event + evidence array + related events (same track) |
| `GET /api/objects/{class}/history?from=&to=` | Object history view | chronological events for a class, grouped by track |
| `GET /api/cameras` / `GET /api/cameras/{id}/snapshot` | Camera registry / latest frame | list; JPEG (edge posts a snapshot every ~5 s to `POST /api/ingest/snapshot`) |
| `GET /api/system/status` | Health | `{db, qdrant, cameras:[{id, last_event_ts, last_snapshot_ts, online}] , counts}` |
| `GET /evidence/...` | Static evidence files | JPEG/MP4 |

Design notes:
- **Live view without streaming infra**: the edge posts a JPEG snapshot every 5 s; the UI polls it. True WebRTC/HLS streaming is out of MVP scope — say so; "near-live snapshot" is enough to prove the camera is watching.
- `POST /api/search` logs to `queries_log` → you get metrics (latency, hit rate) for the report *for free*.
- Pydantic schemas validate the edge payload (`schema_version` field future-proofs it).

## 10.3 Ingest Processing Sequence

```
POST /api/ingest/event
 → Pydantic validate
 → dedup check (same track_uid + event_type within 60 s? → merge, return "merged")
 → evidence_store.save(files)                  # paths
 → enrich: camera name/zone lookup; sensor correlation (±10 s window)
 → describer.render(event)                     # sentence
 → INSERT events + evidence  (one transaction)
 → embedder.encode(description) → qdrant.upsert(payload mirror)
 → 201 {event_id}
```

Embedding is done synchronously in MVP (MiniLM = ~10 ms on CPU; event rate is low). If it ever lags: FastAPI `BackgroundTasks` — not Celery (Rule 3).

## 10.4 Key Implementation Notes

- `embedder` and the YOLO model are **singletons** loaded at startup (`lifespan` handler) — never per-request.
- All services depend on **interfaces** (`VectorStore`, `Describer`, `QueryParser`) → swap implementations without touching routes; also makes unit tests trivial with fakes.
- `docker-compose.yml`: `postgres:16`, `qdrant/qdrant:latest`, volumes for data; backend runs on host during development (simpler GPU/file access), containerized later.
- Auth: single static API key header for ingest (`X-Echo-Key`) in MVP; real auth is future work — state it.
