# ECHO — Phase 6, 7 & 8: Database, Semantic Search, Evidence System

---

# PHASE 6 — DATABASE DESIGN

## 6.1 Division of Responsibility

| Information | Lives in | Why |
|---|---|---|
| Cameras, zones, sensors (registry) | PostgreSQL | Relational config, foreign keys |
| Tracks (object lifecycles) | PostgreSQL | Exact time ranges, joins to events |
| **Events — the canonical record** | PostgreSQL | Source of truth; exact filters (time, camera, type, class); transactions |
| Evidence file paths + metadata | PostgreSQL | Must never be lost; joins to events |
| Event **description embeddings** | Qdrant | Approximate nearest-neighbor search on meaning |
| Filterable mirror fields (type/class/camera/ts) | Qdrant **payload** (duplicated) | Lets Qdrant pre-filter during vector search (hybrid in one call) |
| JPEG frames / MP4 clips | Filesystem (`/data/evidence/YYYY-MM-DD/`) | Databases are bad at blobs; serve via static route |

Rule: **Postgres is the truth; Qdrant is an index.** Qdrant can be rebuilt from Postgres at any time (write a `reindex` script — also your disaster recovery story).

## 6.2 PostgreSQL Schema (DDL)

```sql
CREATE TABLE cameras (
    camera_id     TEXT PRIMARY KEY,          -- 'cam_02'
    name          TEXT NOT NULL,             -- 'Seminar Hall'
    location_desc TEXT,                      -- 'First floor, facing stage'
    stream_url    TEXT,
    is_active     BOOLEAN DEFAULT TRUE,
    created_at    TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE zones (
    zone_id    SERIAL PRIMARY KEY,
    camera_id  TEXT REFERENCES cameras(camera_id),
    name       TEXT NOT NULL,                -- 'near_door'
    polygon    JSONB NOT NULL                -- [[x,y],...] normalized 0..1
);

CREATE TABLE sensors (
    sensor_id  TEXT PRIMARY KEY,             -- 'door_lab2'
    kind       TEXT NOT NULL,                -- 'door_reed' | 'pir'
    camera_id  TEXT REFERENCES cameras(camera_id),  -- nearest camera
    name       TEXT
);

CREATE TABLE tracks (
    track_uid     TEXT PRIMARY KEY,          -- 'cam_02:r7:47'
    camera_id     TEXT NOT NULL REFERENCES cameras(camera_id),
    object_class  TEXT NOT NULL,
    attributes    JSONB DEFAULT '{}',        -- {"dominant_color":"black"}
    first_seen    TIMESTAMPTZ NOT NULL,
    last_seen     TIMESTAMPTZ NOT NULL,
    best_conf     REAL NOT NULL,
    hit_count     INT  NOT NULL,
    status        TEXT NOT NULL DEFAULT 'active'  -- active|lost
);
CREATE INDEX idx_tracks_class_lastseen ON tracks(object_class, last_seen DESC);

CREATE TABLE events (
    event_id      TEXT PRIMARY KEY,          -- ULID
    event_type    TEXT NOT NULL,
    object_class  TEXT,                      -- null for sensor/crowd events
    attributes    JSONB DEFAULT '{}',
    track_uid     TEXT REFERENCES tracks(track_uid),
    camera_id     TEXT NOT NULL REFERENCES cameras(camera_id),
    zone          TEXT,
    ts            TIMESTAMPTZ NOT NULL,      -- canonical event time
    ts_start      TIMESTAMPTZ,
    ts_end        TIMESTAMPTZ,
    confidence    REAL,
    bbox          JSONB,                     -- [x,y,w,h]
    position_hint TEXT,
    description   TEXT NOT NULL,             -- the embedded sentence
    metadata      JSONB DEFAULT '{}',
    created_at    TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX idx_events_ts          ON events(ts DESC);
CREATE INDEX idx_events_type_class  ON events(event_type, object_class, ts DESC);
CREATE INDEX idx_events_camera_ts   ON events(camera_id, ts DESC);

CREATE TABLE evidence (
    evidence_id  SERIAL PRIMARY KEY,
    event_id     TEXT NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
    kind         TEXT NOT NULL,              -- 'frame' | 'frame_last' | 'clip'
    file_path    TEXT NOT NULL,
    mime_type    TEXT NOT NULL,
    width        INT, height INT, duration_s REAL,
    created_at   TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX idx_evidence_event ON evidence(event_id);

CREATE TABLE sensor_readings (
    id         BIGSERIAL PRIMARY KEY,
    sensor_id  TEXT REFERENCES sensors(sensor_id),
    ts         TIMESTAMPTZ NOT NULL,
    value      JSONB NOT NULL                -- {"state":"open"}
);

CREATE TABLE queries_log (                   -- great for the demo & evaluation
    id BIGSERIAL PRIMARY KEY,
    query_text TEXT, parsed JSONB, top_event_id TEXT,
    latency_ms INT, ts TIMESTAMPTZ DEFAULT now()
);
```

Relationships: `cameras 1—N tracks 1—N events 1—N evidence`; `cameras 1—N zones`; `sensors N—1 cameras`.

## 6.3 Qdrant Collection

```python
client.create_collection(
    collection_name="echo_events",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)
# point per event:
PointStruct(
    id=uuid5(NAMESPACE, event_id),
    vector=embed(description),              # all-MiniLM-L6-v2
    payload={
        "event_id": "evt_01J9FXK3QZ8R",
        "event_type": "object_last_seen",
        "object_class": "laptop",
        "camera_id": "cam_02",
        "zone": "near_door",
        "ts": 1759316563,                    # unix seconds → range filters
        "description": "A black laptop was last seen ..."
    },
)
```

Payload indexes on `event_type`, `object_class`, `camera_id`, `ts` → filtered ANN search in a single Qdrant call. If Qdrant can't be run (demo-day Docker trouble), fallback = FAISS `IndexFlatIP` + a parallel list of payloads, filtered in Python — identical API surface behind your `VectorStore` interface. **Build that interface from day 1.**

---

# PHASE 7 — SEMANTIC SEARCH PIPELINE

## 7.1 Why Hybrid (not SQL-only, not vectors-only)

- SQL-only fails on vocabulary: user says "projector", DB says "tv"; user says "where did the crowd gather", DB says `crowd_formed`. Exact match misses meaning.
- Vector-only fails on precision: "yesterday after 6 PM" and "camera 2 only" are *hard constraints*; embeddings cannot enforce them, only vaguely prefer them.
- Hybrid: **structured filters guarantee the constraints; vectors rank by meaning within the allowed set.**

## 7.2 Pipeline

```
User query ──▶ 1. Query Understanding (intent + slots)
           ──▶ 2. Entity extraction → canonical values
           ──▶ 3. Build structured filter F  (SQL WHERE / Qdrant payload filter)
           ──▶ 4. Build semantic text S → embed
           ──▶ 5a. Qdrant: ANN(S) under filter F  (top 20)
           ──▶ 5b. Postgres: exact query under F   (top 20 by recency/type)
           ──▶ 6. Fusion (RRF) + intent-aware ranking
           ──▶ 7. Evidence attach (join evidence table)
           ──▶ 8. Answer composer (template or grounded LLM sentence)
```

### Step 1–2: Query Understanding
Two-tier parser (MVP = tier 1 alone is acceptable):

**Tier 1 — deterministic parser** (always runs, zero cost, no network):
- Intent patterns: `last seen|where is|where was` → intent `locate_last`; `when did|what time` → `temporal_lookup`; `crowd|gathering|group of people` → `crowd_query`; `who entered|entry|exit` → `access_query`; else `general_search`.
- Object synonym dictionary (hand-built, ~30 lines): `projector→[tv, laptop]`, `bag→[backpack, handbag, suitcase]`, `phone→[cell phone]`, `computer→[laptop]`.
- Time expressions: `today, yesterday, this morning, after 6 pm, last hour, on Monday` → `[t_start, t_end]` via `dateparser` library.
- Location terms matched against camera/zone names from DB (`"auditorium"` → `camera_id=cam_01`).

**Tier 2 — small LLM parser** (good-to-have): prompt an instruct model to emit strict JSON `{intent, object_terms, event_types, time_range, location_terms}`; validate with Pydantic; **on any failure, fall back to tier 1**. The LLM only *parses* — it never answers from its own knowledge (Rule 10).

### Step 3–4: Filters and semantic text
Parsed form of **"Where was the projector last seen?"**:

```json
{
  "intent": "locate_last",
  "object_terms": ["projector"],
  "mapped_classes": ["tv", "laptop"],
  "event_types": ["object_last_seen", "object_appeared", "object_moved"],
  "time_range": null,
  "camera_ids": null,
  "semantic_text": "projector last seen location"
}
```

Executed as:

```sql
-- 5b: structured arm
SELECT * FROM events
WHERE event_type = 'object_last_seen'
  AND object_class = ANY(ARRAY['tv','laptop'])
ORDER BY ts DESC LIMIT 20;
```

```python
# 5a: semantic arm (one call, filter + ANN together)
qdrant.search(
  collection="echo_events",
  query_vector=embed("projector last seen location"),
  query_filter=Filter(must=[
      FieldCondition(key="event_type", match=MatchAny(any=["object_last_seen","object_moved","object_appeared"])),
  ]),
  limit=20)
```

Note the deliberate asymmetry: the SQL arm is *strict* (class filter), the vector arm is *loose* (no class filter) — so if the synonym map missed a mapping, semantic similarity between "projector" and a description containing "screen/monitor/tv" can still recover it. That asymmetry **is** the robustness of hybrid search.

### Step 6: Fusion & ranking
**Reciprocal Rank Fusion** — simple, parameter-light, well-studied:

```
score(e) = Σ_arms 1 / (60 + rank_arm(e))        # k = 60, standard
```

Then intent-aware adjustment:
- `locate_last` → multiply by recency boost `exp(-age_hours / 72)` and prefer `object_last_seen` type (×1.5).
- `temporal_lookup` / `crowd_query` → no recency boost (user wants *the* occurrence, not the newest); prefer matching event_type.
- Confidence tie-break: ×(0.5 + 0.5·confidence).

### Step 7–8: Evidence + answer
Join `evidence`; compose the answer **from retrieved fields only**:

> "**A tv (likely your projector) was last seen** in the **Seminar Hall (cam_02)**, left side of the room, at **4:12 PM today** (confidence 0.81)." + evidence frame + "View clip".

If top score < threshold → honest fallback: "No matching event found. Nearest results: …" — never fabricate (Rule 7/10).

## 7.3 Worked End-to-End Trace (use this exact slide in the demo)

"Where was the projector last seen?" → intent `locate_last`, classes `[tv,laptop]` → SQL returns evt_A (tv, 16:12) rank 1; Qdrant returns evt_A rank 1 (cos 0.62), evt_B (laptop appeared, 11:05) rank 2 → RRF: evt_A = 1/61+1/61 = 0.0328, evt_B = 1/62 = 0.0161 → recency boost keeps order → evidence joined → answer card with frame.

---

# PHASE 8 — EVIDENCE SYSTEM

## 8.1 Principle
**An answer without evidence is a claim; an answer with a frame is a fact.** Every event stores its evidence at *creation* time (edge), because the moment will never recur. Retrieval never re-processes video.

## 8.2 What Is Captured Per Event (at the edge)

| Artifact | Source | Purpose |
|---|---|---|
| `best.jpg` | highest-confidence frame of the track, bbox drawn | clearest view of the object |
| `last.jpg` | final frame the track matched | the "last seen" moment |
| `clip.mp4` (good-to-have) | ring buffer: 10 s before → 3 s after trigger, written with `cv2.VideoWriter` (mp4v, ~3 FPS) | context: *who* took the laptop |
| crop thumbnail | bbox crop of best frame | compact list-view thumbnail |

Ring buffer makes "video of the past" possible: the trigger fires *after* the interesting moment, so you must already hold recent frames in RAM.

## 8.3 Storage & Serving
- Files: `/data/evidence/YYYY-MM-DD/{event_id}_{kind}.{jpg|mp4}` — date-sharded dirs, trivially archivable; DB stores paths.
- FastAPI: `app.mount("/evidence", StaticFiles(directory="/data/evidence"))`; API responses carry `evidence_url` fields.
- Retention (future): cron deletes clips > 30 days, keeps JPEGs > 90 days, events forever (a few KB each).

## 8.4 Evidence in the Answer Contract

```json
{
  "answer": "A tv was last seen in the Seminar Hall at 4:12 PM.",
  "grounded_on": ["evt_01J9FXK3QZ8R"],
  "results": [{
      "event_id": "evt_01J9FXK3QZ8R",
      "event_type": "object_last_seen",
      "object_class": "tv",
      "ts": "2026-10-01T16:12:43+05:30",
      "camera": {"id": "cam_02", "name": "Seminar Hall"},
      "zone": "near_door",
      "confidence": 0.81,
      "score": 0.92,
      "evidence": [
        {"kind": "frame",      "url": "/evidence/2026-10-01/evt_..._best.jpg"},
        {"kind": "frame_last", "url": "/evidence/2026-10-01/evt_..._last.jpg"},
        {"kind": "clip",       "url": "/evidence/2026-10-01/evt_....mp4"}
      ]
  }]
}
```

`grounded_on` is the audit trail: the UI can show "this answer is based on event X" — your anti-hallucination guarantee made visible to judges.
