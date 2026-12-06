# ECHO Feature Matrix

| Feature | Frontend | API | Backend data | Edge/ML | Status |
|---|---|---|---|---|---|
| Natural-language search | Search tab | `POST /api/search`, import-scoped search | Events, observations, person tracks | Query parser and hybrid SQL/vector | Needs end-to-end validation |
| Historical import | People & Video tab | `/api/videos/import/*` | `video_recordings`, observations, person tracks | YOLOv8n, ByteTrack, OpenCV | Implemented; summary and edge cases need repair |
| Live camera | Live View tab | camera/live/snapshot/stream, ingest routes | cameras, snapshots, recordings | Edge agent, YOLO, ByteTrack | Implemented; hardware-dependent |
| Live recording | People & Video / Live tabs | `/api/recordings/*` | `video_recordings`, frame timestamps | OpenCV MP4 writer | Needs automated validation |
| Person tracking | People & Video tab | `/api/person-tracking/*` | person track/point/interaction tables | Session PersonTracker | Implemented; privacy-preserving |
| Baselines | Baselines & Replay tab | `/api/memory/baselines/*` | baselines and baseline objects | Observation matching | Implemented; matching edge cases need validation |
| Observations | Baselines, replay, media | `/api/memory/observations/*` | observations, physical objects | Snapshot/detection ingestion | Implemented |
| Protection | Protection & Graph tab | `/api/protection/*` | zones, physical objects, alerts | Observation-based rules | Implemented; false-positive validation needed |
| Graph | Protection & Graph tab | `/api/graph*` | graph nodes/edges | Stored evidence-derived rebuild | Implemented |
| Replay/timeline | Baselines & Replay / Memory | `/api/replay/*`, `/api/events` | observations, events, alerts | Stored diff logic | Implemented; recording scope needs validation |
| Media manager | Media Manager tab | `/api/media/*` | evidence, observation and image files | Safe file cleanup | Implemented |
| What-if | Intelligence tab | `/api/whatif*` | baseline/protection state read-only | Simulation only | Implemented |
| System status | Status tab | `/api/system/status` | database counts, camera state | Component health | Implemented |
| Event model | Intelligence/status | `/api/model/*` | optional joblib model | ML sequence classifier | Optional |

