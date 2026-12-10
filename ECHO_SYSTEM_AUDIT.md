# ECHO System Audit

## Repository map

| Area | Implementation |
|---|---|
| Backend | FastAPI in `backend/app`; SQLAlchemy SQLite/PostgreSQL models in `backend/app/models.py`; migrations at startup |
| API | Main router plus memory, media, person/video routers under `backend/app/api` |
| Detection | Ultralytics YOLOv8n + ByteTrack in `edge/detector.py` |
| Edge | Webcam/RTSP/file/ESP32 agents and uplink in `edge/*.py` |
| Tracking | Edge track state and session-scoped person tracker in `edge/track_manager.py` and `edge/person_tracker.py` |
| Import | Streaming upload and background processing in `backend/app/services/video_import_service.py` |
| Live recording | OpenCV writer and synchronized frames in `backend/app/services/recording_service.py` |
| Memory | Baselines, observations and object identity in `backend/app/services/memory_service.py` |
| Protection | Zones, persistent objects and alerts in `backend/app/services/protection_service.py` |
| Graph/replay/search | `graph_service.py`, `replay_service.py`, `search_service.py` |
| Frontend | React/Vite dashboard in `frontend/src`; production build in `frontend/webdist` |
| Database | Default `data/echo.db`; separate edge outbox SQLite files |

## Runtime

- Backend virtual environment: `backend/.venv`, Python 3.12.10.
- Existing environment includes FastAPI, SQLAlchemy, Ultralytics 8.4.227, OpenCV 5.1.0, PyTorch 2.15.0 CPU-only.
- `pytest` is not installed in the backend virtual environment, although tests and README reference it.
- Node/Vite frontend build currently succeeds.
- Default database and media directories use the repository `data/` directory.
- `.env` sets CPU, COCO mode, all COCO classes and 5 processing FPS.

## API registration

- Main `/api` router includes memory, media and person/video routers.
- `/openapi.json`, `/api/system/status`, `/api/search`, `/api/videos/import`, `/api/recordings`, and person-tracking routes are registered.
- Some mutating/ingest routes are unauthenticated even though other destructive operations require `X-Echo-Key`; authentication consistency needs review.
- Static evidence and snapshot mounts are registered.

## Detection and tracking

- YOLOv8n weight files exist at repository root and backend/edge locations.
- The edge detector defaults to all COCO classes and is not globally whitelisted.
- YOLO/ByteTrack is reused by historical import and edge processing.
- ByteTrack track IDs are used as session-local tracker IDs, not persistent identities.
- Person IDs are session-scoped and no facial recognition or cross-camera matching is implemented.

## Historical import

- Upload is streamed in 1 MB chunks, limited by `ECHO_MAX_UPLOAD_MB`, extension-checked and probed with OpenCV.
- Processing is streamed through OpenCV and is run in a daemon thread.
- Separate imported camera IDs and session IDs are created per recording.
- Reprocessing purges recording-scoped observations, people and physical objects.
- Processing status, cancellation and recovery fields exist.
- The implementation does not currently return a complete real analysis summary (detection counts, evidence count, duration and warnings).

## Live pipeline

- Live frame ingestion, camera registry, snapshot and MJPEG routes exist.
- Recording start/stop appends JPEG frames to MP4 and maintains timestamps.
- Live person ingestion depends on edge agent payloads.
- Reconnection health is represented by edge heartbeat metadata.

## Disconnected or duplicated modules

- `edge/everyday_detector.py` is a specialized/fusion extension but may be absent in some detector modes.
- Demo/simulation modules are separate from real YOLO processing and must remain explicitly labeled.
- The prebuilt frontend bundle is served by FastAPI but source/build output can diverge until `npm run build`.
- Edge outbox SQLite databases are side storage used only by the edge agent; they do not replace the backend database.

## Initial identified risks

1. `pytest` and test extras are missing from the backend environment.
2. Authentication is inconsistent across mutating routes.
3. Uploading observation data and search are not protected consistently.
4. Some processing completion states are set without validating whether usable detections/evidence were produced.
5. Cross-recording graph or timeline filters need verification.
6. Imported evidence currently uses observation JPEG snapshots; frame files are not separate evidence records and zero-detection completion semantics need tightening.
7. Person exit events at EOF use synthetic timestamps beyond the last frame (`+10 s`) and can falsely imply entry/exit timing.
8. Person exit handling can mark a person left based on 6 seconds between processed samples, rather than original frame continuity.

