# Running ECHO

## Windows PowerShell (verified CPU virtual environment)

From `D:\ECHO`, start the backend and edge agent in separate terminals:

```powershell
.\run_echo.ps1 backend
.\run_echo.ps1 edge --sim
```

For live camera or video processing, replace `--sim` with normal edge-agent
arguments, such as `--camera 0 --camera-id cam_01`. This launcher pins both
processes to `backend\.venv\Scripts\python.exe`; historical video processing
runs in the backend process and uses the same interpreter.

## Quick start (Linux / macOS)

On Windows, use the pinned PowerShell commands above. Do not start the backend
with generic `python` or `python3` commands; those may select the global Python
installation instead of ECHO's CPU virtual environment.

```bash
# 1. backend deps
pip install -r backend/requirements.txt
pip install model2vec            # optional: better embeddings (tiny, no torch)

# 2. start the backend (serves API + built dashboard on :8000)
cd backend && python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000

# 3. populate memory with the simulated campus scenario (separate terminal)
cd edge && python3 edge_agent.py --sim

# 4. open http://localhost:8000 and ask:
#    "Where was the projector last seen?"
```

## Frontend development

```bash
cd frontend
npm install
npm run dev        # dev server with /api proxy to :8000
npm run build      # outputs frontend/webdist, served by FastAPI at /
```

## MODEL mode — real camera / video file / RTSP

```bash
pip install ultralytics opencv-python     # YOLOv8n + ByteTrack (CPU is fine)
cd edge
# USB webcam:
python3 edge_agent.py --camera 0 --camera-id cam_01 --camera-name "Auditorium Entrance"
# Video file (same pipeline, great for testing without hardware):
python3 edge_agent.py --camera ../data/test_video.mp4 --camera-id cam_03
# RTSP/IP camera (credentials are redacted before API responses/logs):
python3 edge_agent.py --camera rtsp://user:pass@ip/stream --camera-id cam_02
# ESP32-CAM HTTP JPEG capture endpoint (heavy AI stays on laptop):
python3 edge_agent.py --camera http://192.168.1.80/capture --camera-id cam_04
# Remote backend:
python3 edge_agent.py --camera 0 --backend http://<server>:8000
```

Everything is configurable via env (see `.env.example`): `CAMERA_SOURCE`,
`CAMERA_NAME`, `YOLO_MODEL`, `YOLO_CONFIDENCE`, `COMPUTE_DEVICE` (auto/cpu/cuda),
`PROCESS_FPS` (camera may capture 30 FPS; AI processes ~5), `LOST_TIMEOUT`.

MODEL mode adds to the dashboard: live MJPEG video with bounding boxes,
track IDs and confidences, per-camera FPS/resolution/connection state, and
automatic reconnect with an honest "reconnecting" badge when the camera drops.
Camera frames stay on your machines — nothing is sent to external services.

The simulated and real detectors implement the same interface
(`frames() -> (ts, frame, [(track_id, Detection)])`), so the entire
event/memory/search pipeline is identical in both modes.

## DEMO_MODE vs MODEL_MODE

ECHO reports its detector mode on the Status page and as a topbar badge:

- **DEMO** — events come from the deterministic simulation (`edge_agent.py --sim`).
  Works with no GPU, no camera, no internet. The UI clearly labels this; simulated
  data is never presented as real surveillance footage.
- **MODEL** — events come from live YOLOv8n + ByteTrack inference
  (`edge_agent.py --camera 0 ...`). The edge agent registers its camera with
  `mode: model`; the badge switches to "LIVE · MODEL MODE".
- **MIXED** — some cameras simulated, some live (shown as DEMO-leaning badge).

The mode is per-camera and decided by how the edge agent was started — no code
changes needed to switch.

## Configuration (.env)

Copy `.env.example` to `.env` in the project root and uncomment what you need
(`ECHO_DATABASE_URL`, `ECHO_DATA_DIR`, `ECHO_VECTOR_BACKEND`, `ECHO_QDRANT_URL`,
`ECHO_API_KEY`). Real environment variables always override `.env`.
Never commit a real `.env`.

## Production storage (optional)

```bash
# PostgreSQL instead of SQLite:
export ECHO_DATABASE_URL=postgresql+psycopg://echo:echo@localhost:5432/echo
# Qdrant instead of the in-process vector store:
export ECHO_VECTOR_BACKEND=qdrant
export ECHO_QDRANT_URL=http://localhost:6333
pip install 'psycopg[binary]' qdrant-client
```

## Useful endpoints

| What | Where |
|---|---|
| Dashboard | `GET /` |
| API docs (Swagger) | `GET /docs` |
| NL search | `POST /api/search {"query": "..."}` |
| Events | `GET /api/events?type=&object=&camera=` |
| Object history | `GET /api/objects/laptop/history` |
| System status | `GET /api/system/status` |
| Learn baseline | `POST /api/memory/baselines/learn` |
| Compare baseline | `POST /api/memory/baselines/{id}/compare` |
| Ingest observation | `POST /api/memory/observations/ingest` |
| Reality replay diff | `POST /api/replay/diff` |
| Protection objects | `GET /api/protection/objects` / `PATCH /api/protection/objects/{id}` |
| Protection alerts | `GET /api/protection/alerts` |
| Memory graph | `GET /api/graph` |
| What-If physical sim | `POST /api/whatif/simulate` |
| Rebuild vector index | `python3 backend/scripts/reindex.py` |

## Reset the demo

```bash
rm -rf data/ edge/outbox_*.db
# restart backend, re-run: python3 edge/edge_agent.py --sim
```
