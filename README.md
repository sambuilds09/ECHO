# ECHO — Physical World Memory & Intelligence Engine

> **Core loop:** SEE → UNDERSTAND → REMEMBER → SEARCH → REPLAY → PROTECT → SIMULATE
> ECHO converts continuous camera observations into a persistent, searchable, evidence-grounded physical-world memory with adaptive baselines, reality replay, intelligent object protection, a memory graph, and what-if simulation.

---

## 1. Clone the Repository

```bash
git clone <your-repo-url> ECHO
cd ECHO
```

*(Replace `<your-repo-url>` with your GitHub/Git repository URL.)*

---

## 2. Prerequisites

- **Python 3.10+** (tested with Python 3.12)
- **Node.js 18+ & npm** *(optional — only needed if you modify `frontend/src/`; a pre-built dashboard is already served from `frontend/webdist/`)*
- **Webcam / Video File / RTSP / ESP32-CAM** *(optional — DEMO mode runs without any camera or GPU)*

---

## 3. Setup & Installation

### A. Create & Activate a Python Virtual Environment

**Windows (PowerShell):**
```powershell
py -3.12 -m venv backend\.venv
.\backend\.venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```bat
py -3.12 -m venv backend\.venv
backend\.venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### B. Install Python Dependencies

**Backend (required):**
```bash
pip install -r backend/requirements.txt
```

**Edge Agent (required for simulation & uplink):**
```bash
pip install -r edge/requirements.txt
```

**Optional — Real Camera / YOLO / Semantic Embeddings / Tests:**
```bash
pip install ultralytics opencv-python   # real camera / video / RTSP / ESP32-CAM (CPU supported)
pip install model2vec                   # optional lightweight semantic embeddings (~30 MB, no torch)
pip install pytest httpx                # required only for running automated tests
```

### C. Environment Configuration (Optional)

ECHO works out of the box with SQLite (`data/echo.db`) and the local NumPy vector store. To customize ports, API keys, database URL (e.g., PostgreSQL), or Qdrant, copy `.env.example`:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**
```bash
cp .env.example .env
```

> Never commit a real `.env` file with secrets or camera passwords.

---

## 4. Running ECHO

### Windows (PowerShell)

Open two terminals at the `ECHO` project root:

```powershell
.\run_echo.ps1 backend
```

In the second terminal:

```powershell
.\run_echo.ps1 edge --sim
```

For a real camera or video source, pass edge-agent options instead of `--sim`:

```powershell
.\run_echo.ps1 edge --camera 0 --camera-id cam_01 --camera-name "Desk Camera"
```

The launcher pins both processes to `backend\.venv\Scripts\python.exe`.
Historical video processing runs in the backend process and uses the same
interpreter.

### Linux / macOS

Activate the virtual environment before starting the processes.

### Terminal 1 — Start the Backend API + Dashboard

```bash
cd backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- **Dashboard:** http://localhost:8000
- **API Docs (Swagger):** http://localhost:8000/docs

*(Database tables and schema migrations run automatically on startup.)*

### Terminal 2 — Run the Edge Agent

**Option A — DEMO Mode (no camera or GPU required):**
```bash
cd edge
python edge_agent.py --sim
```
Replays the scripted simulation scenario and populates events, evidence frames/clips, and memory graph entries. Simulated observations are clearly labelled **DEMO MODE**.

**Option B — MODEL Mode (real camera / video file / RTSP / ESP32-CAM):**
```bash
cd edge

# USB / built-in webcam:
python edge_agent.py --camera 0 --camera-id cam_01 --camera-name "Desk Camera"

# Local video file:
python edge_agent.py --camera ../data/test_video.mp4 --camera-id cam_03 --loop

# RTSP / IP camera (credentials are redacted in API responses):
python edge_agent.py --camera "rtsp://user:pass@192.168.1.50/stream" --camera-id cam_02

# ESP32-CAM HTTP JPEG capture endpoint (heavy AI runs on the laptop):
python edge_agent.py --camera "http://192.168.1.80/capture" --camera-id cam_04
```

Optional environment overrides for `MODEL` mode:
- `BACKEND_URL` (default `http://127.0.0.1:8000`)
- `ECHO_API_KEY` (default `dev-key`)
- `YOLO_MODEL` (default `yolov8n.pt`)
- `YOLO_CONFIDENCE` (default `0.35`)
- `COMPUTE_DEVICE` (`auto`, `cpu`, or `cuda`)
- `PROCESS_FPS` (default `5`)
- `LOST_TIMEOUT` (default `30.0`), `MIN_HITS` (default `5`)

---

## 5. Frontend Development & Build (Optional)

The FastAPI backend serves the pre-built bundle in `frontend/webdist/` automatically. If you edit files in `frontend/src/`:

```bash
cd frontend
npm install
npm run dev      # Vite dev server with /api proxy to :8000
npm run build    # outputs updated production bundle to frontend/webdist/
```

---

## 6. Running Automated Tests

Each backend test module isolates its own temporary SQLite DB and data directory at import time, so run backend test modules individually alongside the edge suite:

**Windows (PowerShell):**
```powershell
foreach ($t in @(
  "backend/tests/test_api.py",
  "backend/tests/test_event_model.py",
  "backend/tests/test_integration.py",
  "backend/tests/test_intelligence.py",
  "backend/tests/test_live.py",
  "backend/tests/test_parser.py",
  "backend/tests/test_physical_memory.py",
  "backend/tests/test_protection_and_migrations.py",
  "edge/tests"
)) {
  python -m pytest $t -v
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
```

**Linux / macOS (bash):**
```bash
for t in \
  backend/tests/test_api.py \
  backend/tests/test_event_model.py \
  backend/tests/test_integration.py \
  backend/tests/test_intelligence.py \
  backend/tests/test_live.py \
  backend/tests/test_parser.py \
  backend/tests/test_physical_memory.py \
  backend/tests/test_protection_and_migrations.py \
  edge/tests; do
  python3 -m pytest "$t" -v || exit 1
done
```

---

## 7. Utility & Reset Commands

**Rebuild the vector index from SQLite/PostgreSQL:**
```bash
python backend/scripts/reindex.py
```

**Reset local demo data and edge outboxes:**

*Windows (PowerShell):*
```powershell
Remove-Item -Recurse -Force data\evidence, data\snapshots -ErrorAction SilentlyContinue
Remove-Item -Force data\echo.db, data\vectors.npy, data\vectors.jsonl, edge\outbox_*.db -ErrorAction SilentlyContinue
```

*Linux / macOS:*
```bash
rm -rf data/evidence data/snapshots data/echo.db data/vectors.npy data/vectors.jsonl edge/outbox_*.db
```

**Re-train / evaluate the ECHO Event Model (optional, requires `scikit-learn` & `joblib` — see [`ml/README.md`](ml/README.md)):**
```bash
python ml/dataset.py
python ml/train.py
python ml/evaluate.py
```

---

## 8. Key Features & Architecture

- **Adaptive Physical World Memory** (`backend/app/services/memory_service.py`): *Learn This Setup* captures editable, repeatable room/desk/zone baselines with snapshot files, object classes, colors, bounding boxes, and confidences; compares new observations (`MATCHED`/`UNCHANGED`, `MOVED`, `DISAPPEARED`, `APPEARED`).
- **Reality Replay** (`backend/app/services/replay_service.py`): compares observations across time ranges or snapshot pairs with before/after visual evidence and chronological event/observation timelines.
- **Evidence-Backed Physical World Search** (`backend/app/services/query_parser.py`, `backend/app/services/search_service.py`): hybrid SQL + vector + observation search answering queries like *"Where was my laptop last seen?"*, *"What changed on the desk?"*, and *"When was the backpack last detected?"* strictly from stored DB evidence.
- **Intelligent Object Protection** (`backend/app/services/protection_service.py`): per-object `PROTECTED` / `TRACK_ONLY` / `IGNORE` modes, expected zones, multi-frame confirmation, confirmation periods, confidence thresholds, visibility checks, alert cooldowns, and neutral missing/zone-exit alerts (never labeling disappearance as theft).
- **Physical World Memory Graph** (`backend/app/services/graph_service.py`): SQLite/SQLAlchemy graph connecting persistent `PhysicalObject` identities (decoupled from transient tracker IDs), `CAMERA`, `ZONE`, `BASELINE`, `OBSERVATION`, and `EVENT` nodes via `OBSERVED_IN`, `ASSOCIATED_WITH`, `MOVED_TO`, `BEFORE`, and `AFTER` edges.
- **What-If Physical Intelligence** (`backend/app/services/whatif_service.py`): simulates hypothetical object removals, movements, zone exits, and crowd changes against stored baselines and protection rules, always labelled `SIMULATED`.
- **Provenance Discipline**: every response is explicitly labelled `OBSERVED`, `MODEL-DERIVED EVENT`, `POSSIBLE MATCH`, `PREDICTED`, or `SIMULATED` — ECHO never fabricates detections or historical events.

### Architecture Overview

```
PHYSICAL WORLD (USB / Video / RTSP / ESP32-CAM / Simulation)
      │
   EDGE AGENT (YOLOv8n + ByteTrack + TrackState + Event Rules + RingBuffer)
      │  events, snapshots, heartbeats (heavy AI stays on laptop)
      ▼
   FASTAPI BACKEND
      ├── Adaptive Memory & Baselines (snapshots + DB)
      ├── Reality Replay (chronological diff + before/after frames)
      ├── Intelligent Object Protection (multi-frame + zone + cooldown rules)
      ├── Physical World Memory Graph (SQLite/Postgres nodes & edges)
      ├── Hybrid Search (Tier-1 NL Parser + SQL + Vector RRF)
      └── What-If Simulator (SIMULATED-labelled hypothetical rules)
      │
      ▼
   REACT DASHBOARD (frontend/webdist/)
```

---

## 9. Documentation Map

| File | Contents |
|---|---|
| [RUNNING.md](RUNNING.md) | Quick-start guide, endpoint reference, and deployment modes |
| [LOCALHOST.md](LOCALHOST.md) | Single-machine and two-machine local demo walkthrough |
| [ml/README.md](ml/README.md) | ECHO Event Model dataset, training, and evaluation pipeline |
| [docs/01-problem-and-mvp.md](docs/01-problem-and-mvp.md) | Problem definition, MVP scope, and deployment scenarios |
| [docs/02-architecture.md](docs/02-architecture.md) | System architecture and data-flow design |
| [docs/03-vision-and-events.md](docs/03-vision-and-events.md) | Vision pipeline, tracking state machine, and event catalog |
| [docs/04-storage-search-evidence.md](docs/04-storage-search-evidence.md) | Storage schema, hybrid search pipeline, and evidence contract |
| [docs/05-edge-and-backend.md](docs/05-edge-and-backend.md) | Edge vs backend split and FastAPI design |
| [docs/06-frontend.md](docs/06-frontend.md) | React dashboard layout and UX |
| [docs/07-implementation-and-testing.md](docs/07-implementation-and-testing.md) | Milestones and test catalog |
| [docs/08-presentation-innovation-roadmap.md](docs/08-presentation-innovation-roadmap.md) | Presentation guide and roadmap |
