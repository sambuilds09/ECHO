# Run ECHO on Your Local Machine (localhost)

The project is fully self-contained. You only need **Python 3.10+**.
(Node.js is NOT required — the React dashboard is pre-built in `frontend/webdist/`.)

---

## Step 1 — Get the project onto your machine

Download the `echo-project` folder from this workspace (or copy it via USB/git).
Open a terminal **inside the `echo-project` folder**.

## Step 2 — Install Python dependencies

**Windows (PowerShell or CMD):**
```bat
python -m venv venv
venv\Scripts\activate
pip install fastapi "uvicorn[standard]" "sqlalchemy>=2.0" python-multipart pillow numpy requests
pip install model2vec
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install fastapi "uvicorn[standard]" "sqlalchemy>=2.0" python-multipart pillow numpy requests
pip install model2vec
```

`model2vec` is optional but recommended (~30 MB, real semantic embeddings, no GPU/torch).
Without it ECHO still works using the built-in hashing embedder.

## Step 3 — Start the backend (Terminal 1)

```bash
cd backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Leave this running. It serves BOTH the API and the dashboard.

## Step 4 — Fill the memory (Terminal 2)

Option A — **simulated demo scenario** (no camera needed):
```bash
cd edge
python edge_agent.py --sim
```
Takes ~5 seconds. Replays a deterministic scripted 100-minute campus session
(laptop taken, projector carried out, backpack left, crowd forming) through the
full pipeline. The dashboard shows a clear **DEMO MODE** badge for simulated data.

Option B — **real webcam** (laptop camera or USB cam):
```bash
pip install ultralytics opencv-python     # one-time, downloads YOLOv8n (~6 MB)
cd edge
python edge_agent.py --camera 0 --camera-id cam_01 --camera-name "My Room"
# no webcam? test the identical pipeline with a video file:
python edge_agent.py --camera ../data/test_video.mp4 --camera-id cam_03
```
Walk in front of the camera with a bag/laptop/phone. Place an object, wait,
remove it — ~30 s later an `object_last_seen` event appears. Ctrl+C to stop.

## Step 5 — Open the dashboard

Browser → **http://localhost:8000**

Try:
- "Where was the projector last seen?"  → answer + frame + ▶ evidence clip
- "where is my bag"
- "When did a crowd form near the auditorium?"
- "where was the elephant last seen"   → honest "no memory" refusal

API docs (Swagger): http://localhost:8000/docs

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found (Windows) | use `py` instead of `python`, or install from python.org (tick "Add to PATH") |
| Port 8000 busy | `--port 8080`, then open http://localhost:8080 and run edge with `--backend http://127.0.0.1:8080` |
| `edge_agent.py --sim` says connection refused | start the backend first (Step 3), keep it running |
| Dashboard loads but search returns nothing | you skipped Step 4 — the memory is empty; run the sim |
| Webcam mode: `cv2` error on Linux | `sudo apt install python3-opencv libgl1` or `pip install opencv-python-headless` |
| Reset everything | stop backend, delete `data/` folder and `edge/outbox_*.db`, restart from Step 3 |

## Running the test suite

```bash
pip install pytest httpx
python -m pytest edge/tests backend/tests -q      # expected: 42 passed
```

## Demo on two machines (edge + server, like the real deployment)

1. Machine A (server): Step 3 with `--host 0.0.0.0`, note its IP, allow port 8000 in the firewall.
2. Machine B (edge, with webcam): `python edge_agent.py --camera 0 --camera-id cam_01 --backend http://<A's-IP>:8000`
3. Any phone/laptop on the same Wi-Fi: open `http://<A's-IP>:8000`.

Unplug the network mid-run and reconnect — the SQLite outbox re-delivers every
event. That's a great judge demo of edge resilience.
