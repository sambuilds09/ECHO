# ECHO — Phase 1 & 2: Problem Definition and MVP

---

# PHASE 1 — PROBLEM DEFINITION

## 1.1 The Exact Problem

**Physical spaces generate enormous amounts of visual data, but that data is not *queryable*.**

A typical college campus with 20 cameras recording at 15 FPS produces roughly **25 million frames per day**. Today, the only way to answer a question like *"Where was the projector last seen?"* is for a human to:

1. Guess which cameras might have seen it.
2. Guess the time window.
3. Manually scrub hours of footage at 2×–8× speed.
4. Hope they don't blink at the wrong moment.

This process takes **hours of human time per query**, scales linearly with footage duration, and fails completely if the person guesses the wrong camera or time window.

**Formal problem statement:**

> Continuous camera/sensor observation of physical spaces produces raw pixel streams, not knowledge. There is no persistent, structured, searchable *memory* of what happened, where, and when. Consequently, retrospective questions about the physical world ("where is X?", "when did Y happen?") require expensive manual video review, which is slow, error-prone, and unscalable.

ECHO reframes the problem: **turn observation into memory, and memory into answers.**

## 1.2 Target Users

| User | Typical question | Current pain |
|---|---|---|
| **Campus administrators / facility managers** | "Where was the projector/podium mic last seen?" | Equipment goes missing; manual CCTV review takes hours |
| **Security personnel** | "When did a crowd form near the auditorium?" "Who entered the lab after 8 PM?" | Reactive monitoring only; incidents found after the fact |
| **Lab/inventory in-charge** | "Was the oscilloscope moved out of Lab 2 today?" | Paper registers are unreliable; no visual proof |
| **Event organizers** | "How crowded was the entrance between 9 and 10 AM?" | No historical occupancy data |
| **Ordinary staff/students (lost-and-found)** | "Where did I leave my laptop/bag?" | No system exists at all |

## 1.3 Limitations of Existing Systems

| Existing system | What it does | What it cannot do |
|---|---|---|
| **Conventional CCTV / DVR / NVR** | Records and stores video; playback by time | No understanding of content. Search = human scrubbing. Storage-centric, not knowledge-centric |
| **"Smart" cameras (motion detection)** | Alerts on pixel-level motion | No object identity, no semantics ("motion" ≠ "projector removed"); high false-alarm rate (trees, light changes) |
| **Standalone object detection demos** | Draw boxes on a live stream | **Amnesia**: the instant a frame is processed, the information is gone. No history, no "last seen", no querying the past |
| **VMS platforms with analytics (e.g., line-crossing, loitering)** | Pre-configured rule alerts | Rules must be defined *before* the event; cannot answer arbitrary retrospective natural-language questions |
| **Enterprise video analytics (Verkada, BriefCam, Milestone + plugins)** | Some searchable analytics | Expensive (lakhs of rupees/camera/year), cloud-locked, proprietary, not NL-query-first, not viable for a college |

## 1.4 Why CCTV Is Insufficient — the Core Argument

CCTV answers **"show me the video at time T on camera C."**
The real question users have is **"tell me when/where event E happened"** — i.e., the *inverse* problem. CCTV provides no index from *meaning* → *time/place*. ECHO builds exactly that index.

Analogy for judges: **CCTV is a hard disk full of unnamed files; ECHO is the search engine on top of it.** The web existed before Google — it just wasn't searchable. Physical-world observation is in its pre-Google state.

## 1.5 ECHO's Unique Value Proposition

> **ECHO converts continuous visual observation into a persistent, semantic, searchable event memory — so that anyone can ask natural-language questions about the physical world and receive evidence-backed answers in seconds instead of hours.**

Five pillars (use this in the pitch):

1. **SEE** — detect objects and people from camera streams (edge AI).
2. **UNDERSTAND** — track identities over time and convert raw detections into semantic *events* ("projector last seen", "crowd formed").
3. **REMEMBER** — store events persistently in structured + vector form; the system never forgets.
4. **SEARCH** — hybrid natural-language search: structured filters + semantic similarity.
5. **SHOW EVIDENCE** — every answer carries a timestamp, camera, location, and the actual frame/clip. **No unsupported claims.**

Key differentiator sentence: *"Every answer ECHO gives is a retrieved fact with visual proof — never a hallucination."*

## 1.6 Realistic Deployment Scenarios

1. **College campus asset tracking (primary demo scenario).** Projectors, laptops, lab equipment move between rooms daily. ECHO answers "Where was the projector last seen?" with the frame showing it being carried out of Seminar Hall at 4:12 PM.
2. **Laboratory security & inventory.** Cameras watch lab benches. Events: equipment appears/disappears, after-hours entry. Query: "Was anything removed from Lab 2 after 6 PM yesterday?"
3. **Event/crowd management.** During a college fest, ECHO logs crowd-formation events per zone. Query: "When did the crowd near the auditorium exceed 15 people?" Useful for safety planning and post-event analysis.
4. **Library / reading-room lost-and-found.** Unattended bags and laptops are logged with last-seen location. Students query a kiosk: "black backpack last seen?"
5. **Small warehouse / stockroom (future commercial angle).** Track pallets/packages; answer "when did the blue crate leave bay 3?" — same pipeline, different object classes.

**Assumptions (state these honestly):**
- Objects are identified at the *class + appearance* level (e.g., "a projector", "a black backpack"), not serial-number level. Re-identifying a *specific* laptop among ten identical ones is a stated limitation / future work (QR-assist or fine-grained ReID).
- Cameras are fixed; locations are defined per-camera (and optionally per-zone within a camera view).
- Privacy: MVP detects "person" as a class; it does **not** do face recognition. Say this proactively — it's a strength, not a weakness.

---

# PHASE 2 — MVP DEFINITION

Design principle: **the MVP must demonstrate the full SEE→UNDERSTAND→REMEMBER→SEARCH→SHOW-EVIDENCE loop end-to-end, on 1–2 cameras, even if each stage is simple.** A shallow full pipeline beats a deep partial one — judges must see a question answered with evidence.

## 2.1 Must-Have (MVP) — buildable by a student team in 4–6 weeks

| # | Feature | Simplest viable implementation |
|---|---|---|
| M1 | **1–2 camera ingestion** | USB webcam / phone RTSP (IP Webcam app) read with OpenCV; 2–5 FPS sampling |
| M2 | **Object detection** | YOLOv8n (nano), pretrained COCO classes: person, laptop, backpack, chair, cell phone, tv (stands in for projector/monitor) |
| M3 | **Object tracking** | ByteTrack (built into Ultralytics `model.track()`) — stable track IDs |
| M4 | **Event generation** | Rule-based event engine: `object_appeared`, `object_last_seen` (track lost), `crowd_formed` (person count ≥ N for T seconds), `zone_entry/exit` (optional) |
| M5 | **Structured storage** | PostgreSQL: cameras, tracks, events, evidence tables |
| M6 | **Vector storage + semantic search** | Each event gets an auto-generated text description → Sentence-Transformers embedding → Qdrant |
| M7 | **NL query pipeline** | Rule-based + lightweight-LLM query parser → structured filters + vector search → fused, ranked results |
| M8 | **Evidence** | Saved JPEG frame (with bounding box) per event; shown with every answer |
| M9 | **React dashboard** | Search box, results list with evidence image/time/camera, event timeline, live feed snapshot |
| M10 | **FastAPI backend** | REST API connecting everything |

**Deliberately excluded from MVP** (say why): multi-camera re-identification (hard research problem), face recognition (privacy + scope), real-time alerting at scale, action recognition, audio.

## 2.2 Good-to-Have (if time permits, weeks 5–6)

- **Short video clips** as evidence (ring buffer of frames → 5–10 s MP4 around the event).
- **MQTT transport** between edge and backend (MVP can POST over HTTP; MQTT is the "proper" architecture — implement if time allows, otherwise present it as the scaling path).
- **One IoT sensor** (PIR motion or door reed switch on ESP32 → MQTT) fused as corroborating evidence ("door opened at 16:11, projector last seen 16:12").
- **Zone polygons** within a camera view ("near the door", "on the desk") for finer location.
- **LLM-composed answer sentence** on top of retrieved results ("The projector was last seen at 4:12 PM on Camera 2 (Seminar Hall)") — strictly grounded in retrieved events.
- **Color attribute extraction** (dominant color of the object crop) so "black backpack" ≠ "red backpack".

## 2.3 Advanced / Future

- Cross-camera object re-identification (appearance embeddings, e.g., OSNet).
- Vision-language models (CLIP) embedding the *image crops* themselves → open-vocabulary search ("person carrying a box").
- Action/activity recognition (fighting, falling, loitering).
- Scaled deployment: Kafka/MQTT fan-in, multiple edge nodes, Kubernetes.
- On-device fine-tuned detector for domain objects (actual projector class instead of "tv" proxy).
- Retention policies, RBAC, audit logs, privacy blurring of faces.

## 2.4 Technology Discipline (Rule 3 compliance)

| Kept | Why |
|---|---|
| YOLOv8n + ByteTrack (Ultralytics) | One dependency gives detection *and* tracking; nano model runs on CPU/Pi |
| PostgreSQL | Relational facts (time, camera, track) need SQL filters and joins |
| Qdrant | Simple Docker deploy, payload filters allow hybrid search in one query; FAISS kept as fallback (no server needed) |
| Sentence-Transformers `all-MiniLM-L6-v2` | 384-dim, 80 MB, CPU-fast, good enough for event-sentence similarity |
| FastAPI + React | Standard, well-documented, async-friendly |

| Dropped/deferred | Why |
|---|---|
| Kafka, Redis, Celery | One camera at 2–5 FPS does not need them |
| DeepSORT | ByteTrack is simpler (no ReID model needed), already integrated |
| Fine-tuned LLM | A prompt + small instruct model (or rule-based parser) suffices for query parsing |
| Jetson (if budget-limited) | A laptop can play the "edge device" role in the demo honestly |
