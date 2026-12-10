# ECHO Advanced Human Activity Recognition — CPU-Only Architecture Audit

**Audit status:** Read-only  
**Date:** 2026-12-09  
**Project:** `D:\ECHO`  
**Implementation status:** No source code, dependencies, models, database data, or configuration was modified.

## 1. Executive summary

ECHO already implements the infrastructure needed to build a privacy-preserving activity-recognition layer:

- FastAPI backend with SQLite/PostgreSQL-compatible SQLAlchemy models.
- Edge processing for USB cameras, video files, RTSP/HTTP sources, and simulated cameras.
- Ultralytics YOLOv8n object/person detection with configurable `640`-default image size and `PROCESS_FPS`.
- Ultralytics ByteTrack integration for detection tracking.
- Session-scoped person tracking (`Person #1`, `Person #2`, ...) with occlusion reassociation.
- Historical imported-video processing with per-video isolation and synchronized offsets.
- Live local recording with frame timestamps.
- Observations, person track points, person-object interactions, evidence frames, replay, and natural-language search.
- React frontend components for person tracking, evidence, recording playback, replay, and search.

ECHO does **not** implement activity/action recognition. Existing detections are object classes and person boxes, not activities. There is no pose estimator, temporal activity classifier, hand/body-part classifier, activity event table, activity search parser, or activity timeline.

The strongest current CPU-only baseline is a staged implementation:

1. Add activity event storage linked to `PersonSessionTrack`, recording/session, and evidence.
2. Integrate a lightweight pose estimator only after tracking reliability is restored.
3. Start with a small, robust basic-action set such as standing, walking, running, sitting, bending, and UNKNOWN.
4. Use sampled temporal windows rather than activity inference on every frame.
5. Use an explicit object/person interaction module for phone use, eating/drinking, carrying, and hand-to-mouth actions.

The measured local environment is CPU-only:

- Intel i5-8250U, 8 logical processors, 4 cores.
- 8,074 MB visible memory and 1,779 MB free at measurement time.
- Python 3.11.9.
- Torch 2.14.1+cpu; CUDA false.
- Ultralytics 8.4.171.
- OpenCV 4.10.0.
- NumPy 1.26.4.
- SQLAlchemy 2.0.41.
- FastAPI 0.142.2.

Actual local measurement using bundled Ultralytics image, YOLOv8n, 640-pixel input, and CPU:

- 10 YOLO detections completed in 2.100 seconds.
- Effective detection throughput: approximately 4.762 frames/second.
- Process RSS: 366.6 MB.
- CPU utilization over the interval: 132.1%.
- CPU torch threads: 7.

This was a detection-only measurement. The ByteTrack attempt failed because the installed LAP `_lapjv` native module is blocked by Application Control in this environment. A targeted test run confirmed the same issue:

- 7 tests passed.
- 1 test failed.
- Failure: `lapjv` DLL could not load because an Application Control policy blocked the file.

Therefore, existing live/historical ByteTrack behavior is **not currently verified in this environment** and may require runtime-policy remediation before activity work begins.

## 2. Existing architecture map

### Backend

- Framework: FastAPI.
- Entry point: [`backend/app/main.py`](/D:/ECHO/backend/app/main.py)
  - Runs migrations.
  - Registers API routes.
  - Mounts evidence and snapshot directories.
  - Serves the React build.
- Database setup: [`backend/app/db.py`](/D:/ECHO/backend/app/db.py)
- ORM models: [`backend/app/models.py`](/D:/ECHO/backend/app/models.py)
- Idempotent migrations: [`backend/app/migrations.py`](/D:/ECHO/backend/app/migrations.py)
- API routes: [`backend/app/api/routes.py`](/D:/ECHO/backend/app/api/routes.py)
- Person/recording routes: [`backend/app/api/person_routes.py`](/D:/ECHO/backend/app/api/person_routes.py)

### Edge agent

- Entry point: [`edge/edge_agent.py`](/D:/ECHO/edge/edge_agent.py)
  - Supports `--sim`, `--camera`, `--loop`, `--process-fps`, and `--record`.
  - Runs one pipeline: capture -> detect -> track -> event rules -> evidence -> uplink.
- Detector and ByteTrack wrapper: [`edge/detector.py`](/D:/ECHO/edge/detector.py), class `YoloByteTrackDetector`.
- Camera source: [`edge/camera_source.py`](/D:/ECHO/edge/camera_source.py), class `CameraSource`.
- Session person tracker: [`edge/person_tracker.py`](/D:/ECHO/edge/person_tracker.py), class `PersonSessionTracker`.
- Generic track lifecycle: [`edge/track_manager.py`](/D:/ECHO/edge/track_manager.py), class `TrackManager`.
- Event engine: [`edge/event_engine.py`](/D:/ECHO/edge/event_engine.py), class `EventEngine`.
- Live annotation: [`edge/live_view.py`](/D:/ECHO/edge/live_view.py).
- Uplink/outbox: [`edge/uplink.py`](/D:/ECHO/edge/uplink.py), class `Uplink`.

### Historical video pipeline

- Upload/probe/storage: [`backend/app/services/video_import_service.py`](/D:/ECHO/backend/app/services/video_import_service.py).
- Frame sampler and tracker adapter: [`edge/video_processor.py`](/D:/ECHO/edge/video_processor.py), function `iter_imported_video_frames`.
- Default import processing FPS: 2.0, configurable with `ECHO_IMPORT_PROCESS_FPS`.
- Processing is streaming and maintains per-video recording/session scope.
- User-supplied capture timestamps are preserved; missing timestamps remain explicitly relative/unverified.
- Output includes observations, person tracks, track points, interactions, sampled timestamps, and evidence JPEGs.

### Live recording pipeline

- Live MP4/local frame recording: [`backend/app/services/recording_service.py`](/D:/ECHO/backend/app/services/recording_service.py).
- Frame/snapshot ingestion: [`backend/app/api/routes.py`](/D:/ECHO/backend/app/api/routes.py).
- Live MJPEG registry: [`backend/app/services/live_registry.py`](/D:/ECHO/backend/app/services/live_registry.py).
- Live edge snapshots run at 4 FPS in the main agent; AI processing defaults to 5 FPS for camera sources.
- Local live-frame buffer is explicitly bounded to 600 frames in `_ActiveWriter`.

### Search and frontend

- Natural-language parser: [`backend/app/services/query_parser.py`](/D:/ECHO/backend/app/services/query_parser.py), function `parse`.
- Hybrid SQL/vector search: [`backend/app/services/search_service.py`](/D:/ECHO/backend/app/services/search_service.py).
- Replay: [`backend/app/services/replay_service.py`](/D:/ECHO/backend/app/services/replay_service.py).
- Search UI: [`frontend/src/components/SearchPage.jsx`](/D:/ECHO/frontend/src/components/SearchPage.jsx).
- Person/evidence/video UI: [`frontend/src/components/PersonMemoryPage.jsx`](/D:/ECHO/frontend/src/components/PersonMemoryPage.jsx).
- Replay UI: [`frontend/src/components/BaselinesReplayPage.jsx`](/D:/ECHO/frontend/src/components/BaselinesReplayPage.jsx).

## 3. Implemented versus missing functionality

| Capability | Classification | Evidence |
|---|---|---|
| FastAPI backend entry point | IMPLEMENTED AND VERIFIED | [`backend/app/main.py`](/D:/ECHO/backend/app/main.py), app startup inspected and migrations/tests exercised |
| Edge camera/video entry points | IMPLEMENTED AND VERIFIED | [`edge/edge_agent.py`](/D:/ECHO/edge/edge_agent.py), CLI and pipeline inspected |
| YOLOv8n COCO detection | IMPLEMENTED AND VERIFIED | [`edge/detector.py`](/D:/ECHO/edge/detector.py), local model and CPU detection benchmark |
| ByteTrack implementation | IMPLEMENTED BUT NOT VERIFIED | `YoloByteTrackDetector.track_frame` calls `tracker="bytetrack.yaml"`; local LAP `_lapjv` import is blocked |
| Hybrid/specialized object model mode | PARTIALLY IMPLEMENTED | Dual-model fusion exists in [`edge/everyday_detector.py`](/D:/ECHO/edge/everyday_detector.py); no specialized weights in the repository were verified |
| Session person IDs and occlusion reassociation | IMPLEMENTED AND VERIFIED | [`edge/person_tracker.py`](/D:/ECHO/edge/person_tracker.py); person tracker tests passed |
| Person tracking database | IMPLEMENTED AND VERIFIED | `PersonSessionTrack` and `PersonTrackPoint` in [`backend/app/models.py`](/D:/ECHO/backend/app/models.py) |
| Cross-camera identity merging | NOT IMPLEMENTED | Explicitly prohibited and absent; labels are session/camera scoped |
| Facial/biometric identification | NOT IMPLEMENTED | Explicitly absent; person tracker uses motion, size, and torso color |
| Historical video import | IMPLEMENTED AND VERIFIED | [`backend/app/services/video_import_service.py`](/D:/ECHO/backend/app/services/video_import_service.py), targeted tests passed |
| Native timestamp offset synchronization | IMPLEMENTED AND VERIFIED | `video_offset_s`, `frame_timestamps_json`, `/frame?t=...`, and player seek code |
| Live camera processing | IMPLEMENTED AND VERIFIED at source level | [`edge/edge_agent.py`](/D:/ECHO/edge/edge_agent.py); ByteTrack runtime verification is blocked |
| Live local video recording | IMPLEMENTED AND VERIFIED | [`backend/app/services/recording_service.py`](/D:/ECHO/backend/app/services/recording_service.py) |
| Evidence frame storage | IMPLEMENTED AND VERIFIED | `Evidence`, `Observation.snapshot_path`, recording frame extraction |
| Event temporal fields | IMPLEMENTED AND VERIFIED | `Event.ts_start`, `Event.ts_end`, and evidence relationships |
| Person-object interactions | PARTIALLY IMPLEMENTED | `PersonObjectInteraction` exists, but proximity alone remains `UNVERIFIED`; no action semantics |
| Natural-language object search | IMPLEMENTED AND VERIFIED | [`backend/app/services/query_parser.py`](/D:/ECHO/backend/app/services/query_parser.py) and search service |
| Activity-class search | NOT IMPLEMENTED | Parser has no activity intent/classes |
| Pose estimation | NOT IMPLEMENTED | No pose/keypoint implementation found |
| Activity event model | NOT IMPLEMENTED | No activity/action table or fields found |
| Temporal action recognition | NOT IMPLEMENTED | No temporal windows or action classifier found |
| Dedicated action-recognition training | NOT IMPLEMENTED | ML modules concern object/event detection, not human actions |

## 4. Activity-by-activity feasibility matrix

`Temporal?` is mandatory unless explicitly marked no. Ordinary-CCTV reliability is qualitative.

| Activity | Current support | Pose needed | Temporal needed | Object/context needed | Dedicated model/data likely | Ordinary-CCTV challenge |
|---|---:|---:|---:|---:|---:|---|
| Walking | Not recognized; only person motion/trajectory can imply movement | Helpful | Yes | No | Pose temporal baseline or trained sequence model | Low camera angles, partial occlusion, slow/nonwalking motion, crowd contamination |
| Running | Not recognized; motion speed could be a weak heuristic | Helpful | Yes | No | Likely | Speed is camera-scale and perspective dependent; false positives at rapid object/panning motion |
| Standing | Not recognized; person box height/aspect is weak evidence | Helpful | Some | No | Pose temporal baseline or trained sequence model | Sitting/still ambiguity, short crops, tiny persons |
| Sitting | Not recognized | Yes/strongly | Yes | Chair/desk improves | Likely | Chair occlusion and partial bodies make pose unreliable |
| Lying down | Not recognized | Yes | Yes | No | Likely | Beds/floors, low resolution, unusual camera angles, fall confusion |
| Falling | Not recognized | Strongly | Yes | No | Dedicated temporal model useful | Most important false positives: crouching, bending, sitting, picking up objects |
| Eating | Not recognized | Strongly | Yes | Plate/food/utensil helps | Dedicated model/data | Long occlusion, food hidden, similar hand-to-mouth actions |
| Drinking | Not recognized | Strongly | Yes | Cup/bottle highly useful | Dedicated model/data | Bottle and hand regions small; similar phone/hand-to-mouth movements |
| Using a phone | Not recognized | Helpful | Yes | Phone detection helps | Hybrid + likely labeled sequences | Cell phone is small and often occluded; posture can resemble eating/reading |
| Reading | Not recognized | Helpful | Yes | Book/tablet helps | Dedicated model/data | Reading and writing have similar static poses; lighting and page/camera angle |
| Writing | Not recognized | Helpful | Yes | Pen/paper/table helps | Dedicated model/data | Fine hand motion is not visible in ordinary CCTV |
| Working at a desk | Not recognized | Helpful | Yes | Desk/laptop helps | Hybrid model/data | Huge contextual variability; desk stationary and laptop views differ |
| Raising a hand | Not recognized | Yes | Yes | No | Pose temporal model | Low resolution and hands merged with body or clothing |
| Waving | Not recognized | Yes | Yes | No | Dedicated temporal model | Repetitive motion can be confused with pointing or gesture noise |
| Bending | Not recognized | Yes | Yes | Context helps for picking up | Dedicated temporal model useful | Crouching/sitting/fall can have similar keypoints |
| Picking up an object | Not recognized | Yes | Yes | Object strongly needed | Dedicated model/data | Track loss and object/person association ambiguity |
| Carrying an object | Not recognized | Helpful | Yes | Object strongly needed | Hybrid/dedicated data | Self-occlusion, bags/boxes, objects held close to body |
| Hand-to-mouth movement | Not recognized | Strongly | Yes | Food/cup/phone improves | Dedicated data | Short, recurring motions are easy to confuse |
| Interacting with another person | Not recognized | Helpful | Yes | Other-person associations | Temporal social-interaction model/data | Crossing paths, proximity, and crowded scenes create false interactions |

For walking/running/standing/sitting, center/foot movement and pose are still probabilistic evidence, not facts. Ambiguous classes must return `UNKNOWN`.

## 5. CPU model strategy comparison

No benchmark numbers should be assumed for approaches not yet installed or measured.

| Approach | CPU feasibility | Estimated memory | Temporal window | Implementation complexity | Key limits |
|---|---|---|---|---|---|
| A. Lightweight pose estimation | Possible, but requires an additional model | Estimate: tens to low hundreds of MB beyond YOLO | Generally per sampled frame | Medium; keypoint tracking and extraction | Keypoints fail in partial/low-resolution poses; model license/runtime must be checked |
| B. Pose-keypoint temporal classification | Feasible at low CPU if pose extraction is already efficient | Estimate: small model footprint plus ring buffers | 1–3+ seconds; tune per class | Medium; windowing, smoothing, calibration | Pose quality determines ceiling; track drift creates bad sequences |
| C. Lightweight video action recognition | CPU feasible with aggressive sampling, but more expensive than pose-temporal classification | Estimate: hundreds of MB or more depending on model | 1–16 seconds | High; clip preprocessing and queues | Frame crops dominate memory; lower quality in distant/crowded CCTV |
| D. Hybrid pose + object/context recognition | Most practical staged design, but inference adds latency | Pose/object models share existing COCO model where possible | 1–10+ seconds | High; association and fusion | Object misdetections and interaction association can dominate errors |

The existing YOLO/ByteTrack CPU design should remain the primary detection path initially. On this measured machine, detection alone at 640 pixels reached about 4.76 FPS with 366.6 MB RSS. ByteTrack's native dependency currently prevented a realistic end-to-end benchmark.

Recommended operational posture:

- Detection/tracking: 5 FPS live default, 2 FPS historical default.
- Activity pose classification: 2–5 sampled FPS or fixed windows, not full 30 FPS.
- Temporal sequence inference: at 2–5 FPS for basic activities.
- Fine-grained actions: use 1–3 inference windows/second initially only.
- Resize pose/activity crops to the smallest supported input rather than reprocessing full frames.
- Use bounded per-track buffers and bounded inference queues.
- Explicitly drop stale frames and avoid increasing latency with unbounded backlog.
- Never let pose/action inference block person detection, tracking, snapshot delivery, or recording.

## 6. Database and event architecture proposal

The existing schema can support the foundations, but it is missing activity fields and should not overload object interactions as activity events.

Existing useful structures:

- `Camera`: camera scope.
- `VideoRecording`: live/imported recording scope, timestamps, duration, offsets.
- `PersonSessionTrack`: session-local person label, recording, status, timestamps.
- `PersonTrackPoint`: track frame boxes, confidence, zone, offset.
- `Observation`: recorded scene snapshot and video offset.
- `Event`: generic event with `ts`, `ts_start`, `ts_end`, `track_uid`, `confidence`, and evidence.
- `Evidence`: frame/clip storage attached to an event.
- `PersonObjectInteraction`: conservative person/object association.

Future schema suggestion:

```text
ActivityEvent
- activity_event_id
- person_uid                     # required, links existing PersonSessionTrack
- recording_id                   # required when recorded/imported
- session_id                     # required
- camera_id
- activity                       # canonical activity or UNKNOWN
- status                         # STARTED | CONTINUED | ENDED
- ts_start
- ts_end
- confidence
- source_model
- source_model_version
- evidence_status
- evidence_frame_refs_json
- evidence_offsets_json
- track_point_ids_json
- object_context_json
- ambiguous_candidates_json
- created_ts
```

Important extensions:

- Add `recording_id` and `session_id` to activity events even if generic `Event` is retained for compatibility.
- Add frame/offset references rather than embedding evidence bytes.
- Add a calibrated confidence field and policy threshold metadata.
- Keep `UNKNOWN` as a first-class activity value.
- Add `replaced_by_event_id` or a state revision if activity transitions are corrected.
- Preserve the raw class candidates and a brief reason; do not collapse uncertainty.

Occlusion behavior:

- Mark the track `OCCLUDED`; activity inference should hold the last confirmed state rather than immediately emit a transition.
- Resume only after minimum reacquisition frames or an explicit continuity check.
- End an activity only after confirmed absence from the track or at a recording boundary.
- Never infer identity from torso color; it is only brief reassociation assistance.

## 7. Historical and live integration design

### Shared module

Both live and historical code can share an activity inference service as long as it receives:

- `PersonSessionTrack` or person UID.
- Per-frame keypoints or a stable crop buffer.
- Bounded sequence frames.
- Recording/session/camera IDs.
- Native wall-clock timestamp or video offset.

The current historical pipeline already feeds real frames into `PersonSessionTracker` and stores person track points. Live processing feeds the same person tracker after each detection frame.

### Historical synchronization

- Use `video_offset_s` as the primary native playback coordinate.
- Translate it to wall-clock `ts = start_ts + offset_s` only when `capture_ts_source` is `user_provided`.
- For unverified relative footage, display `+offset_s` and never present it as an original wall-clock time.
- Store `frame_index`, offset, and timestamp on activity evidence.
- `/api/recordings/{recording_id}/frame?t={offset}` is the existing synchronization mechanism.
- Activity transition start/end can be mapped to native video and highlighted on the timeline.

### Live bounded processing

- Keep detection/tracking on the main edge loop.
- Run activity inference on a bounded latest-state queue.
- At most one activity inference task per track or batch.
- Drop stale/duplicate windows after a bounded timeout.
- Continue tracking while activity inference is late.
- Use separate workers or threads/processes only if CPU affinity and memory remain controlled.
- Start with a queue depth of 1 or 2 windows per track and a system-wide queue cap.

### Sampling

- Detection/tracking can remain at 5 FPS live and 2 FPS historical.
- Activity windows should be evaluated at 2–5 FPS for basic motion/posture.
- Fine-grained hand actions should only run on promising tracks, crops, or object-near-person candidates.
- Every frame should not trigger pose/action inference.

## 8. Advanced activity search

Existing components that can be extended:

- `ParsedQuery` can add activity intent and activity terms.
- `_sql_arm` can query activity events alongside or instead of generic events.
- `_observation_candidates` can include person/zone/object context.
- `PersonMemoryPage` can show activity transitions and evidence.
- `PersonTrackPoint` and observation frame URLs provide evidence lookup.
- The existing provenance convention can label activity results as `MODEL-DERIVED EVENT`.

Example translation:

- “Find people who were running.” -> activity filter `running`, recording/camera/time scope, minimum confidence.
- “Find someone sitting near the entrance.” -> activity `sitting` plus zone `entrance`.
- “Eating between two timestamps.” -> activity filter plus native timestamp or recording offset range.
- “Show when Person #2 started walking.” -> person UID/label plus activity transition `STARTED`, sorted by timestamp.
- “People using phones.” -> `phone` context plus pose/action evidence.
- “Show evidence” -> activity event frame/clip references.
- “Activity transitions for one person” -> ordered `ActivityEvent` rows.

Search must return an `UNKNOWN` or insufficient-evidence answer rather than force guessing. Candidate/ambiguous labels should remain separate from verified transitions.

## 9. Dataset and evaluation strategy

### Required classes

Recommended minimum first set:

- `UNKNOWN`
- `walking`
- `running`
- `standing`
- `sitting`
- `bending`
- `lying_down`
- `falling`

Fine-grained second set:

- `eating`
- `drinking`
- `using_phone`
- `reading`
- `writing`
- `working_at_desk`
- `raising_hand`
- `waving`
- `picking_up_object`
- `carrying_object`
- `hand_to_mouth`
- `interacting_with_person`

### Annotation format

Annotate person-track clips rather than only single frames:

- Source video/session/recording ID.
- Native frame index and wall-clock/offset timestamp.
- Person track UID or temporary Person #n.
- Activity label.
- `ts_start`, `ts_end`.
- Keyframe or interval frame number.
- Bounding box for each person, optional keypoints.
- Object context and relationship.
- Confidence/ambiguity annotation.
- Camera angle, lighting, crowd density, and occlusion metadata.

Unknown/ambiguous intervals must be labelled `UNKNOWN` or excluded from positive labels, not silently assigned to a class.

### Splits

- Split by source/session/recording, never by random frames.
- Keep all clips from the same source and nearby temporal episodes together.
- Use `train`, `validation`, and `test` as disjoint source groups.
- Report both matched-frame and whole-clip/window metrics.
- Include unseen cameras and unseen people in test whenever possible.

### Diversity

- Multiple camera angles and heights.
- Day/night, shadows, indoor/outdoor, IR, glare, and blur.
- Dense and sparse scenes.
- Sitting, standing, and walking by varied body sizes.
- Partial occlusion and prolonged occlusion.
- Small/distant persons.
- Cross-camera and repeated same-person appearances should remain separate sessions.

### Temporal windows

- Walking/running/standing/sitting: begin with 16–32 frames, tune to 1–3 seconds at 5 FPS.
- Falling/bending/picking up: use 32–64 frames or 1–3 seconds to capture the transition.
- Eating/drinking/phone/reading/writing: use longer windows, likely 48–96 frames or 4–10 seconds.
- Report per-window performance and per-transition performance.

### Metrics

- Per-class precision, recall, F1, false-positive rate.
- Confusion matrix at frame/window and transition levels.
- Macro and weighted F1.
- Mean transition latency.
- False alarm rate per camera-hour.
- Calibration: reliability diagram, Brier score, and expected calibration error.
- Unknown/ambiguous abstention accuracy.
- Occlusion/reacquisition false-transition rate.
- Per-camera and per-lighting-subgroup reporting.

Data requirements:

- Walking/running/standing/sitting, bending, and falling need substantial pose/temporal data.
- Eating/drinking/phone/reading/writing/desk work require dedicated labelled data.
- Hand-to-mouth and interaction classes require action and object context data.
- Carrying/picking-up require person, object, and trajectory labels.
- If CCTV-labelled data is unavailable, pretraining on non-CCTV datasets may help initialization only; fine-tune and validate on real CCTV.

## 10. Phased implementation roadmap

### PHASE 0: Existing architecture audit

- **Objective:** Confirm runtime architecture and baseline.
- **Likely files:** audit report only; no implementation files.
- **Dependencies:** existing code, local runtime, model files.
- **Model requirements:** none; YOLOv8n existing weight.
- **CPU risk:** LAP/ByteTrack runtime blocker.
- **Tests:** targeted person/historical tests.
- **Acceptance:** architecture and capability matrix documented.
- **Previous phase:** none.

### PHASE 1: Activity data model and event architecture

- **Objective:** Create activity event, evidence, and unknown/ambiguity semantics.
- **Likely files:** [`backend/app/models.py`](/D:/ECHO/backend/app/models.py), migrations, person routes/services, API schemas.
- **Dependencies:** existing `PersonSessionTrack`, `VideoRecording`, `PersonTrackPoint`, `Evidence`.
- **Model requirements:** none.
- **CPU risk:** low; bounded indexes and write volume must be considered.
- **Tests:** schema migrations, event start/end, recording/session/track linkage, unknown class, evidence offset.
- **Acceptance:** transitions can be stored and queried without inventing identity or confidence.
- **Reuse:** existing person track and recording models.

### PHASE 2: CPU-friendly pose estimation integration

- **Objective:** Produce keypoints or posture features for each session track.
- **Likely files:** edge detector module, person tracker, video processor, person ingest payloads.
- **Dependencies:** tracking must be runnable; pose model runtime remains to be selected and licensed.
- **Model requirements:** lightweight pose or keypoint model; no weights downloaded during this audit.
- **CPU risk:** high; pose could double or triple work beyond YOLO.
- **Tests:** keypoint smoke tests, low-resolution and occlusion cases, tracking/pose join accuracy.
- **Acceptance:** pose output is bounded, optional, and never blocks tracking.
- **Reuse:** existing track UID, crop, timestamp, and session scoping.

### PHASE 3: Basic temporal activity recognition

- **Objective:** Walking/running/standing/sitting/bending/UNKNOWN.
- **Likely files:** new edge activity service, activity event service/API, migrations, frontend timeline.
- **Dependencies:** Phase 1 and reliable tracked poses.
- **Model requirements:** pose-keypoint temporal classifier or robust heuristic initially.
- **CPU risk:** bounded ring buffers; avoid per-frame full-frame inference.
- **Tests:** temporal windows, occlusion hold, false-transition suppression, UNKNOWN behavior.
- **Acceptance:** stable transitions with calibrated confidence and measured latency.
- **Reuse:** person track points and activity evidence timestamps.

### PHASE 4: Fine-grained activity recognition

- **Objective:** Eating, drinking, phone use, reading, writing, desk work, gestures, object actions.
- **Likely files:** activity model adapter, object association, person-object interaction service, search parser.
- **Dependencies:** reliable pose, contextual objects, sufficient labels.
- **Model requirements:** dedicated temporal or hybrid pose/object model.
- **CPU risk:** highest; hand/object regions and longer windows.
- **Tests:** per-class F1, object association, false-positive windows, ambiguity/UNKNOWN.
- **Acceptance:** selected classes meet per-class thresholds and evidence requirements.
- **Reuse:** COCO object classes and existing interaction table.

### PHASE 5: Historical and live integration

- **Objective:** Shared inference execution and synchronized evidence.
- **Likely files:** `video_processor.py`, `edge_agent.py`, `uplink.py`, recording/video services, activity worker/queue.
- **Dependencies:** Phases 1–4.
- **Model requirements:** same inference adapter for both processing modes.
- **CPU risk:** queue backlog, live blocking, historical overlong jobs.
- **Tests:** offset precision, live recording, cancellation, frame drop, queue saturation.
- **Acceptance:** native playback seek is accurate; live tracking stays responsive.
- **Reuse:** existing video processor and live loops.

### PHASE 6: Activity search, evidence and frontend timeline

- **Objective:** Search and display activity transitions/evidence.
- **Likely files:** query parser/search service, person routes, SearchPage, PersonMemoryPage, API client.
- **Dependencies:** activity event API and evidence offsets.
- **Model requirements:** none beyond existing activity model.
- **CPU risk:** low; database indexes and result limits.
- **Tests:** example queries, time range, Person #n, evidence seek, unknown result.
- **Acceptance:** answers are grounded in activity events and evidence.
- **Reuse:** existing search, replay, person timeline, and evidence components.

### PHASE 7: Accuracy evaluation and optimization

- **Objective:** Validate CCTV accuracy and tune CPU resource usage.
- **Likely files:** benchmark scripts, tests, model config, activity evaluation module.
- **Dependencies:** labelled CCTV data and Phases 1–6.
- **Model requirements:** final pose/action model and calibrated thresholds.
- **CPU risk:** data/model tuning and memory pressure.
- **Tests:** held-out sessions/cameras, confusion matrix, calibration, false alarms, benchmark.
- **Acceptance:** documented per-class metrics and CPU thresholds on target hardware.
- **Reuse:** benchmark convention and existing test suite.

## 11. Risks and limitations

- The LAP `_lapjv` failure currently blocks ByteTrack in the measured environment.
- YOLO CPU detection measured 4.762 FPS at 640 pixels on this machine; adding pose/action inference may lower end-to-end throughput.
- Small/distant persons and hands are difficult to recognize.
- Motion speed is perspective-dependent.
- Clothing, pose, occlusion, and camera angle can cause class ambiguity.
- CCTV fields of view often show only partial bodies.
- Sitting/standing/lying/falling and bending/picking-up can be visually similar.
- Eating/drinking/phone use may differ only by a small object and short hand movement.
- Person-object proximity is not sufficient evidence for picking up or carrying.
- Temporary occlusion must not become a false person or activity transition.
- Person labels are session-local and must never become biometric identities.
- Imported footage without capture timestamps cannot be represented as known wall-clock times.
- Historical processing must remain isolated by recording/session.
- Live inference queues can introduce latency or memory pressure if unbounded.
- Specialized everyday weights, if used, need license, compatibility, and robustness validation.

## 12. Exact source files inspected

Primary architecture:

- [`backend/app/main.py`](/D:/ECHO/backend/app/main.py)
- [`backend/app/config.py`](/D:/ECHO/backend/app/config.py)
- [`backend/app/db.py`](/D:/ECHO/backend/app/db.py)
- [`backend/app/models.py`](/D:/ECHO/backend/app/models.py)
- [`backend/app/migrations.py`](/D:/ECHO/backend/app/migrations.py)
- [`backend/app/api/routes.py`](/D:/ECHO/backend/app/api/routes.py)
- [`backend/app/api/person_routes.py`](/D:/ECHO/backend/app/api/person_routes.py)
- [`edge/edge_agent.py`](/D:/ECHO/edge/edge_agent.py)
- [`edge/detector.py`](/D:/ECHO/edge/detector.py)
- [`edge/camera_source.py`](/D:/ECHO/edge/camera_source.py)
- [`edge/person_tracker.py`](/D:/ECHO/edge/person_tracker.py)
- [`edge/track_manager.py`](/D:/ECHO/edge/track_manager.py)
- [`edge/event_engine.py`](/D:/ECHO/edge/event_engine.py)
- [`edge/everyday_detector.py`](/D:/ECHO/edge/everyday_detector.py)
- [`edge/video_processor.py`](/D:/ECHO/edge/video_processor.py)
- [`edge/uplink.py`](/D:/ECHO/edge/uplink.py)
- [`edge/live_view.py`](/D:/ECHO/edge/live_view.py)

Backend services:

- [`backend/app/services/video_import_service.py`](/D:/ECHO/backend/app/services/video_import_service.py)
- [`backend/app/services/recording_service.py`](/D:/ECHO/backend/app/services/recording_service.py)
- [`backend/app/services/person_tracking_service.py`](/D:/ECHO/backend/app/services/person_tracking_service.py)
- [`backend/app/services/search_service.py`](/D:/ECHO/backend/app/services/search_service.py)
- [`backend/app/services/query_parser.py`](/D:/ECHO/backend/app/services/query_parser.py)
- [`backend/app/services/replay_service.py`](/D:/ECHO/backend/app/services/replay_service.py)
- [`backend/app/services/live_registry.py`](/D:/ECHO/backend/app/services/live_registry.py)
- [`backend/app/services/media_manager_service.py`](/D:/ECHO/backend/app/services/media_manager_service.py)
- [`backend/scripts/benchmark_detection.py`](/D:/ECHO/backend/scripts/benchmark_detection.py)

Frontend:

- [`frontend/src/api.js`](/D:/ECHO/frontend/src/api.js)
- [`frontend/src/components/PersonMemoryPage.jsx`](/D:/ECHO/frontend/src/components/PersonMemoryPage.jsx)
- [`frontend/src/components/SearchPage.jsx`](/D:/ECHO/frontend/src/components/SearchPage.jsx)
- [`frontend/src/components/BaselinesReplayPage.jsx`](/D:/ECHO/frontend/src/components/BaselinesReplayPage.jsx)

ML and taxonomy:

- [`ml/everyday_taxonomy.json`](/D:/ECHO/ml/everyday_taxonomy.json)
- [`ml/inference.py`](/D:/ECHO/ml/inference.py)
- [`ml/model.py`](/D:/ECHO/ml/model.py)
- [`ml/features.py`](/D:/ECHO/ml/features.py)
- [`ml/dataset.py`](/D:/ECHO/ml/dataset.py)

Tests and dependencies:

- [`backend/requirements.txt`](/D:/ECHO/backend/requirements.txt)
- [`edge/requirements.txt`](/D:/ECHO/edge/requirements.txt)
- [`backend/tests/test_historical_video_import.py`](/D:/ECHO/backend/tests/test_historical_video_import.py)
- [`edge/tests/test_person_tracker.py`](/D:/ECHO/edge/tests/test_person_tracker.py)

## 13. Recommended first implementation phase

**Recommended: resolve ByteTrack runtime trust/loading first, then implement Phase 1.**

Phase 1 should begin with a new activity-event data model and APIs that link to `PersonSessionTrack`, `VideoRecording`, `session_id`, and evidence offsets. No pose or activity model should be added until the LAP/ByteTrack blocker is understood and existing detection/tracking is end-to-end verified.

After tracking verification:

1. Implement activity event storage and UNKNOWN transitions.
2. Extend person timeline/evidence APIs.
3. Integrate a lightweight pose estimator behind a feature flag.
4. Start with walking/standing/sitting/running/bending and conservative thresholds.

No implementation approval was requested or granted in this audit. The task should wait for user approval before implementation.
