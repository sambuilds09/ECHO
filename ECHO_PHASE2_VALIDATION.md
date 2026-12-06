# ECHO Phase 2 Detection Accuracy and Visual Validation

## 1. Test scope

Phase 2 validated the repository's real YOLOv8n / ByteTrack pipeline, historical imports, search parser, frontend overlay scaling and the available USB webcam.

The following existing real media was used:

- `data/test_video.mp4`
- Existing imported CCTV-style recording `IMP_74F49F7E5D90`
- A fresh reimport of that CCTV-style recording for corrected EOF/person timestamp validation

No fake detections or synthetic success metrics were used. Simulated occlusion tests are identified separately below.

## 2. Objective 1: Non-person object detection

### Pipeline configuration

The loaded YOLO model exposes 80 COCO classes. The configured default mode is COCO and `YOLO_CLASSES=all`.

Verified COCO class list includes:

- `backpack`
- `bottle`
- `chair`
- `laptop`
- `person`
- `suitcase`
- `tv`
- and the remaining 73 COCO classes

No global whitelist removed valid non-person detections.

### Real suitcase/CCTV video

Existing recording:

- Recording ID: `IMP_74F49F7E5D90`
- Resolution: 1280 x 720
- Duration: 15.04 seconds
- Processed observations: 29

Actual database totals:

| Class | Persisted detection items |
|---|---:|
| person | 31 |
| suitcase | 53 |
| total | 84 |

Confirmed suitcase track IDs:

- `imp_imp_74f49f7e5d90:vid:2`
- `imp_imp_74f49f7e5d90:vid:4`

Sample suitcase records:

| Offset | Confidence | Bounding box [x,y,w,h] | Track |
|---:|---:|---|---|
| 0.00 s | 0.4932 | `[470,298,133,179]` | vid:2 |
| 0.52 s | 0.4255 | `[470,298,133,180]` | vid:2 |
| 1.04 s | 0.4423 | `[242,516,251,198]` | vid:4 |
| 1.56 s | 0.4338 | `[242,516,251,198]` | vid:4 |
| 2.08 s | 0.4308 | `[239,516,252,199]` | vid:4 |

Sample person record:

- Offset: 0.00 s
- Confidence: 0.8547
- Bounding box: `[1021,260,154,313]`
- Track: `imp_imp_74f49f7e5d90:vid:1`

### Loss check

Pass: non-person detections survive the complete pipeline:

- YOLO inference returned suitcase detections.
- ByteTrack returned stable track IDs for the suitcases.
- Detection items were persisted into `Observation.objects_json`.
- They appeared in the frontend imported-video observation list.
- Video-specific search returned the grey suitcase with a stored observation and evidence URL.

No inference-to-persistence loss was found for suitcase detections in this recording.

## 3. Objective 2: Occlusion and reassociation

### Real-video check

The available suitcase/CCTV video does not provide a clear temporary occlusion/reappearance sequence.

Observed person tracks in a fresh reimport:

| Person | Raw track ID | Entry | Exit | Point count | Reassociation count |
|---|---:|---:|---:|---:|---:|
| Person #1 | 1 | 0.52 s | 14.56 s | 28 | 0 |
| Person #2 | 18 | 14.56 s | 14.56 s | 1 | 0 |
| Person #3 | 19 | 14.56 s | 14.56 s | 1 | 0 |

No temporary identity-preserving occlusion was proven in this recording.

### Automated occlusion test

The existing edge person-tracker test passed:

- `test_temporary_occlusion_reassociates_bytetrack_id_switch`: passed
- `test_person_id_continuity_and_exit_lifecycle`: passed

This confirms the implemented reassociation logic against a controlled detection sequence, but it does not prove real-world occlusion accuracy.

### Limitation

Perfect re-identification is not claimed. The implementation re-associates only briefly occluded tracked people using spatial continuity, scale and coarse torso color, and a confidence threshold.

## 4. Objective 3: Timestamp-range search

Timestamp-range parsing and recording-scoped filtering were implemented for relative video offsets.

Tested on fresh recording `IMP_A821A9687F2D`:

| Query | Result |
|---|---|
| `Find evidence between 4 and 10 seconds.` | Returned stored observation at +9.88/9.9 s |
| `Find evidence between 10 and 20 seconds.` | Returned stored observation at +14.56/14.6 s |
| `Find evidence before 8 seconds.` | Returned stored observation at +7.8 s |
| `Find evidence after 12 seconds.` | Returned stored observation at +14.56/14.6 s |
| `Find evidence between 20 and 10 seconds.` | Rejected as reversed range; zero results |
| `Find evidence between four and ten seconds.` | Rejected as malformed; numeric seconds required |

The 4–10, 10–20, before and after searches all returned evidence from the selected recording only. No global event/vector result was mixed into imported-video search.

Automated parser validation:

- `backend/tests/test_parser.py`: 11 passed

## 5. Objective 4: Bounding-box overlay verification

### Dimensions and coordinates

Evidence video:

- Original width: 1280
- Original height: 720

Stored detection coordinates match this original 1280 x 720 coordinate system.

Frontend:

- `<svg viewBox="0 0 1280 720">`
- SVG and `<img>` bounding boxes measured as:
  - Width: 783.20 px
  - Height: 440.55 px
- Scale:
  - X scale: `783.20 / 1280 = 0.611875`
  - Y scale: `440.55 / 720 = 0.611875`

The SVG and image share exact measured display dimensions, and the scaling factors match exactly. Therefore no viewport-aspect-ratio or coordinate rescaling mismatch was measured.

Sample overlay conversion at the tested viewport:

| Stored box [x,y,w,h] | Rendered [px] |
|---|---|
| Person `[1018,256,157,322]` | `[623.5,156.6,96.1,197.0]` |
| Suitcase `[243,515,251,198]` | `[148.7,315.2,153.6,121.2]` |
| Suitcase `[470,298,134,181]` | `[287.6,182.3,82.0,110.7]` |

Pixel alignment against the original visual content was not claimed as exact because no annotated ground-truth hand-measured polygons were available. The implementation's coordinate transformation itself was exact.

Frontend bug fix:

- Added persisted object detections to the existing playback SVG.
- The UI now renders persons, suitcases and other stored detection boxes at the nearest observation within 1 second.
- It labels each box with class and confidence.

Frontend production build passed.

Evidence screenshots:

- [Suitcase 4-second evidence frame](/C:/Users/YASMIN/.copilot/session-state/682c1b13-0575-42fa-bdf8-81331f1075e3/files/phase2-suitcase-4s.jpg)
- [Suitcase 10-second evidence frame](/C:/Users/YASMIN/.copilot/session-state/682c1b13-0575-42fa-bdf8-81331f1075e3/files/phase2-suitcase-10s.jpg)
- [Frontend playback overlay at 4 seconds](/C:/Users/YASMIN/.copilot/session-state/682c1b13-0575-42fa-bdf8-81331f1075e3/files/phase2-player-overlay-4s.png)

## 6. Objective 5: Real USB webcam test

OpenCV detected camera index 0. Indices 1–4 were unavailable.

### Default configuration: 0.35 confidence

- Frames read: 30
- Detection count: 0
- FPS: 1.201
- Average inference: 0.785 seconds
- Process elapsed: 24.986 seconds
- Process CPU percentage: 42.6%
- RSS: 427.2 MB

Result: PASS for camera compatibility and pipeline execution. Detection quality: FAIL/none for the available dark frame.

### Lower test confidence: 0.25

- Frames read: 30
- Detection count: 6
- Detected classes: `cat:3`, `unknown:2`, `person:1`
- FPS: 1.776
- Average inference: 0.531 seconds
- Process elapsed: 16.89 seconds
- Process CPU percentage: 14.3%
- RSS: 430.1 MB

This pass found likely false positives in the dark room, including unknown and cat detections, and should not be considered a valid real-person live validation.

### Live frame evidence

- [Live webcam frame](/C:/Users/YASMIN/.copilot/session-state/682c1b13-0575-42fa-bdf8-81331f1075e3/files/phase2-live-frame.jpg)

### Hardware result

- USB camera index 0 opens and delivers 640 x 480 BGR frames.
- CPU-only YOLO runs without crashing.
- Default model confidence found no detections.
- A lower confidence run was unstable and emitted false positives.
- External CCTV/RTSP hardware compatibility was not tested.
- ESP32-CAM compatibility was not tested.

## 7. Bugs discovered and fixes applied

### Bug: relative video ranges were not parsed

Root cause:

- `_parse_time()` only handled wall-clock expressions.
- `"between 4 and 10 seconds"` was passed to search with no usable relative range.

Fix:

- Added `relative_time_range` and `relative_time_error` to `ParsedQuery`.
- Added numeric parsing for:
  - between
  - before
  - after
  - malformed and reversed ranges
- `_observation_candidates()` now filters `Observation.video_offset_s`.

### Bug: invalid/reversed range could silently become a normal search

Fix:

- Reversed ranges return an explicit invalid-range answer and no evidence.
- Malformed word-number ranges return an explicit malformed-range answer.

### Bug: frontend did not render persisted non-person detections

Fix:

- Added all nearest stored observations to the synchronized playback SVG.
- Added class/confidence labels and original-coordinate scaling.

### Bug: fresh historical person imports could persist EOF/out-of-range timestamps

Root cause:

- EOF/lifecycle payload could reach person ingestion outside the recording timeline.
- This created extremely large person timestamps and invalid visible-duration values in earlier fresh imports.

Fix:

- EOF ingestion now sends no person-point payload and only lifecycle events.
- `ingest_person_frame()` now rejects imported-video people/events outside the recording start/end interval.
- A fresh real-video reimport measured:
  - 84 detections
  - 31 person detections
  - 53 suitcase detections
  - 29 observations
  - Person #1 entry `0.52 s`, exit `14.56 s`
  - 28 valid Person #1 track points
  - No out-of-range PersonTrackPoint

## 8. Pass/fail summary

| Test | Status |
|---|---|
| 80-class YOLO configuration | PASS |
| Non-person suitcase inference | PASS |
| Suitcase persistence | PASS |
| Suitcase tracking IDs | PASS |
| Suitcase search | PASS |
| Object frontend rendering | PASS |
| `4–10` range search | PASS |
| `10–20` range search | PASS |
| Before range search | PASS |
| After range search | PASS |
| Reversed range rejection | PASS |
| Malformed range rejection | PASS |
| Recording-specific range isolation | PASS |
| BBox coordinate scaling | PASS |
| Image/SVG aspect alignment | PASS |
| USB camera open | PASS |
| USB live detection at default threshold | PARTIAL FAIL: no detections |
| USB live false-positive quality | FAIL |
| Real occlusion/reassociation | NOT AVAILABLE |
| Controlled occlusion/reassociation | PASS |
| ESP32-CAM | NOT TESTED |
| External RTSP/CCTV | NOT TESTED |

## 9. Remaining limitations

- Real occlusion performance requires a real/controlled video showing a person leaving and reappearing.
- The available USB webcam scene was dark and did not provide a reliable person test at 0.35 confidence.
- Lowering confidence causes visible false positives and is not evidence of accurate live tracking.
- External CCTV accuracy depends on frame quality, camera angle and scene.
- Box alignment is confirmed for coordinate transformation, not by hand-labeled ground-truth pixel polygons.
- Custom objects require custom training or a suitable specialized model.

## 10. Exact reproduction commands

### Start backend

```powershell
cd C:\Users\YASMIN\OneDrive\Desktop\ECHO\backend
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Frontend build

```powershell
cd C:\Users\YASMIN\OneDrive\Desktop\ECHO\frontend
npm run build
```

### Parser tests

```powershell
backend\.venv\Scripts\python.exe -m pytest backend/tests/test_parser.py -q
```

### Occlusion/person-tracker tests

```powershell
backend\.venv\Scripts\python.exe -m pytest edge/tests/test_person_tracker.py -q
```

### USB camera probe

```powershell
backend\.venv\Scripts\python.exe -c "import cv2; c=cv2.VideoCapture(0); print(c.isOpened()); ok,f=c.read(); print(None if not ok else f.shape); c.release()"
```

### 30-frame live YOLO test

```powershell
backend\.venv\Scripts\python.exe -c "import cv2,time,sys; sys.path.insert(0,'edge'); from detector import YoloByteTrackDetector; c=cv2.VideoCapture(0); d=YoloByteTrackDetector(source=None,conf=0.25); n=0; ds=0; start=time.time(); cls={}
while n<30:
 ok,b=c.read()
 if not ok: break
 out=d.track_frame(b); n+=1; ds+=len(out)
 for _,x in out: cls[x.cls]=cls.get(x.cls,0)+1
c.release(); print({'frames':n,'detections':ds,'classes':cls,'fps':n/(time.time()-start)})"
```
