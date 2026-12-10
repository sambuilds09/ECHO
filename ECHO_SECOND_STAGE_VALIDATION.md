# ECHO Second-Stage Real-Video Validation

## Scope

Validation was performed against the repository video `data/test_video.mp4`:

- Size: 1,050,867 bytes
- Metadata: 640 x 480
- Container FPS: 10
- Frame count: 290
- Duration: 29 seconds
- Processing FPS: 1.0
- Model: repository YOLOv8n / Ultralytics / CPU
- Tracker: ByteTrack-compatible YOLO track IDs

No real CCTV, external camera or physical hardware was available for this stage.

## 1. Persisted person detections

For recording `IMP_146866F08084`:

- Processing summary: 29 frames processed
- Processing summary: 33 detections
- Database observations: 11
- Person detection items stored in `observations.objects_json`: 33
- Stored object classes: `person` only
- Evidence snapshots: 11

For recording `IMP_15AAF7AC499C`, the independent second import produced the same measured result:

- 29 frames processed
- 33 detections
- 11 observations
- 33 stored person items
- 11 evidence snapshots

The database count is therefore **33 persisted person detections**, not 33 separate observation rows. One observation row stores a frame with all detections visible in that frame.

## 2. Person tracks

Recording `IMP_146866F08084` produced three database person tracks:

| Person UID | Label | Raw track ID | First seen | Last seen | Points | Visible duration |
|---|---|---:|---:|---:|---:|---:|
| `imp_imp_146866f08084:VSESS_6814675ECE:P1` | Person #1 | 1 | 4.0 s | 14.0 s | 11 | 10.0 s |
| `imp_imp_146866f08084:VSESS_6814675ECE:P2` | Person #2 | 2 | 4.0 s | 14.0 s | 11 | 10.0 s |
| `imp_imp_146866f08084:VSESS_6814675ECE:P3` | Person #3 | 3 | 4.0 s | 14.0 s | 11 | 10.0 s |

Session: `VSESS_6814675ECE`

Recording `IMP_15AAF7AC499C` produced a separate session with the same labels and raw track IDs:

| Person UID | Raw track ID | Session |
|---|---:|---|
| `imp_imp_15aaf7ac499c:VSESS_BC68FE9EE2:P1` | 1 | `VSESS_BC68FE9EE2` |
| `imp_imp_15aaf7ac499c:VSESS_BC68FE9EE2:P2` | 2 | `VSESS_BC68FE9EE2` |
| `imp_imp_15aaf7ac499c:VSESS_BC68FE9EE2:P3` | 3 | `VSESS_BC68FE9EE2` |

No facial recognition or cross-video identity matching was used.

## 3. Multiple object classes

No object classes other than `person` were detected in `test_video.mp4`.

The direct 29-frame YOLO pass produced:

- 33 detections
- One class: `person`

No bottle, backpack, chair or other COCO object was detected by the available test video. This is a real negative result, not evidence that other objects were absent in a different recording.

## 4. YOLO objects other than people

This could not be positively validated on the available video: the video yielded no non-person detections.

The implementation does not apply a blanket non-person whitelist. It allows all 80 COCO classes in the default configuration, but only classes visible and sufficiently clear in an input frame can be detected.

## 5. ByteTrack continuity

Within recording `IMP_146866F08084`, raw ByteTrack IDs remained stable:

- Raw track 1: present from +4 s through +14 s
- Raw track 2: present from +4 s through +14 s
- Raw track 3: present from +4 s through +14 s

Sample 4-second to 6-second boxes:

| Offset | Raw 1 | Raw 2 | Raw 3 |
|---:|---|---|---|
| 4 s | `[383,66,117,386]` confidence `0.8823` | `[313,95,86,348]` confidence `0.8579` | `[575,417,64,61]` confidence `0.4333` |
| 5 s | `[382,67,117,386]` confidence `0.8813` | `[313,96,86,348]` confidence `0.8585` | `[576,419,62,59]` confidence `0.4176` |
| 6 s | `[382,66,117,386]` confidence `0.8809` | `[313,95,86,348]` confidence `0.8610` | `[574,416,64,62]` confidence `0.4264` |

All three tracks are continuous in the available samples.

Temporary occlusion/reassociation was **not exercised** by this static video. The database reports `reassociation_count = 0` for all three tracks, and no visible disappearance/reappearance sequence was present in the processed sample.

## 6. Bounding-box timestamp synchronization

Persisted point timestamps equal video offsets:

- Point at `ts=4.0`, `video_offset_s=4.0`
- Point at `ts=5.0`, `video_offset_s=5.0`
- Point at `ts=6.0`, `video_offset_s=6.0`
- Last points at `ts=14.0`, `video_offset_s=14.0`

Frame synchronization API responses returned:

- `GET /api/recordings/IMP_146866F08084/frame?t=4.0`
  - HTTP 200
  - JPEG
  - 45,605 bytes
- `GET /api/recordings/IMP_146866F08084/frame?t=14.0`
  - HTTP 200
  - JPEG
  - 45,497 bytes

Saved evidence samples:

- [4-second frame](/C:/Users/YASMIN/.copilot/session-state/682c1b13-0575-42fa-bdf8-81331f1075e3/files/echo-evidence-4s.jpg)
- [14-second frame](/C:/Users/YASMIN/.copilot/session-state/682c1b13-0575-42fa-bdf8-81331f1075e3/files/echo-evidence-14s.jpg)

The 4-second and 14-second source frames are visually very similar/static, so frame-level visual differences cannot prove additional object movement in this video.

## 7. Frontend rendering

The running frontend `/People & Video` page was verified in a browser:

- Both imports are listed.
- Both show `completed`, `100%`, 29 frames, 33 detections, 3 person tracks, 11 observations and 11 evidence frames.
- Tracked People renders three sessions.
- Person timeline renders entry at +4 s and exit at +14 s.
- The synchronized playback frame updates after selecting the recording and setting offset 4 s.
- The observation list renders each 4-to-14-second frame and all stored confidence values.

Frontend screenshot:

- [Frontend tracking and playback screenshot](/C:/Users/YASMIN/.copilot/session-state/682c1b13-0575-42fa-bdf8-81331f1075e3/files/echo-frontend-tracking-4s.png)

The UI exposes tracking and trajectory controls, but it does not render a separate persisted detection label or bounding-box overlay for all detected objects in the historical frame view. It renders the synchronized frame, person trajectory, selected Person track box, track timeline and observation confidence values.

## 8. Video-specific natural-language search

Recording `IMP_146866F08084`:

```text
Query: How many people were visible?
Answer: 3 tracked person session(s) appeared in stored observations:
Person #1 (Second Stage A), Person #2 (Second Stage A),
Person #3 (Second Stage A).
Provenance: OBSERVED
Confidence: 0.882
Grounded on:
- imp_imp_146866f08084:VSESS_6814675ECE:P1
- imp_imp_146866f08084:VSESS_6814675ECE:P2
- imp_imp_146866f08084:VSESS_6814675ECE:P3
Latency: 17 ms
```

Unsupported bottle search:

```text
Answer: No matching event or observation about 'bottle' was found
in ECHO's memory.
Grounded on: []
Provenance: null
```

Timestamp search:

The tested general wording `"Find evidence between 4 seconds and 6 seconds."` was not reliably parsed into the requested 4-to-6-second interval and returned a result at +14 s. This is an actual parser limitation, not evidence of correct timestamp filtering.

## 9. Evidence correspondence

Evidence frames correspond to the two requested recording offsets through `frame?t=<offset>` and returned HTTP 200 JPEG responses.

Observed/sample evidence metadata:

- 4 s frame: 45,605 bytes
- 14 s frame: 45,497 bytes

The database frame-size and track bounding boxes are in 640 x 480 original-video coordinates. The returned frames are JPEG evidence from the recording file. A stronger pixel-to-bounding-box overlay comparison would require an annotated extraction, which the current endpoint does not render.

## 10. Isolation across two imports

Recording A:

- Recording ID: `IMP_146866F08084`
- Camera ID: `imp_imp_146866f08084`
- Session ID: `VSESS_6814675ECE`
- 3 Person UIDs

Recording B:

- Recording ID: `IMP_15AAF7AC499C`
- Camera ID: `imp_imp_15aaf7ac499c`
- Session ID: `VSESS_BC68FE9EE2`
- 3 Person UIDs

Both had independent person UID namespaces and sessions. Searching each recording returned only that recording's Person UID set.

`IMP_15AAF7AC499C` search answer:

```text
3 tracked person session(s):
Person #1 (Second Stage B),
Person #2 (Second Stage B),
Person #3 (Second Stage B)
```

No Person UID from recording A was returned for recording B.

## Validation status

### Confirmed

- 33 person detection items persisted for each tested import
- 3 person tracks persisted per import
- Raw ByteTrack IDs 1, 2 and 3 remain stable across 4-14 s
- Bounding boxes and timestamps are stored
- `/frame?t=` returns 200 JPEG evidence
- Frontend renders real import counts, tracks and observations
- Video-specific search is scoped and returns evidence-backed answers
- Two imports use separate camera and session IDs
- Unsupported bottle search returns an honest no-memory response

### Not confirmed

- Multiple non-person object classes in this source video
- Temporary occlusion/reassociation behavior in this source video
- Custom object YOLO detection
- Pixel-perfect visual overlay of persisted bounding boxes
- General `"between A and B seconds"` natural-language range parsing
- Real-world external CCTV accuracy
