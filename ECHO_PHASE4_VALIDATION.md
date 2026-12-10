# ECHO Phase 4 Camera Calibration and Dataset Validation

## 1. Test environment

- OS: Windows
- Backend: Python 3.12.10
- OpenCV: 5.1.0
- Ultralytics: 8.4.227
- YOLO: YOLOv8n COCO
- Device: CPU-only
- USB device: OpenCV index 0
- Benchmark video: `data/recordings/imported/2026-12-06/IMP_74F49F7E5D90.mp4`
- Benchmark video metadata: 1280 x 720, 25 FPS, 376 frames, 15.04 seconds

No camera control was changed by the diagnostics or implementation.

## 2. USB camera investigation

### Device selection and decoding

OpenCV device index 0 opens through the MSMF backend.

Observed properties:

- Opened: true
- Resolution: 640 x 480
- Reported FPS: 30
- Pixel format: `CAP_PROP_FORMAT` returned -1
- Decoded format used by ECHO: 3-channel BGR
- Frames are read directly with `cv2.VideoCapture.read()`
- Frames are passed as BGR to YOLO and converted to RGB only for PIL/live annotation

No accidental resize, normalization or frame overwrite was found in the capture path.

### Camera controls

Read-only probe values:

| Control | Reported value |
|---|---:|
| Brightness | 0.0 |
| Contrast | 0.0 |
| Exposure | -6.0 |
| Gain | 1.0 |
| Auto exposure | 0.0 |
| Focus | -1.0 |
| Auto focus | -1.0 |

The focus and auto-focus values are -1 and may mean unsupported by this device.
Auto exposure is disabled. Exposure is negative. The camera should be calibrated in-place before inference tuning.

### Frame quality findings

Before the Phase 4 diagnostic, an earlier 30-frame probe measured:

- Mean luma: 1.84
- Maximum luma: 35
- Mean brightness: 6.93

Phase 4 diagnostic across 30 new frames measured:

| Metric | Measured |
|---|---:|
| Valid decoded frames | 30 |
| Measured decode FPS | 4.716 |
| Mean luma range | 9.522–61.858 |
| Mean luma across frames | 37.198 |
| Median luma range | 8.0–38.0 |
| Maximum luma range | 35–242 |
| Laplacian range | 5.061–14.857 |

The first saved representative frame had:

- Mean luma: 53.438
- Median luma: 38.0
- Minimum luma: 0
- Maximum luma: 200

The final representative frame in the 30-frame sample had:

- Mean luma: 9.522
- Median luma: 8.0
- Maximum luma: 35

This establishes strong temporal variability and unstable lighting/exposure behavior.

Representative saved frames:

- [camera_frame_00.jpg](/C:/Users/YASMIN/OneDrive/Desktop/ECHO/data/camera_diagnostics/camera_frame_00.jpg)
- [camera_frame_01.jpg](/C:/Users/YASMIN/OneDrive/Desktop/ECHO/data/camera_diagnostics/camera_frame_01.jpg)
- [camera_frame_02.jpg](/C:/Users/YASMIN/OneDrive/Desktop/ECHO/data/camera_diagnostics/camera_frame_02.jpg)

Diagnostic JSON:

- [diagnostic.json](/C:/Users/YASMIN/OneDrive/Desktop/ECHO/data/camera_diagnostics/diagnostic.json)

### Root-cause statement

The darkness is not caused by BGR conversion or YOLO resizing: OpenCV decodes valid 640 x 480 BGR frames and representative PNG/JPEG evidence shows a visible subject in the better segment.

The strongest established cause is low/uneven illumination combined with auto exposure disabled and a negative exposure value. The exact hardware failure or room-light stability issue was not proven.

The correct distinction is:

- Dark frame warning: established
- Camera hardware failure: not established

## 3. Camera diagnostic implementation

Added [edge/camera_diagnostics.py](/C:/Users/YASMIN/OneDrive/Desktop/ECHO/edge/camera_diagnostics.py).

It reports:

- Mean and median luma
- Minimum and maximum luma
- Width and height
- Reported and measured FPS
- Frame validity
- Per-channel mean, median, minimum, maximum and standard deviation
- Laplacian variance
- Camera controls
- Saved representative JPEG frames

It is read-only. It does not change exposure, gain or focus.

Added frame-quality gating to [edge/detector.py](/C:/Users/YASMIN/OneDrive/Desktop/ECHO/edge/detector.py):

- Default threshold: mean luma >= 20
- Default Laplacian variance: >= 20
- Default behavior: skip YOLO for dark/low-texture frames
- Configurable disable: `YOLO_REQUIRE_VALID_QUALITY=false`

Live metadata now includes `frame_quality`, including validity and reason.

## 4. Camera calibration procedure

1. Open the camera and run the read-only diagnostic.
2. Verify 640 x 480 and a measured FPS near the reported FPS.
3. Capture representative frames under intended room lighting.
4. Inspect the first, middle and last saved JPEG.
5. Confirm mean luma, median luma and highlights are not changing sharply.
6. If frames remain dark, improve lighting or vendor-specified exposure manually.
7. Before changing exposure, verify the camera accepts the setting through a small vendor/OpenCV control probe.
8. Re-run the diagnostic.
9. Re-run 30-frame live inference only after the quality gate passes.

Only set camera controls if the device reports the property and accepts the value. No automatic control changes are included.

## 5. Quality-gated live inference

With the final quality gate enabled:

- Frames read: 30
- Frames sent to YOLO: 0
- Frames skipped: 30
- End-to-end 30-frame pass: 17.704 FPS
- YOLO detection count: 0
- Final frame quality: invalid
- Final frame mean luma: 8.172
- Final frame max luma: 34
- Laplacian variance: 5.092

This is a pass for the dark-frame safety behavior, not a person detection success.

## 6. Detection evaluation dataset

Created [ml/datasets/phase4_manual_labels.json](/C:/Users/YASMIN/OneDrive/Desktop/ECHO/ml/datasets/phase4_manual_labels.json).

It contains three manually labeled frames:

| Frame | Scene | Truth labels |
|---|---|---|
| `data/test_video.mp4`, frame 40 | Indoor multiple people | 3 person |
| `data/test_video.mp4`, frame 140 | Indoor multiple people | 3 person |
| CCTV suitcase video, frame 104 | Person and suitcases | 1 person, 2 suitcases |

Total truth objects: 9

### Diversity actually represented

Measured scenes:

- Indoor lighting
- CCTV indoor footage
- Multiple people
- Suitcases
- Different object distances
- Two separated suitcase locations

### Diversity not represented

The dataset does not include:

- Real low-light USB camera scenes
- Partial occlusion
- Full occlusion
- Empty scenes
- A larger range of distances
- A broader set of everyday object classes

No empty or occluded scene was manufactured as a false positive/negative example.

### Measured results

The evaluator uses `[x,y,w,h]` boxes and 0.5 IoU matching.

| Metric | Value |
|---|---:|
| Frames | 3 |
| True positives | 9 |
| False positives | 0 |
| False negatives | 0 |
| Precision | 1.0000 |
| Recall | 1.0000 |
| F1 | 1.0000 |

Per-class results:

| Class | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| person | 7 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| suitcase | 2 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

These are only measured small-sample values. They must not be presented as general real-world accuracy.

## 7. Performance benchmark

Benchmark command:

```powershell
backend\.venv\Scripts\python.exe backend/scripts/benchmark_detection.py data/recordings/imported/2026-12-06/IMP_74F49F7E5D90.mp4 --fps 1 2 5
```

Latest measured run:

| Processing FPS | Frames | Detections | Wall seconds | Effective FPS | CPU % | RSS MB |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 45 | 45.852 | 0.349 | 90.6 | 376.4 |
| 2 | 29 | 84 | 10.713 | 2.707 | 364.2 | 377.2 |
| 5 | 76 | 246 | 24.576 | 3.092 | 411.0 | 399.0 |

The 15.04-second video is 0.2507 video minutes.

| Processing FPS | Processing seconds per video minute |
|---:|---:|
| 1 | 182.91 |
| 2 | 42.73 |
| 5 | 98.02 |

CPU percentages are process-wide utilization from `psutil`, so values above 100% indicate multi-thread/core usage.

The 2-FPS setting remains the most consistent result in this environment. The 5-FPS run showed no simple monotonic throughput improvement and was slower than 2 FPS in the latest run.

## 8. Camera diagnostic commands

Read-only diagnostic:

```powershell
backend\.venv\Scripts\python.exe edge/camera_diagnostics.py --camera 0 --frames 30 --save 3 --out data/camera_diagnostics
```

The JSON report is written to:

```text
data/camera_diagnostics/diagnostic.json
```

Test quality-gated live inference:

```powershell
backend\.venv\Scripts\python.exe -c "import cv2,sys; sys.path.insert(0,'edge'); from detector import YoloByteTrackDetector; c=cv2.VideoCapture(0); d=YoloByteTrackDetector(source=None,conf=0.35); \nfor i in range(30):
 ok,f=c.read()
 if ok:
  out=d.track_frame(f)
  print(i,d.last_quality,len(out))
c.release()"
```

## 9. Evaluation command

```powershell
backend\.venv\Scripts\python.exe ml/evaluate_detections.py ml/datasets/phase4_manual_labels.json
```

## 10. Tests and build

Phase 4 targeted tests:

- 16 passed

Coverage includes:

- Camera source
- 80 COCO classes
- Dark-frame quality gating
- Controlled person occlusion
- Temporary ID reassociation

Frontend:

- Production build passed
- `frontend/webdist` rebuilt

## 11. Remaining limitations

- Camera auto exposure is disabled and the exact supported control range is not verified.
- Focus may be unsupported by the camera.
- The camera scene has substantial temporal luma variability.
- No real production occlusion video was supplied.
- The manual dataset is only three frames and cannot establish general accuracy.
- No empty, fully occluded or low-light USB labelled scenes are included.
- External CCTV, RTSP and ESP32-CAM remain hardware-dependent.
- The benchmark is a repeated local CPU observation, not a guaranteed production throughput target.
