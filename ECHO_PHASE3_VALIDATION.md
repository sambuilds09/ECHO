# ECHO Phase 3 Validation

## 1. Test environment

- OS: Windows
- Backend Python: 3.12.10
- CPU-only PyTorch
- Ultralytics: 8.4.227
- OpenCV: 5.1.0
- Model: YOLOv8n COCO
- Device: CPU
- RAM: benchmark process RSS measured around 376–401 MB

Existing real video:

- `data/recordings/imported/2026-12-06/IMP_74F49F7E5D90.mp4`
- 1280 x 720
- 25 FPS
- 376 frames
- 15.04 seconds

USB camera:

- OpenCV backend: MSMF
- Index: 0
- Resolution: 640 x 480
- Reported FPS: 30

## 2. USB camera diagnosis

### Camera quality

Measured with 30 consecutive frames:

- Format: BGR8
- Resolution: 640 x 480
- Mean brightness: 6.93
- Mean luma: 1.84
- Luma standard deviation: 3.56
- Luma range: 0–35
- Laplacian variance: 2.66

The frame is essentially near-black. It is not sufficient evidence of normal camera operation without lighting or exposure correction.

Camera properties reported by OpenCV:

- Brightness: 0
- Exposure: -6
- Gain: 1
- Auto exposure: 0

Camera source and preprocessing use direct BGR frames and no desktop resize before YOLO. YOLO handles model input sizing internally. The historical evidence pipeline and USB camera both pass BGR frames directly to the same YOLO/ByteTrack implementation.

### Confidence diagnosis

At default 0.35 confidence:

- 30 frames read
- 0 detections
- No valid person/object confidence above threshold

Raw YOLO confidence distribution on one USB frame:

| Class | Confidence |
|---|---:|
| cat | 0.0876 |
| cat | 0.0034 |
| cat | 0.0028 |
| person | 0.0016 |
| person | 0.0015 |
| person | 0.0011 |

The top person confidence was 0.0016, far below the default 0.35 threshold.

At 0.25 confidence:

- 30 frames
- 6 detections
- `cat:3`
- `unknown:2`
- `person:1`
- 1.776 FPS
- Average inference 0.531 seconds
- Process CPU 14.3%
- RSS 430.1 MB

The low-confidence run produced false positives, including a cat and unknown detections. No confidence should be lowered blindly; the primary issue is near-black image quality and no valid high-confidence person evidence.

### Required diagnosis result

The lack of default detections is consistent with poor illumination/exposure rather than a class whitelist or tracker bug. The lower-confidence false positives are consistent with the same low-quality frame and confirm that reducing global confidence would be unsafe.

## 3. Detection accuracy evaluation

### Method

A reproducible evaluator was added at [ml/evaluate_detections.py](/C:/Users/YASMIN/OneDrive/Desktop/ECHO/ml/evaluate_detections.py).

Labels use manually defined `[x,y,w,h]` boxes and IoU matching at 0.5.

The small manual label set contains:

- Two frames from `data/test_video.mp4`
- One frame from the real 1280 x 720 CCTV-style suitcase video
- Clear person/suitcase labels only

Ambiguous low-confidence detections were not used as ground truth.

### Measured results

Three manually labelled frames:

| Metric | Measured |
|---|---:|
| True positives | 7 |
| False positives | 2 |
| False negatives | 0 |
| Precision | 0.7778 |
| Recall | 1.0000 |
| F1 | 0.8750 |

Per-class results:

| Class | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| person | 5 | 2 | 0 | 0.7143 | 1.0000 | 0.8333 |
| suitcase | 2 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

The false positives were person detections in the test-video frames that were excluded from the manual labels because they were ambiguous/low-confidence.

### Accuracy limitations

This is a 3-frame, 7-truth-box measured sample. It is not a statistically representative production accuracy estimate.

Precision/recall was not estimated for the USB camera scene because it lacked reliable manually labelled clear objects.

The suitcase scores demonstrate measured agreement on one real video frame, not generic suitcase recall.

## 4. Real occlusion evaluation

The available real CCTV-style footage was inspected and contains no clear temporary disappear/reappearance sequence suitable for identity-continuity measurement.

The real suitcase/CCTV run showed:

- Person raw track IDs: 1, 18 and 19
- Reassociation count: 0
- No measured real occlusion event

Automated controlled tests passed:

- `test_temporary_occlusion_reassociates_bytetrack_id_switch`
- `test_person_id_continuity_and_exit_lifecycle`

Measured in this phase:

- Real track continuity: no occlusion event available
- Identity switches: untested
- Track fragmentation: untested
- Temporary disappearance recovery: untested

No perfect re-identification is claimed.

## 5. Performance benchmark

Benchmark command:

```powershell
backend\.venv\Scripts\python.exe backend/scripts/benchmark_detection.py data/recordings/imported/2026-12-06/IMP_74F49F7E5D90.mp4 --fps 1 2 5
```

Warm benchmark results:

| Processing FPS | Frames | Detections | Wall seconds | Effective FPS | CPU % | RSS MB |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 45 | 23.093 | 0.693 | 188.9 | 376.1 |
| 2 | 29 | 84 | 9.398 | 3.086 | 490.0 | 375.8 |
| 5 | 76 | 246 | 14.677 | 5.178 | 639.2 | 396.9 |

The 15.04-second video is 0.2507 video minutes.

| Processing FPS | Processing seconds per video minute |
|---:|---:|
| 1 | 92.12 |
| 2 | 37.49 |
| 5 | 58.55 |

The 5-FPS run did not produce a simple proportional improvement over 2 FPS due to CPU scheduling and process-level cache behavior. CPU percentages above 100% are process-wide CPU utilization across threads and are not per-core percentages.

### Inference latency

USB 30-frame test at 0.25 confidence:

- Average tracked-frame loop inference: 0.531 seconds
- End-to-end output: 1.776 FPS

USB 30-frame test at 0.35 confidence:

- End-to-end output: 1.201 FPS
- Average inference: 0.785 seconds
- 24.986 seconds wall time

The inference and tracking state should remain CPU-compatible.

## 6. Detection configuration changes

Small configuration additions were made without changing defaults:

- `YOLO_PERSON_CONFIDENCE`:
  - Optional separate threshold for person boxes
  - Default is `YOLO_CONFIDENCE`
- `YOLO_IMGSZ`:
  - Optional inference size
  - Default 640
  - Allowed values: 320, 416, 480, 640, 960, 1280

The existing `.env.example` documents these values.

The detector now:

- Passes `imgsz` to both YOLO tracking and raw prediction.
- Applies a separate person threshold in COCO and hybrid paths.
- Preserves the existing 0.35 global/default behavior.

This is sufficient for deployment profiles. More camera-specific settings would add complexity and are not currently required.

## 7. Evaluation and benchmark scripts

Manual accuracy labels:

```json
{
  "frames": [
    {
      "video": "data/test_video.mp4",
      "frame": 40,
      "boxes": [
        {"class":"person","bbox":[300,125,100,330]},
        {"class":"person","bbox":[375,55,130,400]}
      ]
    }
  ]
}
```

Run accuracy:

```powershell
backend\.venv\Scripts\python.exe ml/evaluate_detections.py <labels.json>
```

Run benchmark:

```powershell
backend\.venv\Scripts\python.exe backend/scripts/benchmark_detection.py <video-path> --fps 1 2 5
```

## 8. Bugs fixed

1. Detection configuration was exposed only through a global confidence and did not expose inference image size.
   - Added optional `YOLO_PERSON_CONFIDENCE` and `YOLO_IMGSZ`.

2. The manual accuracy evaluator reused a persistent YOLO/ByteTrack detector across unrelated videos.
   - Corrected it to create isolated detector state per video.

3. Historical imports could produce out-of-range EOF person points.
   - EOF points are lifecycle-only.
   - Imported person payloads are bounded to recording start/end.

## 9. Remaining limitations

- The USB camera requires stronger, more evenly distributed lighting or camera exposure settings.
- Lowering global confidence is not recommended.
- Real occlusion footage was unavailable.
- Real external CCTV accuracy is not established from the 3-frame label sample.
- The benchmark is a single warm-run observation and may vary with Windows CPU scheduling.
- The 1280 x 720 CCTV-style video's suitcase recall was measured only on one labelled frame.
- Real RTSP and ESP32-CAM performance were not tested.

## 10. Final status

| Objective | Status |
|---|---|
| USB camera diagnosis | PASS |
| 80 COCO class verification | PASS |
| Reproducible manual accuracy workflow | PASS |
| Small measured accuracy sample | PASS, limited |
| Real occlusion evaluation | NOT TESTED |
| Controlled occlusion test | PASS |
| Performance benchmark | PASS |
| Configurable image size/person threshold | PASS |
| Frontend build | PASS |
| Tracking/COCO regression tests | PASS |
