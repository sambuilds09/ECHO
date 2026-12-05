# ECHO Everyday-Object Training & Kaggle GPU Guide

This guide covers preparing Kaggle YOLO datasets, training a specialized everyday-object detector on Kaggle Notebooks (GPU), exporting the trained model back to Windows, and running ECHO in **COCO**, **Specialized**, or **Hybrid** mode with instant rollback.

---

## 1. Architecture Summary

- **Base Model (`coco`)**: Original [yolov8n.pt](file:///C:/Users/YASMIN/OneDrive/Desktop/ECHO/yolov8n.pt) (80 COCO classes) — kept completely untouched for zero regression and instant rollback.
- **Specialized Model (`specialized`)**: Fine-tuned from pretrained `yolov8n.pt` on non-COCO everyday classes ([ml/everyday_taxonomy.json](file:///C:/Users/YASMIN/OneDrive/Desktop/ECHO/ml/everyday_taxonomy.json)) to avoid class conflicts and catastrophic forgetting.
- **Hybrid Fusion (`hybrid`)**: Runs Base COCO + Specialized models, normalizes aliases, resolves cross-model IoU overlaps, applies temporal label voting per track (`TemporalLabelStabilizer`), and emits `unknown` when confidence or class margin is unreliable.
- **COCO Whitelist Fix**: `edge/detector.py` now enables **all 80 COCO classes** by default (`YOLO_CLASSES=all`). Set `YOLO_CLASSES=legacy` to restore the original 15-class filter if desired.

---

## 2. Optional Local Dataset Preparation & Validation

Before uploading a dataset to Kaggle (or to audit local YOLO datasets without downloading anything large):

```powershell
python ml/prepare_everyday_dataset.py `
  --sources path\to\kaggle_dataset_1 path\to\kaggle_dataset_2 `
  --out-dir data\everyday_prepared `
  --train-ratio 0.75 --val-ratio 0.15 --test-ratio 0.10
```

What this enforces:
- Validates every image (`PIL.Image.verify`) and `.txt` bounding box (`0 <= xc,yc <= 1`, `0 < w,h <= 1`, valid class ID, non-degenerate area).
- Remaps raw labels using `ml/everyday_taxonomy.json` aliases and excludes COCO classes by default (`--include-coco` overrides if needed).
- Prevents train/val/test leakage using **SHA-256** exact dedup, **64-bit dHash** near-duplicate clustering, and burst/frame filename grouping.
- Add `--dry-run` to inspect validation counts and leakage checks without copying files.

---

## 3. Kaggle Notebook Training Instructions (Cloud GPU)

1. Open Kaggle → **Create → New Notebook** (or import `ml/kaggle_train_everyday_yolo.ipynb`).
2. In the right-hand **Notebook Settings**:
   - **Accelerator**: Select **GPU T4 x2** or **GPU P100**.
   - **Internet**: **On** (required on first run to download `yolov8n.pt` pretrained weights and `ultralytics`).
3. Click **+ Add Input** and attach your verified Kaggle YOLO datasets (e.g., *HomeObjects-3K*, *Glasses Detection*, *Kitchen-Utensils*, *Tools LinkedAI*).
4. In **Cell 1 (Configuration)** of `ml/kaggle_train_everyday_yolo.ipynb`:
   - Add each attached dataset to `DATASET_SOURCES`:
     ```python
     DATASET_SOURCES = [
         {"name": "homeobjects_3k", "path": "/kaggle/input/homeobjects-3k", "license": "Apache-2.0"},
     ]
     ```
   - Or set `PREPREPARED_DATA_YAML = "/kaggle/input/.../data.yaml"` if you uploaded an already-prepared dataset.
   - Adjust `TARGET_CLASSES`, `EPOCHS`, `BATCH_SIZE`, `IMG_SIZE`, and `BASE_MODEL` as needed.
5. Run all cells (`Run All`).
   - Cell 3 validates annotations, prevents train/val/test leakage, and prints `manifest.json`.
   - Cell 4 fine-tunes from pretrained `BASE_MODEL` (`yolov8n.pt`) on GPU.
   - Cell 5 evaluates `val` and held-out `test` splits.
   - Cell 6 packages `/kaggle/working/echo_everyday_model.zip` containing `best.pt`, `best.onnx` (if enabled), `classes.json`, `training_summary.json`, and `manifest.json`.
6. Download `echo_everyday_model.zip` from Kaggle's **Output** panel.

---

## 4. Local Windows Integration & Rollback

1. Extract `echo_everyday_model.zip` into:
   ```text
   ECHO/models/echo_everyday/
   ├── best.pt
   ├── classes.json
   ├── manifest.json
   └── training_summary.json
   ```
2. Configure `.env` (or environment variables) to enable **Hybrid** mode:
   ```env
   YOLO_DETECTOR_MODE=hybrid
   YOLO_MODEL=yolov8n.pt
   YOLO_SPECIALIZED_MODEL=models/echo_everyday/best.pt
   YOLO_CLASSES=all
   YOLO_CONFIDENCE=0.35
   YOLO_UNKNOWN_CONFIDENCE=0.25
   COMPUTE_DEVICE=cpu
   ```
3. Run the edge agent as usual:
   ```powershell
   cd edge
   python edge_agent.py --camera 0 --camera-id cam_01 --camera-name "Desk Camera"
   ```

### Instant Rollback to Original COCO Model
Set `YOLO_DETECTOR_MODE=coco` (or unset `YOLO_SPECIALIZED_MODEL`). `YoloByteTrackDetector` also automatically rolls back to `coco` if `YOLO_SPECIALIZED_MODEL` is missing on disk.

---

## 5. Evaluating COCO vs. Specialized vs. Hybrid on Unseen Webcam Images

Capture unseen real webcam images into `data/eval_webcam/images/` (with optional YOLO `.txt` ground-truth annotations in `data/eval_webcam/labels/` and `data/eval_webcam/data.yaml`), then run:

```powershell
python ml/evaluate_everyday_models.py `
  --images-dir data\eval_webcam\images `
  --labels-dir data\eval_webcam\labels `
  --data-yaml data\eval_webcam\data.yaml `
  --coco-weights yolov8n.pt `
  --specialized-weights models\echo_everyday\best.pt `
  --modes coco specialized hybrid `
  --device cpu `
  --out ml\everyday_benchmark.json
```

If `--labels-dir` is omitted, the script reports CPU inference speed (`mean_ms`, `p95_ms`, `fps`) and prediction/`unknown` counts without fabricating accuracy metrics.
