# ECHO Trainable Intelligence — the ECHO Event Model

## Why

Pretrained object detection (YOLO) tells ECHO **what is visible** in a frame.
It cannot tell ECHO **what happened**: that a backpack carried through the
room was *left behind*, that an object was *picked up*, that a stationary
thing *moved*. Those are temporal patterns over tracking observations.

The **ECHO Event Model** is a trained classifier that converts a window of
structured observations — `(timestamp, track_id, class, bbox)` per frame —
into one of 10 semantic event classes:

```
PERSON_ENTERED   PERSON_EXITED     OBJECT_MOVED      OBJECT_LEFT_BEHIND
OBJECT_PICKED_UP OBJECT_DROPPED    CROWD_FORMED      CROWD_DISPERSED
OBJECT_STATIONARY                  UNKNOWN
```

`UNKNOWN` is a first-class citizen: ambiguous observations are never forced
into a known class, and any prediction below the confidence threshold
(default **0.60**, env `ECHO_EVENT_MODEL_THRESHOLD`) is demoted to UNKNOWN.

## Pipeline

```
Detection (YOLO / simulator)
  → Tracking (ByteTrack + TrackManager)
  → Temporal observation window (per-track centroid/bbox history)
  → ml/features.py  (43 engineered features, resolution/duration invariant)
  → ECHO Event Model (sklearn HistGradientBoosting, CPU-only)
  → Semantic event  (meta.source = "echo_event_model")
  → Existing memory (DB + vector store + evidence frames)
  → Existing search ("Where was the backpack left?")
```

Integration point: `edge/rules/model_events.py` — the model is **one more
rule inside the existing EventEngine**, not a second pipeline. It only emits
the classes no deterministic rule covers (`object_left_behind`,
`object_picked_up`, `object_dropped`, `object_stationary`, `object_moved`);
person entry/exit and crowd events stay with the proven deterministic rules.
If the artifact or scikit-learn is missing, the rule disables itself and
ECHO behaves exactly as before.

### Decision timing (important design point)

LEFT_BEHIND and DROPPED differ **only in what the person does after the
object stops**. A prefix window is therefore inherently ambiguous. The rule
layer decides **when** the episode is complete (object settled ≥ 8 s AND the
person has departed ≥ 4 s or stably stayed near), the model decides **what**
it was, and the terminal verdict must persist across 2 consecutive
evaluations before an event is emitted.

## Model architecture

- `HistGradientBoostingClassifier` (scikit-learn), 43 engineered temporal
  features, ~300 boosting iterations with early stopping.
- Chosen deliberately over a neural network: the sample size
  (~2k sequences of engineered features) is gradient-boosting territory,
  it trains in ~1–2 s on CPU, provides `predict_proba` for the UNKNOWN
  threshold, and avoids PyTorch entirely (Torch import is blocked by the
  Windows Enterprise Code Integrity policy on the target machine — this
  layer never touches it).
- A hand-written `RuleBaseline` over the same features is the honest
  reference point (see metrics below).

## Dataset

`data/training/` — schema documented in `metadata/dataset.json`:

```
raw/        reserved for manually-labelled REAL camera sequences (same schema,
            metadata.synthetic=false) — drop-in replacement path
sequences/  one JSONL per class (2 200 synthetic sequences, 220/class)
labels/     labels.csv
processed/  features.npz (X, y, ids, sessions, feature names)
splits/     splits.json — split BY SESSION (70/15/15), never by frame or
            sequence, so near-identical sequences cannot leak across splits
metadata/   dataset.json (counts, seed, generator version, schema, disclaimer)
```

**All current training data is SYNTHETIC** — parametrised scenario
generators over ECHO's observation schema with tracker-like noise (jitter,
dropout, variable sampling 1.5–3 Hz, variable duration 12–30 s). Every
sequence and the dataset metadata are explicitly marked `synthetic`.

## Reproduce

```bash
python3 ml/dataset.py     # generate dataset + extract features  (~5 s)
python3 ml/train.py       # baseline vs model, save artifacts    (~5 s)
python3 ml/evaluate.py    # re-evaluate saved artifact on test   (~2 s)
python3 -m pytest ml/tests -q
```

Artifacts → `models/echo_event_model/` (model.joblib ~0.5 MB, classes.json,
feature_schema.json, metrics.json, config.json).

## Results (synthetic test split, 381 sequences — NOT a real-world claim)

Dataset hardened on 2026-10-02 with hard negatives (person passing a
stationary bag, crowd milling near a stationary bag, object track vanishing
at pickup) after `ml/robustness.py` probes exposed confident-wrong verdicts
on those patterns in the previous model (see `ml/FAILURE_ANALYSIS.md`).

| metric      | rule baseline | trained model |
|-------------|--------------:|--------------:|
| accuracy    | 0.672         | **0.992**     |
| macro F1    | 0.666         | **0.991**     |

Full per-class metrics + confusion matrix: `models/echo_event_model/metrics.json`
and `python3 ml/evaluate.py`. Robustness under degraded inputs (truncation,
jitter, dropout, occlusion + edge-case probes):
`models/echo_event_model/robustness.json` / `python3 ml/robustness.py`.
Performance (`models/echo_event_model/performance.json`): classify latency
median 4.3 ms / p95 6.3 ms on CPU, 1.98 MB artifact, evaluated per camera
every 4 s over a 24 s window — never per frame.

## Real-camera data: record → label → train

No real-camera dataset exists in this repository yet (the development
environment has no physical camera). The full pipeline is built, tested,
and refuses to fabricate results until enough human-labelled real data
exists (≥50 sequences across ≥4 sessions, ≥2 classes).

```bash
# 1. RECORD — one session id per physical recording session
cd edge
python3 record_sequences.py --camera 0 --session sess_desk_evening_01 \
    --camera-id cam_rec --notes "desk cam, evening light, backpack + laptop"
# writes UNLABELLED sequences (label: null, synthetic: false)
# to data/training/raw/real_<session>_<NNN>.json

# 2. LABEL — a human watches the recording and assigns ground truth
python3 ml/label.py --list
python3 ml/label.py --show real_sess_desk_evening_01_001
python3 ml/label.py --label real_sess_desk_evening_01_001 OBJECT_LEFT_BEHIND \
    --notes "bag left by chair, person exits left"
# model predictions are NEVER ground truth; --suggest is display-only

# 3. TRAIN / EVALUATE on real data (session-level split, honest refusal
#    below the minimum dataset size)
python3 ml/train.py --data real    # real only
python3 ml/train.py --data both    # synthetic train + real train, REAL val/test
# artifacts -> models/echo_event_model_real/ (deployed model untouched;
# point ECHO_EVENT_MODEL_DIR at it to switch)
```

### Recording protocol (what to capture on a machine with a camera)

- **Sessions**: many short sessions beat one long one — the split is BY
  SESSION, so ≥4 sessions are required and more sessions = better leakage
  safety. One `--session` id per physical setup.
- **Vary between sessions**: camera position and distance, lighting
  (day/evening/artificial), background, number of people (0–3+).
- **Objects**: everyday items YOLO knows — backpack, handbag, laptop,
  bottle, cell phone. No unrealistic staging to inflate metrics.
- **Priority classes**: OBJECT_MOVED, OBJECT_STATIONARY,
  OBJECT_LEFT_BEHIND, OBJECT_PICKED_UP, OBJECT_DROPPED first; then
  PERSON_ENTERED/EXITED and CROWD_FORMED/DISPERSED.
- **LEFT_BEHIND vs DROPPED discipline**: left-behind = place the object,
  then *walk out of frame* and stay out ≥5 s. Dropped = place it and
  *remain nearby*. Record both so the episode-completeness gate is tested,
  not bypassed.
- **UNKNOWN is a real label**: sequences where nothing completed (a pass-by,
  a truncated approach) should be labelled UNKNOWN, never forced into a
  class.
- Each sequence carries `sequence_id, source, camera_id, session_id,
  recorded_at_unix, resolution, label, synthetic:false` — real and
  synthetic data are never mixed without this metadata.

## End-to-end demo

```bash
cd backend && python3 -m uvicorn app.main:app --port 8000   # terminal 1
cd edge && python3 run_model_demo.py                        # terminal 2
# then search: "Where was the backpack left?"
```

Expected: rules produce person appear/last-seen + crowd formed/dispersed;
the model produces object_moved → object_stationary → **object_left_behind**
for the backpack, searchable with evidence frames and labelled
**MODEL-DERIVED EVENT**.

## Provenance

Model events carry `meta.source="echo_event_model"`. Search labels them
**MODEL-DERIVED EVENT** (vs OBSERVED / PREDICTED / SIMULATED / POSSIBLE
MATCH) and answers are classification-framed: *"Observed visual evidence was
classified by the ECHO Event Model as OBJECT_LEFT_BEHIND: …"* — a model
prediction is never presented as a direct observation.

## Research angle

ECHO explores a trainable semantic-memory layer that converts continuous
object-tracking observations into structured physical-world events that can
be indexed, searched, compared, and grounded with visual evidence. No claim
of state-of-the-art performance, general scene understanding, or identity
recognition is made; track IDs are camera-local and no person-identity or
person-appearance features are used.

## Limitations (honest)

1. Trained **only on synthetic sequences** so far; the 98.5% test accuracy
   measures learnability of the scripted patterns, not real-world skill.
2. Real-camera inference is wired and runs live, but no real footage with
   non-person objects has been captured yet, so no model event has been
   validated on real video (the test video contains only people).
3. Single-object focus per window; simultaneous multi-object interactions
   share person context but are classified independently.
4. DEMO scenario sampling (5 s steps) is below the model's minimum
   observation density, so the standard `--sim` replay is rules-only by
   construction (`run_model_demo.py` uses 1 s steps).
5. Windows/laptop deployment: scikit-learn + joblib only; if even sklearn is
   unavailable, ECHO silently falls back to deterministic rules everywhere.
