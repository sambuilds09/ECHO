# ECHO Event Model — Failure Analysis (Step 12)

> Scope disclaimer: everything below is measured on **synthetic held-out
> data, handcrafted probes, and real-YOLO runs over photo-animated test
> footage**. No real-camera event dataset exists in this environment (no
> physical camera). Nothing here is a real-world accuracy claim.

## 1. Failures found and fixed during hardening (2026-10-02)

These were discovered by `ml/robustness.py` probes against the previous
model (`hgb_v1`, trained on the pre-hardening dataset) and are documented
rather than hidden:

| Probe | Old model verdict | Why it failed | Fix |
|---|---|---|---|
| Person passes stationary bag (no interaction) | OBJECT_LEFT_BEHIND @ 1.00 — **confidently wrong** | Training STATIONARY sequences never contained a person passing close by; "stationary bag + person present then absent" matched the LEFT_BEHIND pattern | Added hard-negative mode to the STATIONARY generator: person crosses frame passing within ~30px of the object. Key discriminator is principled: a stationary object exists from t=0; a left-behind object *appears mid-sequence, carried in* |
| Crowd mills near stationary bag | OBJECT_DROPPED @ 0.99 — **confidently wrong** | Same gap: no "2–4 people milling around a stationary object" negatives existed | Added milling-crowd mode to the STATIONARY generator |
| Pickup after long stationary period | UNKNOWN @ 1.00 (safe but a miss) | Training PICKED_UP always kept tracking the carried object; with real YOLO the object usually *vanishes* when grabbed. Also the single test window ended 2.5s after the grab | Added vanish-at-grab variant (50%) to the PICKED_UP generator; probe now evaluated with the live engine's rolling 24s/4s cadence |

After retraining, all three probes PASS. The pickup probe timeline is the
desired commitment behaviour: `24s: OBJECT_STATIONARY (0.69, low confidence
at the ambiguous moment) → 28s: OBJECT_PICKED_UP (1.00)`.

Note: even before the fix, the **edge-side ModelEventRule episode-
completeness gate** blocked failures 1–2 from ever becoming stored events
(post-terminal block + person-departure logic). The hardening moves the
honesty one layer down, into the model itself. The gate is unchanged.

## 2. Residual weaknesses (current model, measured)

From `models/echo_event_model/robustness.json` (381 synthetic held-out
sequences):

| Condition | Accuracy | UNKNOWN rate | Confident-wrong rate |
|---|---|---|---|
| clean | 0.992 | 0.087 | 0.005 |
| prefix 60% (incomplete episode) | 0.659 | 0.278 | **0.129** |
| prefix 40% | 0.507 | 0.346 | **0.194** |
| jitter 3px | 0.990 | 0.097 | 0.003 |
| 30% detection dropout | 0.961 | 0.105 | 0.016 |
| 25% contiguous occlusion | 0.958 | 0.105 | 0.021 |

- **Main residual weakness: truncated prefixes.** When an episode is cut
  before completion, the model raises UNKNOWN substantially (good) but
  still produces 13–19% confident-wrong verdicts — typically an in-progress
  LEFT_BEHIND prefix read as DROPPED, the exact confusion the live
  ModelEventRule episode-completeness gate exists to suppress (it refuses
  to commit terminal verdicts until settle + departure criteria hold, then
  requires 2 consecutive agreeing evaluations). In live operation this
  failure class is gated; on raw windows it remains.
- Confusion matrix (clean): essentially diagonal; remaining errors are
  UNKNOWN→STATIONARY (2) and MOVED→STATIONARY (1). STATIONARY precision
  0.903 is the lowest number in the table — ambiguous near-still sequences
  get absorbed into STATIONARY.
- Tracking failures: ByteTrack ID switches split one physical object into
  two tracks; a split mid-episode can truncate the feature window (behaves
  like the prefix rows above).
- Real-video sanity check: on photo-animated footage (people appear via
  photo cut, no real entry motion) the model suggested **UNKNOWN (0.63)** —
  it did not hallucinate PERSON_ENTERED. Honest human label: UNKNOWN.

## 3. What we cannot measure here

Real-camera failure modes (motion blur, lighting shifts, true occlusion
geometry, YOLO false classes on real objects) require real recordings.
The recorder + labelling + evaluation pipeline is ready
(`edge/record_sequences.py`, `ml/label.py`, `ml/train.py --data real`);
training/eval refuse to run until ≥50 human-labelled sequences across ≥4
sessions exist.
