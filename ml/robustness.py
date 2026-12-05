"""Robustness stress-tests for the ECHO Event Model (Step 7).

Runs the trained model against PERTURBED versions of the held-out SYNTHETIC
test sequences (clearly labelled synthetic — these are robustness probes,
not real-world metrics) plus handcrafted edge-case probes.

Perturbations (degraded real-world conditions the spec names):
  prefix_60 / prefix_40   partial sequences: only the first 60%/40% of the
                          time window (event may not have completed)
  jitter_3px              tracker jitter: gaussian noise sigma=3px on centers
  dropout_30              missed detections: 30% of observations dropped
  occlusion_25            temporary occlusion: a contiguous 25% chunk removed

Handcrafted probes (correct behaviour = UNKNOWN or a non-event class, never
a confident terminal event):
  person_passes_bag       person walks past a stationary bag, no interaction
  crowd_near_bag          several people mill around a stationary bag
  long_stationary_pickup  pickup after a long stationary period (should be
                          OBJECT_PICKED_UP — genuine event, late in window)

For degraded inputs the desired behaviour is "prefer UNKNOWN over confident
wrong": we therefore report, per perturbation, accuracy on the original
label, UNKNOWN-rate, and the confident-wrong rate (wrong AND conf >= 0.6).
Output: models/echo_event_model/robustness.json
"""
from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import TRAINING_DIR, load_sequences  # noqa: E402
from inference import EchoEventModel  # noqa: E402

ART_DIR = Path(__file__).resolve().parent.parent / "models" / "echo_event_model"
THRESHOLD = 0.60


# ----------------------------------------------------------- perturbations --
def prefix(seq: dict, frac: float) -> dict:
    s = copy.deepcopy(seq)
    ts = [f["timestamp"] for f in s["frames"]]
    cutoff = min(ts) + (max(ts) - min(ts)) * frac
    s["frames"] = [f for f in s["frames"] if f["timestamp"] <= cutoff]
    return s


def jitter(seq: dict, sigma: float, rng: random.Random) -> dict:
    s = copy.deepcopy(seq)
    for f in s["frames"]:
        f["center_x"] += rng.gauss(0, sigma)
        f["center_y"] += rng.gauss(0, sigma)
    return s


def dropout(seq: dict, p: float, rng: random.Random) -> dict:
    s = copy.deepcopy(seq)
    kept = [f for f in s["frames"] if rng.random() > p]
    if len(kept) >= 4:
        s["frames"] = kept
    return s


def occlusion(seq: dict, frac: float, rng: random.Random) -> dict:
    s = copy.deepcopy(seq)
    frames = sorted(s["frames"], key=lambda f: f["timestamp"])
    n = len(frames)
    w = max(1, int(n * frac))
    start = rng.randrange(max(1, n - w))
    s["frames"] = frames[:start] + frames[start + w:]
    return s


# ------------------------------------------------------- handcrafted probes --
def _obs(t, tid, cls, x, y, w=60, h=80):
    return {"timestamp": t, "track_id": tid, "class": cls,
            "center_x": x, "center_y": y, "width": w, "height": h,
            "confidence": 0.9}


def probe_person_passes_bag() -> dict:
    frames = []
    for i in range(48):          # 24s at 2 obs/s
        t = i * 0.5
        frames.append(_obs(t, 1, "backpack", 320 + random.gauss(0, 1),
                           300 + random.gauss(0, 1)))
        if 8 <= t <= 14:         # person crosses the frame, passes the bag
            frames.append(_obs(t, 2, "person", 60 + (t - 8) * 90, 290, 70, 170))
    return {"sequence_id": "probe_person_passes_bag", "frame_w": 640,
            "frame_h": 480, "frames": frames}


def probe_crowd_near_bag() -> dict:
    frames = []
    for i in range(48):
        t = i * 0.5
        frames.append(_obs(t, 1, "backpack", 320 + random.gauss(0, 1),
                           300 + random.gauss(0, 1)))
        for pid, phase in ((2, 0.0), (3, 2.1), (4, 4.2)):
            frames.append(_obs(t, pid, "person",
                               320 + 90 * np.cos(t / 3 + phase),
                               300 + 60 * np.sin(t / 3 + phase), 70, 170))
    return {"sequence_id": "probe_crowd_near_bag", "frame_w": 640,
            "frame_h": 480, "frames": frames}


def probe_long_stationary_pickup() -> dict:
    """Full 36s episode: bag stationary 0-21s, person arrives, grabs it at
    21s, carries it out. Evaluated like the LIVE engine does — rolling 24s
    windows — so early windows may honestly say STATIONARY and the pickup
    must emerge in a later window."""
    frames = []
    for i in range(72):          # 36s at 2 obs/s
        t = i * 0.5
        if t < 18:               # long stationary period
            frames.append(_obs(t, 1, "backpack", 320, 300))
        elif t < 21:             # person arrives at the bag
            frames.append(_obs(t, 1, "backpack", 320, 300))
            frames.append(_obs(t, 2, "person", 320 + (21 - t) * 60, 300, 70, 170))
        elif t < 25:             # bag gone, person walks away with it
            frames.append(_obs(t, 2, "person", 320 + (t - 21) * 80, 300, 70, 170))
        # after 25s: scene empty (person exited with the bag)
    return {"sequence_id": "probe_long_stationary_pickup", "frame_w": 640,
            "frame_h": 480, "frames": frames}


def rolling_windows(seq: dict, window_s: float = 24.0, step_s: float = 4.0):
    """(end_time, windowed_seq) pairs, mirroring ModelEventRule's cadence."""
    frames = sorted(seq["frames"], key=lambda f: f["timestamp"])
    t_max = frames[-1]["timestamp"]
    end = window_s
    while end <= t_max + step_s:
        win = [f for f in frames if end - window_s <= f["timestamp"] <= end]
        if len(win) >= 8:
            yield end, {**seq, "frames": win}
        end += step_s


# -------------------------------------------------------------------- main --
def evaluate(model: EchoEventModel, seqs, labels, name: str) -> dict:
    n = len(seqs)
    correct = unknown = confident_wrong = 0
    confs = []
    for seq, label in zip(seqs, labels):
        out = model.classify(seq)
        pred, conf = out["event_type"], out["confidence"]
        confs.append(conf)
        if pred == "UNKNOWN":
            unknown += 1
            if label == "UNKNOWN":
                correct += 1
        elif pred == label:
            correct += 1
        elif conf >= THRESHOLD:
            confident_wrong += 1
    confs = np.array(confs)
    return {"perturbation": name, "n": n,
            "accuracy": round(correct / n, 4),
            "unknown_rate": round(unknown / n, 4),
            "confident_wrong_rate": round(confident_wrong / n, 4),
            "confidence_mean": round(float(confs.mean()), 4),
            "confidence_p10": round(float(np.percentile(confs, 10)), 4),
            "confidence_p90": round(float(np.percentile(confs, 90)), 4)}


def main():
    random.seed(7)
    rng = random.Random(7)
    model = EchoEventModel.load()
    assert model is not None, "model artifacts missing — run ml/train.py"

    splits = json.loads((TRAINING_DIR / "splits" / "splits.json").read_text())
    test_sessions = set(splits["test"])
    seqs, labels = [], []
    for seq in load_sequences():
        if seq["session_id"] in test_sessions:
            seqs.append(seq)
            labels.append(seq["label"])
    print(f"held-out synthetic test sequences: {len(seqs)}")

    results = [evaluate(model, seqs, labels, "clean")]
    results.append(evaluate(model, [prefix(s, 0.6) for s in seqs], labels, "prefix_60"))
    results.append(evaluate(model, [prefix(s, 0.4) for s in seqs], labels, "prefix_40"))
    results.append(evaluate(model, [jitter(s, 3.0, rng) for s in seqs], labels, "jitter_3px"))
    results.append(evaluate(model, [dropout(s, 0.3, rng) for s in seqs], labels, "dropout_30"))
    results.append(evaluate(model, [occlusion(s, 0.25, rng) for s in seqs], labels, "occlusion_25"))

    probes = []
    for probe, acceptable in (
            (probe_person_passes_bag(), {"UNKNOWN", "OBJECT_STATIONARY"}),
            (probe_crowd_near_bag(), {"UNKNOWN", "OBJECT_STATIONARY",
                                      "CROWD_FORMED"})):
        out = model.classify(probe)
        verdict = "PASS" if out["event_type"] in acceptable else "FAIL"
        probes.append({"probe": probe["sequence_id"],
                       "prediction": out["event_type"],
                       "confidence": round(out["confidence"], 4),
                       "acceptable": sorted(acceptable), "verdict": verdict})
        print(f"probe {probe['sequence_id']:<28} -> {out['event_type']:<20} "
              f"({out['confidence']:.2f})  [{verdict}]")

    # pickup-after-long-stationary: evaluated with the live engine's rolling
    # 24s/4s cadence. PASS requires OBJECT_PICKED_UP to emerge in some window
    # AND no confident wrong terminal verdict (LEFT_BEHIND/DROPPED) anywhere.
    timeline = []
    saw_pickup, bad_terminal = False, False
    for end, win in rolling_windows(probe_long_stationary_pickup()):
        out = model.classify(win)
        timeline.append({"window_end_s": end, "prediction": out["event_type"],
                         "confidence": round(out["confidence"], 4)})
        if out["event_type"] == "OBJECT_PICKED_UP":
            saw_pickup = True
        if out["event_type"] in ("OBJECT_LEFT_BEHIND", "OBJECT_DROPPED") \
                and out["confidence"] >= THRESHOLD:
            bad_terminal = True
    verdict = "PASS" if saw_pickup and not bad_terminal else "FAIL"
    probes.append({"probe": "probe_long_stationary_pickup (rolling windows)",
                   "timeline": timeline, "verdict": verdict})
    tl = " -> ".join(f"{w['window_end_s']:.0f}s:{w['prediction']}"
                     f"({w['confidence']:.2f})" for w in timeline)
    print(f"probe long_stationary_pickup timeline: {tl}  [{verdict}]")

    doc = {"DATA_DISCLAIMER": "Perturbation tests on SYNTHETIC held-out data "
                              "plus handcrafted probes — robustness evidence, "
                              "not real-world accuracy.",
           "threshold": THRESHOLD, "perturbations": results, "probes": probes}
    (ART_DIR / "robustness.json").write_text(json.dumps(doc, indent=2))

    hdr = f"{'perturbation':<14}{'acc':>7}{'unknown':>9}{'conf-wrong':>12}{'conf-mean':>11}"
    print("\n" + hdr)
    for r in results:
        print(f"{r['perturbation']:<14}{r['accuracy']:>7.3f}"
              f"{r['unknown_rate']:>9.3f}{r['confident_wrong_rate']:>12.3f}"
              f"{r['confidence_mean']:>11.3f}")
    print(f"\nsaved -> {ART_DIR / 'robustness.json'}")


if __name__ == "__main__":
    main()
