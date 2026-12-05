"""Dataset generation + loading for the ECHO Event Model.

HONESTY CONTRACT
----------------
Every sequence produced here is SYNTHETIC: controlled temporal scenarios
sampled from parametrised generators over ECHO's structured-observation
schema (the same shape the real tracker produces). Each sequence carries
``metadata.synthetic = true`` and the generator name, and the dataset-level
metadata repeats it. Results on this data measure whether the model can
learn the temporal patterns — they are NOT real-world performance claims.
Real-camera sequences can later be dropped into data/training/raw/ with the
same schema (metadata.synthetic=false) and everything downstream reuses them.

Layout written under data/training/:
    raw/        (reserved for future manually-labelled real-camera sequences)
    sequences/  one JSONL file per class: <label>.jsonl
    labels/     labels.csv  (sequence_id,label,session_id,camera_id,synthetic)
    processed/  features.npz (X, y, sequence_ids, session_ids, feature_names)
    splits/     splits.json  (session-level train/val/test assignment)
    metadata/   dataset.json (counts, seed, generator version, schema doc)

Split strategy (documented, leakage-safe):
    Sequences are generated in SESSIONS (a session = one simulated camera
    recording). The split is BY SESSION, never by sequence or frame, so
    near-identical neighbouring sequences can never straddle train/test.
"""
from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

import numpy as np

from features import extract_features, FEATURE_NAMES

GENERATOR_VERSION = "synth_v1"
ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = ROOT / "data" / "training"

CLASSES = [
    "PERSON_ENTERED", "PERSON_EXITED", "OBJECT_MOVED", "OBJECT_LEFT_BEHIND",
    "OBJECT_PICKED_UP", "OBJECT_DROPPED", "CROWD_FORMED", "CROWD_DISPERSED",
    "OBJECT_STATIONARY", "UNKNOWN",
]

OBJECT_CLASSES = ["backpack", "handbag", "suitcase", "laptop", "cell phone", "chair"]
W, H = 640, 360


# ---------------------------------------------------------------- helpers ---
def _interp(waypoints, t):
    """Piecewise-linear (t,x,y) interpolation, clamped at the ends."""
    if t <= waypoints[0][0]:
        return waypoints[0][1], waypoints[0][2]
    if t >= waypoints[-1][0]:
        return waypoints[-1][1], waypoints[-1][2]
    for (ta, xa, ya), (tb, xb, yb) in zip(waypoints, waypoints[1:]):
        if ta <= t <= tb:
            f = (t - ta) / max(tb - ta, 1e-9)
            return xa + f * (xb - xa), ya + f * (yb - ya)
    return waypoints[-1][1], waypoints[-1][2]


def _emit(rng, tracks, duration, hz):
    """tracks: [(track_id, cls, waypoints, (bw,bh), t_on, t_off)] -> frames[]"""
    frames = []
    step = 1.0 / hz
    t = 0.0
    while t <= duration + 1e-9:
        for tid, cls, wps, (bw, bh), t_on, t_off in tracks:
            if not (t_on <= t <= t_off):
                continue
            if rng.random() < 0.05:            # detector dropout
                continue
            cx, cy = _interp(wps, t)
            cx += rng.gauss(0, 3)              # tracker jitter
            cy += rng.gauss(0, 3)
            cx = min(max(cx, 1), W - 1)
            cy = min(max(cy, 1), H - 1)
            bw_j = bw * rng.uniform(0.92, 1.08)
            bh_j = bh * rng.uniform(0.92, 1.08)
            frames.append({
                "timestamp": round(t, 3), "track_id": tid, "class": cls,
                "x": round(cx - bw_j / 2, 1), "y": round(cy - bh_j / 2, 1),
                "width": round(bw_j, 1), "height": round(bh_j, 1),
                "center_x": round(cx, 1), "center_y": round(cy, 1),
            })
        t += step
    return frames


def _border_point(rng):
    side = rng.choice(["left", "right", "top", "bottom"])
    if side == "left":
        return 5, rng.uniform(60, H - 40)
    if side == "right":
        return W - 5, rng.uniform(60, H - 40)
    if side == "top":
        return rng.uniform(40, W - 40), 5
    return rng.uniform(40, W - 40), H - 5


def _interior(rng):
    return rng.uniform(0.25 * W, 0.75 * W), rng.uniform(0.3 * H, 0.75 * H)


def _interior_far_from(rng, x, y, tries: int = 12):
    """Interior point as far as possible from (x, y) — bounded sampling, never
    loops forever (the interior region is small, large gaps may not exist)."""
    best, best_d = None, -1.0
    for _ in range(tries):
        px, py = _interior(rng)
        dd = math.hypot(px - x, py - y)
        if dd > best_d:
            best, best_d = (px, py), dd
    return best


PERSON_BOX = (46, 120)


def _obj_box(rng):
    s = rng.uniform(0.7, 1.3)
    return (55 * s, 60 * s)


# ------------------------------------------------------- class generators ---
# Each returns (tracks, duration). Track tuple:
#   (track_id, class, waypoints[(t,x,y)], (bw,bh), t_on, t_off)

def g_person_entered(rng, d):
    bx, by = _border_point(rng)
    ix, iy = _interior(rng)
    t_in = rng.uniform(0.05, 0.3) * d
    t_arrive = t_in + rng.uniform(0.2, 0.4) * d
    return [(1, "person", [(t_in, bx, by), (t_arrive, ix, iy), (d, ix + rng.uniform(-15, 15), iy)],
             PERSON_BOX, t_in, d)], d


def g_person_exited(rng, d):
    ix, iy = _interior(rng)
    bx, by = _border_point(rng)
    t_leave = rng.uniform(0.35, 0.6) * d
    t_gone = min(t_leave + rng.uniform(0.15, 0.3) * d, 0.9 * d)
    return [(1, "person", [(0, ix, iy), (t_leave, ix, iy), (t_gone, bx, by)],
             PERSON_BOX, 0, t_gone)], d


def g_object_moved(rng, d):
    ax, ay = _interior(rng)
    bx2, by2 = _interior_far_from(rng, ax, ay)
    t_move = rng.uniform(0.3, 0.5) * d
    t_done = t_move + rng.uniform(0.1, 0.2) * d
    cls = rng.choice(OBJECT_CLASSES)
    tracks = [(2, cls, [(0, ax, ay), (t_move, ax, ay), (t_done, bx2, by2), (d, bx2, by2)],
               _obj_box(rng), 0, d)]
    if rng.random() < 0.7:  # the person who moves it
        px, py = _border_point(rng)
        tracks.append((1, "person",
                       [(0.1 * d, px, py), (t_move, ax + 20, ay), (t_done, bx2 + 20, by2),
                        (d, bx2 + rng.uniform(10, 40), by2)],
                       PERSON_BOX, 0.1 * d, d))
    return tracks, d


def g_object_left_behind(rng, d):
    bx, by = _border_point(rng)
    sx, sy = _interior(rng)
    ex, ey = _border_point(rng)
    t_in = rng.uniform(0.02, 0.1) * d
    t_stop = rng.uniform(0.3, 0.45) * d
    t_leave = t_stop + rng.uniform(0.1, 0.2) * d
    t_gone = min(t_leave + rng.uniform(0.15, 0.25) * d, 0.92 * d)
    cls = rng.choice(["backpack", "handbag", "suitcase", "laptop"])
    person = (1, "person", [(t_in, bx, by), (t_stop, sx, sy), (t_leave, sx, sy), (t_gone, ex, ey)],
              PERSON_BOX, t_in, t_gone)
    obj = (2, cls, [(t_in, bx + 14, by + 18), (t_stop, sx + 16, sy + 22), (d, sx + 16, sy + 22)],
           _obj_box(rng), t_in, d)
    return [person, obj], d


def g_object_picked_up(rng, d):
    sx, sy = _interior(rng)
    bx, by = _border_point(rng)
    ex, ey = _border_point(rng)
    t_in = rng.uniform(0.05, 0.2) * d
    t_reach = rng.uniform(0.3, 0.65) * d
    t_out = min(t_reach + rng.uniform(0.25, 0.4) * d, 0.95 * d)
    cls = rng.choice(["backpack", "handbag", "suitcase", "laptop"])
    person = (1, "person", [(t_in, bx, by), (t_reach, sx + 12, sy), (t_out, ex, ey)],
              PERSON_BOX, t_in, t_out)
    if rng.random() < 0.5:
        # realistic with live YOLO: object track simply VANISHES when grabbed
        # (occluded by the person / carried out of detectability)
        obj = (2, cls, [(0, sx, sy), (t_reach, sx, sy)], _obj_box(rng), 0, t_reach)
    else:
        # tracker keeps following the carried object to the exit
        obj = (2, cls, [(0, sx, sy), (t_reach, sx, sy), (t_out, ex + 10, ey + 14)],
               _obj_box(rng), 0, t_out)
    return [person, obj], d


def g_object_dropped(rng, d):
    bx, by = _border_point(rng)
    sx, sy = _interior(rng)
    t_in = rng.uniform(0.02, 0.1) * d
    t_stop = rng.uniform(0.4, 0.55) * d
    cls = rng.choice(["backpack", "handbag", "cell phone", "laptop"])
    # person stays in the vicinity after dropping (vs LEFT_BEHIND: departs)
    person = (1, "person",
              [(t_in, bx, by), (t_stop, sx, sy),
               (0.75 * d, sx + rng.uniform(-45, 45), sy + rng.uniform(-30, 30)),
               (d, sx + rng.uniform(-45, 45), sy + rng.uniform(-30, 30))],
              PERSON_BOX, t_in, d)
    obj = (2, cls, [(t_in, bx + 14, by + 16), (t_stop, sx + 14, sy + 20), (d, sx + 14, sy + 20)],
           _obj_box(rng), t_in, d)
    return [person, obj], d


def g_crowd_formed(rng, d):
    n_final = rng.randint(5, 8)
    tracks = []
    for i in range(n_final):
        ix, iy = _interior(rng)
        if i < 2:   # initially present
            tracks.append((i + 1, "person", [(0, ix, iy), (d, ix + rng.uniform(-20, 20), iy)],
                           PERSON_BOX, 0, d))
        else:
            bx, by = _border_point(rng)
            t_in = rng.uniform(0.1, 0.55) * d
            tracks.append((i + 1, "person",
                           [(t_in, bx, by), (t_in + 0.12 * d, ix, iy), (d, ix, iy)],
                           PERSON_BOX, t_in, d))
    return tracks, d


def g_crowd_dispersed(rng, d):
    n_start = rng.randint(5, 8)
    tracks = []
    for i in range(n_start):
        ix, iy = _interior(rng)
        if i < rng.randint(0, 2):  # a couple may linger
            tracks.append((i + 1, "person", [(0, ix, iy), (d, ix, iy)], PERSON_BOX, 0, d))
        else:
            bx, by = _border_point(rng)
            t_leave = rng.uniform(0.25, 0.7) * d
            t_gone = min(t_leave + 0.12 * d, 0.95 * d)
            tracks.append((i + 1, "person",
                           [(0, ix, iy), (t_leave, ix, iy), (t_gone, bx, by)],
                           PERSON_BOX, 0, t_gone))
    return tracks, d


def g_object_stationary(rng, d):
    """Object stationary from t=0 (never carried in). Hard-negative modes:
    people passing/milling NEAR the object without a completed interaction —
    must NOT be confused with LEFT_BEHIND/DROPPED (in those, the object
    appears mid-sequence, brought by a person)."""
    sx, sy = _interior(rng)
    cls = rng.choice(OBJECT_CLASSES)
    tracks = [(2, cls, [(0, sx, sy), (d, sx, sy)], _obj_box(rng), 0, d)]
    mode = rng.random()
    if mode < 0.40:
        if rng.random() < 0.5:  # unrelated distant person wandering
            px, py = _interior_far_from(rng, sx, sy)
            tracks.append((1, "person",
                           [(0, px, py), (0.5 * d, px + rng.uniform(-40, 40), py),
                            (d, px, py + rng.uniform(-30, 30))],
                           PERSON_BOX, 0, d))
    elif mode < 0.70:  # person crosses the frame, passing CLOSE to the object
        b1, b2 = _border_point(rng), _border_point(rng)
        t_a = rng.uniform(0.15, 0.5) * d
        t_b = min(t_a + rng.uniform(0.15, 0.3) * d, 0.95 * d)
        near_y = sy + rng.uniform(-25, 25)
        tracks.append((1, "person",
                       [(t_a, *b1), ((t_a + t_b) / 2, sx + rng.uniform(-30, 30), near_y),
                        (t_b, *b2)], PERSON_BOX, t_a, t_b))
    else:              # 2-4 people milling around the stationary object
        for i in range(rng.randint(2, 4)):
            pts = []
            t0p = rng.uniform(0, 0.2) * d
            for k in range(4):
                ang = rng.uniform(0, 6.283)
                r = rng.uniform(45, 130)
                pts.append((t0p + k * (d - t0p) / 3,
                            sx + r * math.cos(ang), sy + r * math.sin(ang)))
            tracks.append((3 + i, "person", pts, PERSON_BOX, t0p, d))
    return tracks, d


def g_unknown(rng, d):
    """Ambiguous partial patterns that deliberately fit no class."""
    mode = rng.randint(0, 3)
    if mode == 0:    # person wanders the interior the whole time
        pts = [(f * d / 4, *_interior(rng)) for f in range(5)]
        return [(1, "person", pts, PERSON_BOX, 0, d)], d
    if mode == 1:    # person + object coexist, never interact, nothing changes
        sx, sy = _interior(rng)
        px, py = _interior_far_from(rng, sx, sy)
        return [(2, rng.choice(OBJECT_CLASSES), [(0, sx, sy), (d, sx, sy)], _obj_box(rng), 0, d),
                (1, "person", [(0, px, py), (0.6 * d, px + 30, py - 20), (d, px, py)],
                 PERSON_BOX, 0, d)], d
    if mode == 2:    # truncated: person approaches object, sequence ends there
        sx, sy = _interior(rng)
        bx, by = _border_point(rng)
        return [(2, rng.choice(OBJECT_CLASSES), [(0, sx, sy), (d, sx, sy)], _obj_box(rng), 0, d),
                (1, "person", [(0.3 * d, bx, by), (d, sx + 60, sy)], PERSON_BOX, 0.3 * d, d)], d
    # two persons crossing paths
    a1, a2 = _border_point(rng), _border_point(rng)
    b1, b2 = _border_point(rng), _border_point(rng)
    return [(1, "person", [(0.1 * d, *a1), (0.9 * d, *b1)], PERSON_BOX, 0.1 * d, 0.9 * d),
            (3, "person", [(0.15 * d, *a2), (0.85 * d, *b2)], PERSON_BOX, 0.15 * d, 0.85 * d)], d


GENERATORS = {
    "PERSON_ENTERED": g_person_entered, "PERSON_EXITED": g_person_exited,
    "OBJECT_MOVED": g_object_moved, "OBJECT_LEFT_BEHIND": g_object_left_behind,
    "OBJECT_PICKED_UP": g_object_picked_up, "OBJECT_DROPPED": g_object_dropped,
    "CROWD_FORMED": g_crowd_formed, "CROWD_DISPERSED": g_crowd_dispersed,
    "OBJECT_STATIONARY": g_object_stationary, "UNKNOWN": g_unknown,
}


# ------------------------------------------------------------- generation ---
def generate_dataset(per_class: int = 220, n_sessions: int = 36, seed: int = 42,
                     out_dir: Path = TRAINING_DIR) -> dict:
    rng = random.Random(seed)
    sessions = [f"synth_sess_{i:03d}" for i in range(n_sessions)]
    session_cam = {s: f"cam_synth_{i % 6 + 1:02d}" for i, s in enumerate(sessions)}

    for sub in ("raw", "sequences", "labels", "processed", "splits", "metadata"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    all_rows, n_total = [], 0
    for label in CLASSES:
        path = out_dir / "sequences" / f"{label}.jsonl"
        with path.open("w") as fh:
            for i in range(per_class):
                d = rng.uniform(12, 30)
                hz = rng.uniform(1.5, 3.0)
                tracks, dur = GENERATORS[label](rng, d)
                frames = _emit(rng, tracks, dur, hz)
                session = rng.choice(sessions)
                seq = {
                    "sequence_id": f"seq_{label.lower()}_{i:05d}",
                    "camera_id": session_cam[session],
                    "session_id": session,
                    "frame_w": W, "frame_h": H,
                    "frames": frames,
                    "label": label,
                    "metadata": {"synthetic": True, "generator": GENERATOR_VERSION,
                                 "generator_fn": GENERATORS[label].__name__, "seed": seed},
                }
                fh.write(json.dumps(seq) + "\n")
                all_rows.append((seq["sequence_id"], label, session,
                                 session_cam[session], True))
                n_total += 1

    with (out_dir / "labels" / "labels.csv").open("w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["sequence_id", "label", "session_id", "camera_id", "synthetic"])
        wtr.writerows(all_rows)

    # session-level split 70/15/15
    rng.shuffle(sessions)
    n_tr = int(0.7 * len(sessions))
    n_va = int(0.15 * len(sessions))
    splits = {"train": sessions[:n_tr], "val": sessions[n_tr:n_tr + n_va],
              "test": sessions[n_tr + n_va:],
              "strategy": "split by session (simulated recording); no sequence or "
                          "frame is ever shared across train/val/test"}
    (out_dir / "splits" / "splits.json").write_text(json.dumps(splits, indent=2))

    meta = {
        "generator_version": GENERATOR_VERSION, "seed": seed,
        "classes": CLASSES, "per_class": per_class, "total_sequences": n_total,
        "n_sessions": n_sessions,
        "synthetic": True,
        "disclaimer": "ALL sequences are synthetic scenario simulations over ECHO's "
                      "structured observation schema. Metrics on this data do NOT "
                      "represent real-world performance. Replace/augment with "
                      "manually labelled real-camera sequences in raw/ (same schema, "
                      "metadata.synthetic=false) for real validation.",
        "sequence_schema": {
            "sequence_id": "str", "camera_id": "str", "session_id": "str",
            "frame_w": "int", "frame_h": "int",
            "frames": [{"timestamp": "float s", "track_id": "int (camera-local)",
                        "class": "str COCO-style", "x": "float px", "y": "float px",
                        "width": "float px", "height": "float px",
                        "center_x": "float px", "center_y": "float px"}],
            "label": "one of classes", "metadata": {"synthetic": "bool"},
        },
    }
    (out_dir / "metadata" / "dataset.json").write_text(json.dumps(meta, indent=2))
    return meta


# ------------------------------------------------------- real data (raw/) ---
RAW_DIR = TRAINING_DIR / "raw"

# honest minimums before real-data training is allowed (preliminary even then)
REAL_MIN_SEQUENCES = 50
REAL_MIN_SESSIONS = 4      # >=2 train + 1 val + 1 test after session split
REAL_MIN_CLASSES = 2


def load_real_sequences(raw_dir: Path = RAW_DIR, labelled_only: bool = True):
    """Human-labelled real sequences. Refuses records not explicitly marked
    synthetic:false, and (by default) records without a human label."""
    if not raw_dir.exists():
        return
    for path in sorted(raw_dir.glob("*.json")):
        seq = json.loads(path.read_text())
        if seq.get("metadata", {}).get("synthetic", True):
            continue                      # never silently mix synthetic in
        if labelled_only:
            if not seq.get("label"):
                continue
            if seq.get("metadata", {}).get("labeled_by") != "human":
                continue                  # model predictions are NOT ground truth
        yield seq


def real_dataset_summary(raw_dir: Path = RAW_DIR) -> dict:
    per_class: dict[str, int] = {}
    sessions: set = set()
    n = 0
    for seq in load_real_sequences(raw_dir):
        n += 1
        per_class[seq["label"]] = per_class.get(seq["label"], 0) + 1
        sessions.add(seq.get("session_id", "?"))
    unlabelled = sum(1 for _ in load_real_sequences(raw_dir, labelled_only=False)) - n
    return {"n_labelled": n, "n_unlabelled": unlabelled,
            "per_class": per_class, "sessions": sorted(sessions),
            "n_sessions": len(sessions)}


def real_data_sufficient(summary: dict) -> tuple[bool, str]:
    if summary["n_labelled"] < REAL_MIN_SEQUENCES:
        return False, (f"only {summary['n_labelled']} human-labelled real "
                       f"sequences (need >= {REAL_MIN_SEQUENCES})")
    if summary["n_sessions"] < REAL_MIN_SESSIONS:
        return False, (f"only {summary['n_sessions']} real sessions "
                       f"(need >= {REAL_MIN_SESSIONS} for a leakage-safe split)")
    if len(summary["per_class"]) < REAL_MIN_CLASSES:
        return False, f"only {len(summary['per_class'])} classes represented"
    return True, "ok"


def build_real_arrays(raw_dir: Path = RAW_DIR, seed: int = 42):
    """Features + session-level 70/15/15 split for real data. Raises with an
    honest message when the dataset is insufficient."""
    summary = real_dataset_summary(raw_dir)
    ok, why = real_data_sufficient(summary)
    if not ok:
        raise RuntimeError(f"real dataset insufficient for training: {why}. "
                           f"Record and human-label more sessions "
                           f"(edge/record_sequences.py + ml/label.py).")
    X, y, sessions = [], [], []
    for seq in load_real_sequences(raw_dir):
        X.append(extract_features(seq))
        y.append(seq["label"])
        sessions.append(seq.get("session_id", "?"))
    X = np.vstack(X)
    y = np.array(y)
    sessions = np.array(sessions)
    uniq = sorted(set(sessions.tolist()))
    rng = random.Random(seed)
    rng.shuffle(uniq)
    n_tr = max(1, int(0.7 * len(uniq)))
    n_va = max(1, int(0.15 * len(uniq)))
    parts = {"train": set(uniq[:n_tr]), "val": set(uniq[n_tr:n_tr + n_va]),
             "test": set(uniq[n_tr + n_va:])}
    masks = {p: np.array([s in allowed for s in sessions])
             for p, allowed in parts.items()}
    split_doc = {p: sorted(parts[p]) for p in parts}
    split_doc["strategy"] = ("real data split BY RECORDING SESSION; held-out "
                             "test sessions were never seen in training")
    return X, y, sessions, masks, split_doc, summary


# ---------------------------------------------------------------- loading ---
def load_sequences(data_dir: Path = TRAINING_DIR):
    for path in sorted((data_dir / "sequences").glob("*.jsonl")):
        with path.open() as fh:
            for line in fh:
                yield json.loads(line)


def build_features(data_dir: Path = TRAINING_DIR) -> dict:
    """Extract features for every sequence -> processed/features.npz"""
    X, y, sids, sessions = [], [], [], []
    for seq in load_sequences(data_dir):
        X.append(extract_features(seq))
        y.append(seq["label"])
        sids.append(seq["sequence_id"])
        sessions.append(seq["session_id"])
    X = np.vstack(X)
    out = data_dir / "processed" / "features.npz"
    np.savez_compressed(out, X=X, y=np.array(y), sequence_ids=np.array(sids),
                        session_ids=np.array(sessions),
                        feature_names=np.array(FEATURE_NAMES))
    return {"n": len(y), "dim": X.shape[1], "path": str(out)}


def load_split_arrays(data_dir: Path = TRAINING_DIR):
    z = np.load(data_dir / "processed" / "features.npz", allow_pickle=False)
    splits = json.loads((data_dir / "splits" / "splits.json").read_text())
    masks = {}
    for part in ("train", "val", "test"):
        allowed = set(splits[part])
        masks[part] = np.array([s in allowed for s in z["session_ids"]])
    return z, masks, splits


if __name__ == "__main__":
    meta = generate_dataset()
    print(f"generated {meta['total_sequences']} synthetic sequences "
          f"({meta['per_class']}/class x {len(meta['classes'])} classes)")
    info = build_features()
    print(f"features: {info['n']} x {info['dim']} -> {info['path']}")
