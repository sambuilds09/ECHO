"""Feature engineering for the ECHO Event Model.

SINGLE SOURCE OF TRUTH: training (ml/train.py) and runtime inference
(ml/inference.py, edge ModelEventRule) both call extract_features(), so the
representation can never drift between the two.

Input: a "sequence" dict (see ml/README.md / data/training/metadata):
{
  "sequence_id": str, "camera_id": str, "session_id": str,
  "frame_w": int, "frame_h": int,
  "frames": [
    {"timestamp": float, "track_id": int, "class": str,
     "x": float, "y": float, "width": float, "height": float,
     "center_x": float, "center_y": float}, ...
  ],
  "label": str | None,
  "metadata": {"synthetic": bool, ...}
}

Output: fixed-length numpy vector aligned with FEATURE_NAMES.

Design notes:
- All distances are normalised by the frame diagonal, all times by the
  sequence duration -> camera-resolution and clip-length invariant.
- NO person identity features; track IDs are only used for grouping.
- "Focus object" = the longest-observed non-person track (bags, laptops...).
  "Focus person" = the person track that gets closest to the focus object
  (or the longest-observed person when there is no object).
"""
from __future__ import annotations

import math

import numpy as np

MOVE_EPS = 0.012          # per-step displacement (diag-normalised) counted as motion;
                          # set ABOVE typical tracker jitter (sigma~4px/step on 640x360)
                          # so stationary/moving features reflect real movement
NEAR_THRESH = 0.12        # person-object distance (diag-normalised) counted as "near"

FEATURE_NAMES = [
    # global
    "n_tracks", "n_persons", "n_objects", "duration_s",
    # person-count trajectory
    "pc_start", "pc_end", "pc_max", "pc_min", "pc_delta", "pc_slope",
    # focus object kinematics
    "obj_present", "obj_total_path", "obj_net_disp", "obj_mean_speed",
    "obj_max_speed", "obj_moving_frac", "obj_early_moving_frac",
    "obj_late_moving_frac", "obj_initial_stationary_frac",
    "obj_final_stationary_frac", "obj_start_edge_dist", "obj_end_edge_dist",
    "obj_appear_offset", "obj_disappear_offset", "obj_visible_frac",
    "obj_area_mean", "obj_area_rel_change",
    # focus person kinematics
    "per_present", "per_total_path", "per_net_disp", "per_mean_speed",
    "per_moving_frac", "per_start_edge_dist", "per_end_edge_dist",
    "per_appear_offset", "per_disappear_offset", "per_visible_frac",
    # person-object interaction
    "int_min_dist", "int_start_dist", "int_end_dist", "int_near_frac",
    "int_dist_slope", "int_person_recedes",
]


def _group_tracks(frames: list[dict]) -> dict[int, dict]:
    tracks: dict[int, dict] = {}
    for f in sorted(frames, key=lambda r: r["timestamp"]):
        tr = tracks.setdefault(f["track_id"], {"class": f["class"], "obs": []})
        tr["obs"].append((f["timestamp"], f["center_x"], f["center_y"],
                          f.get("width", 0.0), f.get("height", 0.0)))
    return tracks


def _kinematics(obs, diag, t0, t1, w, h):
    """Shared per-track kinematic block. obs: [(t,cx,cy,bw,bh)...] sorted."""
    d = max(t1 - t0, 1e-6)
    ts = [o[0] for o in obs]
    pts = [(o[1], o[2]) for o in obs]
    steps = []
    for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
        steps.append(math.hypot(xb - xa, yb - ya) / diag)
    dts = [max(tb - ta, 1e-6) for ta, tb in zip(ts, ts[1:])]
    total_path = float(sum(steps))
    net = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) / diag
    speeds = [s / dt for s, dt in zip(steps, dts)]
    moving = [s > MOVE_EPS for s in steps]
    third = max(1, len(steps) // 3)
    # initial/final stationary stretch (fraction of sequence duration)
    init_stat = 0.0
    for i, m in enumerate(moving):
        if m:
            break
        init_stat = ts[i + 1] - ts[0]
    fin_stat = 0.0
    for i in range(len(moving) - 1, -1, -1):
        if moving[i]:
            break
        fin_stat = ts[-1] - ts[i]
    if not moving:  # never moved at all
        init_stat = fin_stat = ts[-1] - ts[0]

    def edge_dist(p):
        return min(p[0], w - p[0], p[1], h - p[1]) / max(min(w, h), 1e-6)

    areas = [o[3] * o[4] for o in obs]
    area_mean = float(np.mean(areas)) / (w * h) if areas else 0.0
    area_rel = ((areas[-1] - areas[0]) / max(areas[0], 1e-6)) if areas and areas[0] > 0 else 0.0

    return {
        "total_path": total_path, "net_disp": net,
        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "max_speed": float(max(speeds)) if speeds else 0.0,
        "moving_frac": float(np.mean(moving)) if moving else 0.0,
        "early_moving_frac": float(np.mean(moving[:third])) if moving else 0.0,
        "late_moving_frac": float(np.mean(moving[-third:])) if moving else 0.0,
        "initial_stationary_frac": init_stat / d,
        "final_stationary_frac": fin_stat / d,
        "start_edge_dist": edge_dist(pts[0]), "end_edge_dist": edge_dist(pts[-1]),
        "appear_offset": (ts[0] - t0) / d, "disappear_offset": (t1 - ts[-1]) / d,
        "visible_frac": (ts[-1] - ts[0]) / d,
        "area_mean": area_mean, "area_rel_change": float(np.clip(area_rel, -3, 3)),
    }


def extract_features(sequence: dict) -> np.ndarray:
    frames = sequence.get("frames") or []
    w = float(sequence.get("frame_w") or 640)
    h = float(sequence.get("frame_h") or 360)
    diag = math.hypot(w, h)
    f = dict.fromkeys(FEATURE_NAMES, 0.0)

    if not frames:
        return np.array([f[k] for k in FEATURE_NAMES], dtype=np.float64)

    tracks = _group_tracks(frames)
    ts_all = [fr["timestamp"] for fr in frames]
    t0, t1 = min(ts_all), max(ts_all)
    d = max(t1 - t0, 1e-6)

    persons = {tid: tr for tid, tr in tracks.items() if tr["class"] == "person"}
    objects = {tid: tr for tid, tr in tracks.items() if tr["class"] != "person"}
    f["n_tracks"], f["n_persons"], f["n_objects"] = len(tracks), len(persons), len(objects)
    f["duration_s"] = d

    # person-count trajectory: distinct persons present per time bucket (8 buckets)
    counts = np.zeros(8)
    for tr in persons.values():
        seen = set()
        for t, *_ in tr["obs"]:
            seen.add(min(7, int((t - t0) / d * 8)))
        for b in seen:
            counts[b] += 1
    f["pc_start"] = float(np.mean(counts[:2]))
    f["pc_end"] = float(np.mean(counts[-2:]))
    f["pc_max"], f["pc_min"] = float(counts.max()), float(counts.min())
    f["pc_delta"] = f["pc_end"] - f["pc_start"]
    xs = np.arange(8)
    f["pc_slope"] = float(np.polyfit(xs, counts, 1)[0]) if counts.any() else 0.0

    # focus object = longest-observed non-person track
    obj = max(objects.values(), key=lambda tr: len(tr["obs"])) if objects else None
    if obj:
        k = _kinematics(obj["obs"], diag, t0, t1, w, h)
        f["obj_present"] = 1.0
        for name, val in k.items():
            f[f"obj_{name}"] = val

    # focus person = person closest to the object (else longest-observed)
    per = None
    if persons:
        if obj:
            def min_dist(tr):
                opts = [(o[0], o[1], o[2]) for o in obj["obs"]]
                best = 1e18
                for t, cx, cy, *_ in tr["obs"]:
                    ot = min(opts, key=lambda o: abs(o[0] - t))
                    best = min(best, math.hypot(cx - ot[1], cy - ot[2]))
                return best
            per = min(persons.values(), key=min_dist)
        else:
            per = max(persons.values(), key=lambda tr: len(tr["obs"]))
    if per:
        k = _kinematics(per["obs"], diag, t0, t1, w, h)
        f["per_present"] = 1.0
        for name in ("total_path", "net_disp", "mean_speed", "moving_frac",
                     "start_edge_dist", "end_edge_dist", "appear_offset",
                     "disappear_offset", "visible_frac"):
            f[f"per_{name}"] = k[name]

    # interaction: focus person <-> focus object distance over time
    if obj and per:
        dists = []
        for t, cx, cy, *_ in per["obs"]:
            ot = min(obj["obs"], key=lambda o: abs(o[0] - t))
            dists.append((t, math.hypot(cx - ot[1], cy - ot[2]) / diag))
        dv = [dd for _, dd in dists]
        f["int_min_dist"] = float(min(dv))
        f["int_start_dist"], f["int_end_dist"] = dv[0], dv[-1]
        f["int_near_frac"] = float(np.mean([dd < NEAR_THRESH for dd in dv]))
        tv = [t for t, _ in dists]
        if len(dv) > 2:
            f["int_dist_slope"] = float(np.polyfit(tv, dv, 1)[0]) * d  # dist change/seq
        # person ended far from object relative to their closest approach,
        # or left the scene while the object remained
        obj_last, per_last = obj["obs"][-1][0], per["obs"][-1][0]
        f["int_person_recedes"] = float(
            (dv[-1] > f["int_min_dist"] + 0.5 * NEAR_THRESH) or
            (obj_last - per_last > 0.1 * d))

    return np.array([f[k] for k in FEATURE_NAMES], dtype=np.float64)
