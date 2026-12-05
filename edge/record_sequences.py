"""Real-camera sequence recorder for the ECHO Event Model dataset.

Runs the SAME detector stack as live MODEL mode (YOLO + ByteTrack via
YoloByteTrackDetector) and writes observation sequences into
data/training/raw/ in the exact training schema — UNLABELLED
(label: null). Labelling is a separate, human step: ml/label.py.

    cd edge
    python3 record_sequences.py --camera 0 --session sess_desk_01 \
        --notes "desk cam, backpack placed then left" [--max-seconds 120]
    python3 record_sequences.py --camera ../data/some_clip.mp4 --session sess_x

Episode segmentation: a sequence is cut whenever the scene goes quiet
(no confirmed tracks for GAP_S seconds) or MAX_SEQ_S is reached, so one
recording session yields multiple independent sequences.

Metadata honesty:
  source     "real_camera" for device indices / RTSP, "video_file" for files
  synthetic  false
  label      null  (a human assigns it later; never auto-filled)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "training" / "raw"

GAP_S = 4.0          # quiet gap that closes an episode
MAX_SEQ_S = 60.0     # hard cap per sequence
MIN_OBS = 10         # discard episodes with fewer total observations


class SequenceWriter:
    def __init__(self, session_id: str, camera_id: str, source: str,
                 resolution: str, notes: str, out_dir: Path = RAW_DIR):
        self.session_id = session_id
        self.camera_id = camera_id
        self.source = source
        self.resolution = resolution
        self.notes = notes
        self.out_dir = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        self.frames: list[dict] = []
        self.t_first: float | None = None
        self.t_last: float | None = None
        self.n_written = 0

    def add(self, ts: float, track_id: int, cls: str, bbox) -> None:
        x, y, w, h = bbox
        if self.t_first is None:
            self.t_first = ts
        self.t_last = ts
        self.frames.append({
            "timestamp": round(ts - self.t_first, 3), "track_id": int(track_id),
            "class": cls, "x": float(x), "y": float(y),
            "width": float(w), "height": float(h),
            "center_x": float(x + w / 2), "center_y": float(y + h / 2),
        })

    def maybe_cut(self, ts: float, force: bool = False) -> None:
        if self.t_last is None:
            return
        quiet = ts - self.t_last >= GAP_S
        too_long = self.t_last - (self.t_first or self.t_last) >= MAX_SEQ_S
        if not (quiet or too_long or force):
            return
        self.flush()

    def flush(self) -> None:
        if len(self.frames) >= MIN_OBS:
            self.n_written += 1
            seq_id = f"real_{self.session_id}_{self.n_written:03d}"
            w, h = (int(v) for v in self.resolution.split("x"))
            seq = {
                "sequence_id": seq_id,
                "source": self.source,
                "camera_id": self.camera_id,
                "session_id": self.session_id,
                "recorded_at_unix": time.time(),
                "resolution": self.resolution,
                "frame_w": w, "frame_h": h,
                "frames": self.frames,
                "label": None,                 # human labelling only (ml/label.py)
                "metadata": {"synthetic": False, "source": self.source,
                             "notes": self.notes,
                             "recorder": "edge/record_sequences.py v1"},
            }
            path = self.out_dir / f"{seq_id}.json"
            path.write_text(json.dumps(seq))
            print(f"  wrote {path.name}  "
                  f"({len(self.frames)} obs, {self.frames[-1]['timestamp']:.1f}s)")
        self.frames = []
        self.t_first = self.t_last = None


def record(detector, session_id: str, camera_id: str, source_kind: str,
           notes: str, max_seconds: float | None = None,
           out_dir: Path = RAW_DIR) -> int:
    """Consume detector.frames() -> sequences on disk. Returns #sequences.
    `detector` is anything with the standard frames() contract, so the
    function is testable without a physical camera."""
    resolution = None
    writer = None
    t0 = None
    for ts, frame, dets in detector.frames():
        if frame is None:
            continue
        if writer is None:
            resolution = f"{frame.width}x{frame.height}"
            writer = SequenceWriter(session_id, camera_id, source_kind,
                                    resolution, notes, out_dir)
        if t0 is None:
            t0 = ts
        if max_seconds is not None and ts - t0 > max_seconds:
            break
        writer.maybe_cut(ts)
        for track_id, det in dets:
            writer.add(ts, track_id, det.cls, det.bbox)
    if writer is not None:
        writer.flush()
        return writer.n_written
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True,
                    help="device index (0), video file, or rtsp:// url")
    ap.add_argument("--session", required=True,
                    help="unique session id, e.g. sess_desk_01 — ONE physical "
                         "setup per session (split hygiene depends on this)")
    ap.add_argument("--camera-id", default=os.getenv("CAMERA_ID", "cam_rec"))
    ap.add_argument("--notes", default="")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--process-fps", type=float, default=5.0)
    args = ap.parse_args()

    # refuse to overwrite an existing session (leakage / provenance hygiene)
    existing = list(RAW_DIR.glob(f"real_{args.session}_*.json"))
    if existing:
        raise SystemExit(f"session '{args.session}' already has "
                         f"{len(existing)} sequences — use a new session id")

    from detector import YoloByteTrackDetector
    is_file = Path(args.camera).suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")
    source = int(args.camera) if args.camera.isdigit() else args.camera
    detector = YoloByteTrackDetector(source=source, process_fps=args.process_fps)
    kind = "video_file" if is_file else "real_camera"
    print(f"[recorder] session={args.session} source={args.camera} ({kind})")
    n = record(detector, args.session, args.camera_id, kind, args.notes,
               args.max_seconds)
    print(f"[recorder] done: {n} unlabelled sequences in {RAW_DIR}")
    print("[recorder] next: python3 ml/label.py --list   (human labelling)")


if __name__ == "__main__":
    main()
