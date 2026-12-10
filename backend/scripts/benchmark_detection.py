"""Benchmark YOLO/ByteTrack processing at configured sampling FPS."""
import json
import os
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent.parent
EDGE = ROOT / "edge"
if str(EDGE) not in sys.path:
    sys.path.insert(0, str(EDGE))

from video_processor import iter_imported_video_frames


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--fps", nargs="+", type=float, default=[1.0, 2.0, 5.0])
    args = parser.parse_args()
    video = (ROOT / args.video).resolve()

    process = psutil.Process(os.getpid())
    results = []
    for processing_fps in args.fps:
        process.cpu_percent(None)
        start = time.time()
        frames = detections = 0
        classes = {}
        for message in iter_imported_video_frames(
            video,
            camera_id="benchmark",
            base_capture_ts=0.0,
            process_fps=processing_fps,
        ):
            if message["kind"] == "frame":
                frames += 1
                detections += len(message["objects"])
                for item in message["objects"]:
                    cls = item["object_class"]
                    classes[cls] = classes.get(cls, 0) + 1
        elapsed = time.time() - start
        results.append({
            "processing_fps": processing_fps,
            "processed_frames": frames,
            "detections": detections,
            "classes": classes,
            "wall_seconds": round(elapsed, 3),
            "effective_processing_fps": round(frames / elapsed, 3),
            "cpu_percent": process.cpu_percent(None),
            "rss_mb": round(process.memory_info().rss / 1024 / 1024, 1),
        })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
