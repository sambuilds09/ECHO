"""Read-only USB camera and image-quality diagnostics.

Captures a bounded sample, reports the device properties and saves representative
JPEG frames. It never changes camera controls unless --apply-settings is used.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def analyze_frame(frame: np.ndarray) -> dict:
    if frame is None or getattr(frame, "size", 0) == 0:
        return {"valid": False, "reason": "empty frame"}
    h, w = frame.shape[:2]
    if len(frame.shape) != 3 or frame.shape[2] != 3:
        return {"valid": False, "reason": "frame is not 3-channel BGR"}
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    channels = []
    for idx, name in enumerate(("blue", "green", "red")):
        channel = frame[:, :, idx]
        channels.append({
            "channel": name,
            "mean": round(float(channel.mean()), 3),
            "median": round(float(np.median(channel)), 3),
            "min": int(channel.min()),
            "max": int(channel.max()),
            "std": round(float(channel.std()), 3),
        })
    luma_median = float(np.median(gray))
    return {
        "valid": True,
        "width": int(w),
        "height": int(h),
        "luma_mean": round(float(gray.mean()), 3),
        "luma_median": round(luma_median, 3),
        "luma_min": int(gray.min()),
        "luma_max": int(gray.max()),
        "luma_std": round(float(gray.std()), 3),
        "laplacian_variance": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3),
        "channels": channels,
    }


def quality_warning(stats: dict) -> list[str]:
    warnings = []
    if not stats.get("valid"):
        warnings.append(stats.get("reason", "invalid frame"))
        return warnings
    if stats["luma_mean"] < 20:
        warnings.append("Very dark frame: mean luma is below 20.")
    elif stats["luma_mean"] < 40:
        warnings.append("Low-light frame: mean luma is below 40.")
    if stats["laplacian_variance"] < 20:
        warnings.append("Low texture/blur warning: Laplacian variance is below 20.")
    if stats["luma_max"] < 50:
        warnings.append("No strong highlights: maximum luma is below 50.")
    return warnings


def passes_inference_quality(stats: dict,
                             min_mean_luma: float = 20.0,
                             min_laplacian: float = 20.0) -> bool:
    return (
        stats.get("valid", False)
        and float(stats.get("luma_mean", 0)) >= min_mean_luma
        and float(stats.get("laplacian_variance", 0)) >= min_laplacian
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="0")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--save", type=int, default=3)
    parser.add_argument("--out", default="data/camera_diagnostics")
    args = parser.parse_args()

    source = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(source)
    report = {
        "camera": args.camera,
        "backend": cap.getBackendName() if cap.isOpened() else None,
        "opened": cap.isOpened(),
        "pixel_format": int(cap.get(cv2.CAP_PROP_FORMAT)) if cap.isOpened() else None,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap.isOpened() else 0,
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap.isOpened() else 0,
        "reported_fps": round(float(cap.get(cv2.CAP_PROP_FPS)), 3) if cap.isOpened() else 0.0,
        "controls": {},
        "frames": [],
        "warnings": [],
    }
    control_names = {
        "brightness": cv2.CAP_PROP_BRIGHTNESS,
        "contrast": cv2.CAP_PROP_CONTRAST,
        "exposure": cv2.CAP_PROP_EXPOSURE,
        "gain": cv2.CAP_PROP_GAIN,
        "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE,
        "focus": cv2.CAP_PROP_FOCUS,
        "auto_focus": cv2.CAP_PROP_AUTOFOCUS,
    }
    for name, prop in control_names.items():
        if cap.isOpened():
            report["controls"][name] = round(float(cap.get(prop)), 3)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    timestamps = []
    saved = 0
    all_stats = []
    for index in range(max(1, int(args.frames))):
        ok, frame = cap.read()
        if not ok or frame is None:
            all_stats.append({"valid": False, "reason": "frame decode failed"})
            continue
        timestamps.append(time.perf_counter())
        stats = analyze_frame(frame)
        all_stats.append(stats)
        frame_report = {"index": index, **stats}
        report["frames"].append(frame_report)
        if saved < max(0, int(args.save)):
            cv2.imwrite(str(out_dir / f"camera_frame_{index:02d}.jpg"), frame)
            saved += 1
    elapsed = time.perf_counter() - start
    valid_count = sum(1 for s in all_stats if s.get("valid"))
    report["decoded_frames"] = valid_count
    report["elapsed_s"] = round(elapsed, 3)
    report["measured_fps"] = round(valid_count / elapsed, 3) if elapsed > 0 else 0.0
    if timestamps:
        report["first_timestamp_s"] = round(timestamps[0] - start, 6)
    valid = [s for s in all_stats if s.get("valid")]
    if valid:
        report["mean_luma_across_frames"] = round(
            sum(s["luma_mean"] for s in valid) / len(valid), 3
        )
        report["median_luma_across_frames"] = round(
            sum(s["luma_median"] for s in valid) / len(valid), 3
        )
        report["passes_inference_quality"] = passes_inference_quality(valid[-1])
        report["warnings"] = quality_warning(valid[-1])
        report["representative_frame"] = valid[-1]
    else:
        report["passes_inference_quality"] = False
        report["warnings"] = ["No valid decoded frames."]
    cap.release()

    output = Path(args.out) / "diagnostic.json"
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
