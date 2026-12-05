"""Historical Video Processing Adapter for ECHO.

Streams frames from an imported local video file through ECHO's existing
YoloByteTrackDetector (YOLO + ByteTrack + dual-model fusion) and
PersonSessionTracker — without loading the full video into RAM, without
creating a separate detector, and without modifying model weights.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Callable

from PIL import Image

from detector import YoloByteTrackDetector
from event_engine import dominant_color
from person_tracker import PersonSessionTracker


def probe_video_metadata(video_path: str | Path) -> dict:
    """Validate and inspect video metadata using OpenCV (no full-file RAM read)."""
    import cv2

    path = Path(video_path)
    if not path.is_file():
        raise ValueError("Video file does not exist")

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Unable to open video stream; file may be corrupted or unsupported")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise ValueError("Video contains no readable frames")
        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        # Count frames reliably when container header omits CAP_PROP_FRAME_COUNT
        last_pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        if frame_count <= 0 or fps <= 0:
            counted = 1
            while counted < 10000:
                ok_n, _ = cap.read()
                if not ok_n:
                    break
                counted += 1
                pos = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if pos > last_pos_ms:
                    last_pos_ms = pos
            if frame_count <= 0:
                frame_count = counted
            if fps <= 0:
                fps = (frame_count / (last_pos_ms / 1000.0)) if last_pos_ms > 0 else 10.0

        fps = fps if 0.1 <= fps <= 240.0 else 10.0
        duration_s = (
            last_pos_ms / 1000.0
            if last_pos_ms > 0 and frame_count > 1
            else (frame_count / fps if fps > 0 else 0.0)
        )
        return {
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frame_count": frame_count,
            "duration_s": round(max(0.0, duration_s), 3),
        }
    finally:
        cap.release()


def iter_imported_video_frames(
    video_path: str | Path,
    camera_id: str,
    base_capture_ts: float = 0.0,
    process_fps: float = 2.0,
    detector=None,
    cancel_check: Callable[[], bool] | None = None,
):
    """Stream-process frames from `video_path` yielding per-sampled-frame dicts.

    - Handles VFR via `CAP_PROP_POS_MSEC` when valid & monotonic, falling back to
      `frame_idx / container_fps`.
    - Preserves `base_capture_ts + offset_s` (never substitutes import_ts).
    - Reliably releases OpenCV `VideoCapture` on completion, error, or cancellation.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open video for processing")

    det_engine = detector if detector is not None else YoloByteTrackDetector(source=None)
    person_tracker = PersonSessionTracker(camera_id=camera_id, min_hits_enter=1, occlusion_grace_s=6.0)

    try:
        container_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (0.1 <= container_fps <= 240.0):
            container_fps = 10.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        min_interval = 1.0 / max(float(process_fps), 0.1)

        frame_idx = 0
        last_offset = -1e18
        prev_pts_s = -1.0
        corrupt_skips = 0
        processed_offsets: list[float] = []

        while True:
            if cancel_check and cancel_check():
                yield {"kind": "cancelled", "processed_offsets": processed_offsets}
                return

            ok, bgr = cap.read()
            if not ok:
                break
            if bgr is None or bgr.size == 0:
                corrupt_skips += 1
                frame_idx += 1
                if corrupt_skips > 50:
                    raise ValueError("Too many unreadable frames while decoding video")
                continue

            pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            pts_s = pts_ms / 1000.0 if pts_ms > 0 else -1.0
            if frame_idx == 0:
                offset_s = 0.0
            elif pts_s > prev_pts_s and pts_s >= 0.0:
                offset_s = pts_s
            else:
                offset_s = max(prev_pts_s + (1.0 / container_fps), frame_idx / container_fps)
            prev_pts_s = offset_s

            if offset_s - last_offset + 1e-6 < min_interval and frame_idx > 0:
                frame_idx += 1
                continue
            last_offset = offset_s
            processed_offsets.append(round(offset_s, 4))

            h, w = bgr.shape[:2]
            ts = float(base_capture_ts) + offset_s

            dets = det_engine.track_frame(bgr)
            pil = Image.fromarray(bgr[:, :, ::-1])  # BGR -> RGB

            p_payload = person_tracker.update(
                dets, ts, frame=pil, frame_w=w, frame_h=h,
            )

            # Build normalized object observation payloads (including non-person objects)
            objects_out: list[dict] = []
            for tid, d in dets:
                if d.cls == "person":
                    p_info = next((p for p in p_payload["people"] if p["raw_track_id"] == tid), None)
                    objects_out.append({
                        "object_class": "person",
                        "label": p_info["person_label"] if p_info else f"Person #{tid}",
                        "bbox": list(d.bbox),
                        "confidence": round(float(d.conf), 4),
                        "track_uid": f"{camera_id}:vid:{tid}",
                    })
                else:
                    color = dominant_color(pil, d.bbox)
                    objects_out.append({
                        "object_class": d.cls,
                        "color": color,
                        "bbox": list(d.bbox),
                        "confidence": round(float(d.conf), 4),
                        "track_uid": f"{camera_id}:vid:{tid}",
                    })

            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=80)
            jpeg_bytes = buf.getvalue()

            progress = (
                min(99.0, round(100.0 * (frame_idx + 1) / total_frames, 1))
                if total_frames > 0 else 0.0
            )
            yield {
                "kind": "frame",
                "frame_index": frame_idx,
                "total_frames": total_frames,
                "offset_s": round(offset_s, 4),
                "ts": round(ts, 4),
                "width": w,
                "height": h,
                "progress": progress,
                "jpeg_bytes": jpeg_bytes,
                "person_payload": p_payload,
                "objects": objects_out,
            }
            frame_idx += 1

        # Flush final exits cleanly if any people remained active at EOF
        if prev_pts_s >= 0:
            end_ts = float(base_capture_ts) + prev_pts_s + 10.0
            p_exit = person_tracker.update([], end_ts)
            if p_exit["events"]:
                yield {
                    "kind": "eof_events",
                    "person_payload": p_exit,
                    "ts": round(end_ts, 4),
                }
    finally:
        cap.release()
