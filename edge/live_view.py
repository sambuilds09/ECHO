"""Annotated live-frame rendering for the dashboard stream (Phase 7).

Draws bounding boxes, class + track ID + confidence labels, FPS and camera
status onto a copy of the frame. Pure PIL — identical output path for DEMO
and MODEL modes.
"""
from __future__ import annotations

import io

from PIL import Image, ImageDraw

GREEN = (80, 240, 140)
DIM = (10, 15, 10)


def annotate(frame: Image.Image, dets, fps: float | None = None,
             status: str = "connected", mode: str = "MODEL",
             person_map: dict[int, str] | None = None,
             activity_map: dict[int, dict] | None = None) -> bytes:
    img = frame.copy()
    if img.width > 960:                      # keep the stream light
        ratio = 960 / img.width
        img = img.resize((960, int(img.height * ratio)))
        scale = ratio
    else:
        scale = 1.0
    d = ImageDraw.Draw(img)
    for tid, det in dets:
        x, y, w, h = [int(v * scale) for v in det.bbox]
        d.rectangle([x, y, x + w, y + h], outline=GREEN, width=2)
        if det.cls == "person" and person_map and tid in person_map:
            label = f"{person_map[tid]} {det.conf:.2f}"
            if activity_map and tid in activity_map:
                activity = activity_map[tid]
                label += f" {str(activity.get('activity', 'unknown')).upper()} {activity.get('confidence', 0.0):.2f}"
        else:
            label = f"{det.cls} #{tid} {det.conf:.2f}"
        d.rectangle([x, y - 14, x + 7 * len(label) + 6, y], fill=GREEN)
        d.text((x + 3, y - 13), label, fill=DIM)
    footer = f"{mode} | {status}" + (f" | {fps:.1f} fps" if fps else "")
    d.rectangle([0, img.height - 16, img.width, img.height], fill=(0, 0, 0))
    d.text((6, img.height - 14), footer, fill=GREEN)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    return buf.getvalue()


def detections_meta(dets, camera_status: dict, mode: str,
                    person_map: dict[int, str] | None = None,
                    frame_quality: dict | None = None,
                    activity_map: dict[int, dict] | None = None) -> dict:
    return {
        "mode": mode,
        "status": camera_status.get("status", "connected"),
        "measured_fps": camera_status.get("measured_fps"),
        "resolution": (f"{camera_status.get('width')}x{camera_status.get('height')}"
                       if camera_status.get("width") else None),
        "source": camera_status.get("source"),
        "reconnect_attempts": camera_status.get("reconnect_attempts", 0),
        "last_error": camera_status.get("last_error"),
        "detections": [{"track_id": tid, "class": det.cls,
                        "person_label": person_map.get(tid) if (det.cls == "person" and person_map) else None,
                        "activity": activity_map.get(tid, {}).get("activity") if (det.cls == "person" and activity_map) else None,
                        "activity_confidence": activity_map.get(tid, {}).get("confidence") if (det.cls == "person" and activity_map) else None,
                        "confidence": round(det.conf, 2),
                        "bbox": list(det.bbox),
                        "centroid": [round(det.centroid[0], 1), round(det.centroid[1], 1)]}
                       for tid, det in dets][:20],
        "object_counts": _counts(dets),
        "frame_quality": frame_quality,
    }


def _counts(dets) -> dict:
    out: dict[str, int] = {}
    for _, det in dets:
        out[det.cls] = out.get(det.cls, 0) + 1
    return out
