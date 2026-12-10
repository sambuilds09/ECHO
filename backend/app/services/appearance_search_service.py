"""CPU-only appearance-similarity search using existing person observation crops.

Descriptors use clothing-region HSV color, coarse HSV layout, and grayscale
texture only. They are explicitly similarity scores, not identity embeddings.
No uploaded reference image is persisted.
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import BASE_DIR, SNAPSHOT_DIR
from ..models import Camera, Observation, PersonSessionTrack, PersonTrackPoint


MAX_UPLOAD_BYTES = 12 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


def _safe_snapshot_image(snapshot_path: str) -> np.ndarray | None:
    root = SNAPSHOT_DIR.resolve()
    path = (SNAPSHOT_DIR / snapshot_path).resolve()
    if not path.is_relative_to(root):
        return None
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return image if image is not None and image.size else None


def _bbox_xyxy(bbox: list | tuple, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    x, y, w, h = [float(v) for v in bbox[:4]]
    x1 = max(0, min(frame_w - 1, int(round(x))))
    y1 = max(0, min(frame_h - 1, int(round(y))))
    x2 = max(x1 + 1, min(frame_w, int(round(x + w))))
    y2 = max(y1 + 1, min(frame_h, int(round(y + h))))
    return x1, y1, x2, y2


def _torso_crop(image: np.ndarray, bbox: list | tuple) -> np.ndarray | None:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = _bbox_xyxy(bbox, w, h)
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    # Avoid face/head region and keep the visible torso/clothing band.
    tx1 = max(0, x1 + int(0.22 * bw))
    tx2 = min(w, x2 - int(0.22 * bw))
    ty1 = max(0, y1 + int(0.12 * bh))
    ty2 = min(h, y1 + int(0.78 * bh))
    if tx2 <= tx1 or ty2 <= ty1:
        return None
    crop = image[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (48, 96), interpolation=cv2.INTER_AREA)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 1e-9:
        return 0.0
    return float(np.dot(a, b) / denominator)


def extract_descriptor(crop: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv], [0, 1, 2], None,
        [8, 4, 4],
        [0, 180, 0, 256, 0, 256],
    ).flatten()
    hist = hist / (np.linalg.norm(hist) + 1e-9)

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    texture, _ = np.histogram(magnitude, bins=12, range=(0.0, 1024.0), density=True)
    texture = texture.astype(np.float32)
    texture = texture / (np.linalg.norm(texture) + 1e-9)

    grid = cv2.resize(hsv, (24, 48), interpolation=cv2.INTER_AREA)
    small = cv2.resize(grid, (3, 6), interpolation=cv2.INTER_AREA)
    grid_desc = small.astype(np.float32).flatten()
    grid_desc = grid_desc / (np.linalg.norm(grid_desc) + 1e-9)

    combined = np.concatenate((hist * 0.55, texture * 0.15, grid_desc * 0.30))
    return combined.astype(np.float32)


def _descriptor_from_bbox(image: np.ndarray, bbox: list | tuple) -> np.ndarray | None:
    crop = _torso_crop(image, bbox)
    return extract_descriptor(crop) if crop is not None else None


def validate_and_read_reference(content: bytes, content_type: str | None) -> Image.Image:
    if content_type not in ALLOWED_TYPES:
        raise ValueError("Unsupported image type; upload JPEG, PNG or WebP")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded image exceeds 12 MB")
    if not content:
        raise ValueError("Uploaded image is empty")
    try:
        image = Image.open(io.BytesIO(content))
        image.verify()
        image = Image.open(io.BytesIO(content))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception as exc:
        raise ValueError("Unreadable or invalid image") from exc
    if image.width < 32 or image.height < 32:
        raise ValueError("Image is too small")
    return image


def detect_reference_descriptor(image: Image.Image) -> tuple[np.ndarray, list[float], dict]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is required for uploaded-person detection") from exc

    model_path = BASE_DIR / "backend" / "yolov8n.pt"
    if not model_path.exists():
        model_path = BASE_DIR / "edge" / "yolov8n.pt"
    if not model_path.exists():
        model_path = BASE_DIR / "yolov8n.pt"

    rgb = np.asarray(image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    model = YOLO(str(model_path))
    result = model.predict(
        bgr,
        conf=0.35,
        imgsz=640,
        device="cpu",
        verbose=False,
        classes=[0],
    )[0]
    if result.boxes is None:
        raise ValueError("No person detected in the uploaded image")

    candidates = []
    for box, conf in zip(result.boxes.xyxy, result.boxes.conf):
        x1, y1, x2, y2 = [float(v) for v in box]
        area = max(0.0, (x2 - x1) * (y2 - y1))
        if area > 0:
            candidates.append(([int(x1), int(y1), int(x2 - x1), int(y2 - y1)], float(conf), area))
    if not candidates:
        raise ValueError("No person detected in the uploaded image")
    bbox, confidence, area = max(candidates, key=lambda item: (item[2], item[1]))
    descriptor = _descriptor_from_bbox(bgr, bbox)
    if descriptor is None:
        raise ValueError("Could not crop a usable torso region")
    return descriptor, bbox, {
        "detector": "yolov8n",
        "detector_confidence": round(confidence, 3),
        "bbox": bbox,
        "method": "clothing-region HSV + grayscale texture",
    }


def _camera_names(db: Session) -> dict[str, str]:
    return {
        camera.camera_id: camera.name
        for camera in db.execute(select(Camera)).scalars()
    }


def _bbox_iou(a: list | tuple, b: list | tuple) -> float:
    ax, ay, aw, ah = [float(v) for v in a[:4]]
    bx, by, bw, bh = [float(v) for v in b[:4]]
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / max(1.0, aw * ah + bw * bh - iw * ih)


def _nearest_track(
    db: Session,
    observation: Observation,
    bbox: list,
    scope_track_uid: str | None = None,
) -> tuple[str | None, str | None]:
    q = select(PersonTrackPoint).where(PersonTrackPoint.camera_id == observation.camera_id)
    if observation.recording_id:
        q = q.where(PersonTrackPoint.recording_id == observation.recording_id)
    points = list(db.execute(q).scalars())
    best: PersonTrackPoint | None = None
    best_score = -1.0
    for point in points:
        iou = _bbox_iou(point.bbox, bbox)
        time_distance = abs(float(point.ts) - float(observation.ts))
        score = iou - min(time_distance / 30.0, 1.0)
        if score > best_score:
            best_score = score
            best = point
    if best is None:
        return None, None
    if best_score < 0.05:
        return None, None
    if scope_track_uid and best.person_uid != scope_track_uid:
        return best.person_uid, best.person_track.person_label
    return best.person_uid, best.person_track.person_label


def search_observations(
    db: Session,
    reference_descriptor: np.ndarray,
    recording_id: str | None = None,
    session_id: str | None = None,
    camera_id: str | None = None,
    scope_track_uid: str | None = None,
    offset: int = 0,
    limit: int = 20,
    exclude_observation_id: str | None = None,
) -> dict:
    q = select(Observation)
    if recording_id:
        q = q.where(Observation.recording_id == recording_id)
    if session_id:
        q = q.where(Observation.session_id == session_id)
    if camera_id:
        q = q.where(Observation.camera_id == camera_id)
    observations = list(db.execute(
        q.order_by(Observation.ts.desc()).limit(5000)
    ).scalars())
    camera_names = _camera_names(db)
    candidates = []

    for observation in observations:
        if observation.snapshot_path is None:
            continue
        image = _safe_snapshot_image(observation.snapshot_path)
        if image is None:
            continue
        for item in (observation.objects_json or []):
            if str(item.get("object_class") or "").lower() != "person":
                continue
            bbox = item.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            descriptor = _descriptor_from_bbox(image, bbox)
            if descriptor is None:
                continue
            similarity = _cosine(reference_descriptor, descriptor)
            person_track_uid, person_label = _nearest_track(
                db, observation, bbox, scope_track_uid=scope_track_uid,
            )
            if scope_track_uid is not None and person_track_uid == scope_track_uid:
                continue
            candidates.append({
                "observation_id": observation.observation_id,
                "recording_id": observation.recording_id,
                "session_id": observation.session_id,
                "camera_id": observation.camera_id,
                "camera_name": camera_names.get(observation.camera_id, observation.camera_id),
                "ts": observation.ts,
                "video_offset_s": observation.video_offset_s,
                "frame_w": observation.frame_w,
                "frame_h": observation.frame_h,
                "person_track_id": person_track_uid,
                "person_label": item.get("label") or person_label,
                "bbox": [int(round(float(v))) for v in bbox[:4]],
                "snapshot_url": f"/snapshots/{observation.snapshot_path}",
                "frame_url": (
                    f"/api/recordings/{observation.recording_id}/frame?t={observation.video_offset_s:.3f}"
                    if observation.recording_id and observation.video_offset_s is not None
                    else None
                ),
                "recording_url": (
                    f"/api/recordings/{observation.recording_id}/video"
                    if observation.recording_id
                    else None
                ),
                "visual_similarity": round(max(0.0, min(1.0, similarity)), 4),
            })

    candidates.sort(
        key=lambda candidate: (
            candidate["visual_similarity"],
            candidate["ts"] or 0.0,
        ),
        reverse=True,
    )
    if exclude_observation_id:
        candidates = [
            candidate for candidate in candidates
            if candidate["observation_id"] != exclude_observation_id
        ]
    total = len(candidates)
    page = candidates[max(0, offset):max(0, offset) + min(100, max(1, limit))]
    next_offset = offset + len(page) if offset + len(page) < total else None
    return {
        "provenance": "VISUAL_SIMILARITY",
        "label": "Visual similarity",
        "total": total,
        "offset": offset,
        "limit": limit,
        "next_offset": next_offset,
        "candidates": page,
    }


def descriptor_from_track(db: Session, person_uid: str) -> tuple[np.ndarray, dict, dict]:
    track = db.get(PersonSessionTrack, person_uid)
    if track is None:
        raise LookupError("person track not found")

    point_q = select(PersonTrackPoint).where(PersonTrackPoint.person_uid == person_uid)
    points = list(db.execute(point_q.order_by(PersonTrackPoint.ts.asc())).scalars())
    if not points:
        raise ValueError("The existing person track has no stored person crops")

    obs_q = select(Observation)
    if track.recording_id:
        obs_q = obs_q.where(
            Observation.recording_id == track.recording_id,
            Observation.session_id == track.session_id,
        )
    else:
        obs_q = obs_q.where(
            Observation.session_id == track.session_id,
            Observation.camera_id == track.camera_id,
        )
    observations = list(db.execute(obs_q).scalars())
    if not observations:
        raise ValueError("No persisted observation evidence is available for this person")

    best_descriptor = None
    best_point = None
    best_observation = None
    best_score = -1.0
    for point in points:
        nearest = min(
            observations,
            key=lambda observation: abs(float(observation.ts) - float(point.ts)),
        )
        if nearest.snapshot_path is None:
            continue
        image = _safe_snapshot_image(nearest.snapshot_path)
        if image is None:
            continue
        descriptor = _descriptor_from_bbox(image, point.bbox)
        if descriptor is None:
            continue
        iou = _bbox_iou(point.bbox, point.bbox)
        time_distance = abs(float(nearest.ts) - float(point.ts))
        score = iou - min(time_distance / 30.0, 1.0)
        if score > best_score:
            best_score = score
            best_descriptor = descriptor
            best_point = point
            best_observation = nearest

    if best_descriptor is None or best_point is None or best_observation is None:
        raise ValueError("No usable torso crop is available for this person track")

    reference_info = {
        "person_uid": track.person_uid,
        "person_label": track.person_label,
        "observation_id": best_observation.observation_id,
        "recording_id": track.recording_id,
        "session_id": track.session_id,
        "camera_id": track.camera_id,
        "bbox": best_point.bbox,
        "snapshot_url": f"/snapshots/{best_observation.snapshot_path}",
        "ts": best_point.ts,
        "video_offset_s": best_point.video_offset_s,
        "method": "clothing-region HSV + grayscale texture",
    }
    scope = {
        "recording_id": track.recording_id,
        "session_id": track.session_id,
        "camera_id": track.camera_id,
    }
    return best_descriptor, reference_info, scope
