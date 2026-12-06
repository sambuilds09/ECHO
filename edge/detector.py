"""Detector implementations behind one interface.

- YoloByteTrackDetector: real pipeline (Ultralytics YOLOv8n + ByteTrack).
  Used automatically when `ultralytics` is installed and a camera source is set.
- SimulatedDetector: scripted scenario that renders synthetic frames and emits
  detections with stable track IDs — lets the ENTIRE downstream pipeline
  (tracking state machine, event engine, storage, search, evidence) run
  without hardware. The interface is identical, so swapping in a real camera
  is a config change.
"""
from __future__ import annotations

import os
from common import Detection, load_dotenv

load_dotenv()
from everyday_detector import (
    COCO_80_CLASSES,
    TemporalLabelStabilizer,
    bbox_iou,
    fuse_detections,
    normalize_label,
)

# Legacy 15-class subset kept only for reference / explicit filtering via YOLO_CLASSES.
LEGACY_CLASS_WHITELIST = {
    "person", "laptop", "backpack", "handbag", "suitcase",
    "cell phone", "tv", "chair", "book", "bottle",
    "car", "bicycle", "motorcycle", "bus", "truck",
}


def parse_class_whitelist(raw: str | None = None) -> set[str] | None:
    """Return allowed classes or None (= allow all detected classes).

    Default is None so all 80 COCO classes (plus specialized everyday classes)
    can be evaluated without silent filtering. Set YOLO_CLASSES=legacy for the
    original 15-class filter, or a comma-separated list of classes.
    """
    val = raw if raw is not None else os.getenv("YOLO_CLASSES", "all")
    v = val.strip().lower()
    if not v or v in ("all", "*"):
        return None
    if v == "legacy":
        return set(LEGACY_CLASS_WHITELIST)
    return {normalize_label(c) for c in val.split(",") if c.strip()}


# Backwards-compatible alias: None means all 80 COCO classes are enabled.
CLASS_WHITELIST: set[str] | None = parse_class_whitelist()


# ----------------------------------------------------------------------------
# Real detector (runs on Pi/Jetson/laptop with a camera, video file, or RTSP)
# ----------------------------------------------------------------------------
class YoloByteTrackDetector:
    """YOLO + ByteTrack over a CameraSource (Phase 2/3 + Dual-Model Everyday Upgrade).

    Config via constructor or environment:
      YOLO_DETECTOR_MODE (coco|specialized|hybrid, default: coco for safe rollback),
      YOLO_MODEL (yolov8n.pt), YOLO_SPECIALIZED_MODEL (optional specialized .pt),
      YOLO_CONFIDENCE (0.35), YOLO_UNKNOWN_CONFIDENCE (0.25),
      YOLO_CLASSES (all|legacy|<csv>, default: all 80 COCO + specialized),
      COMPUTE_DEVICE (auto|cpu|cuda), PROCESS_FPS (5).
    """

    def __init__(self, source=0, model_path: str | None = None,
                 specialized_model_path: str | None = None,
                 detector_mode: str | None = None,
                 conf: float | None = None, unknown_conf: float | None = None,
                 device: str | None = None, process_fps: float | None = None,
                 loop_file: bool = False, class_whitelist: set[str] | None = None):
        from ultralytics import YOLO  # imported lazily: heavy dependency
        from camera_source import CameraSource

        self.detector_mode = (detector_mode or os.getenv("YOLO_DETECTOR_MODE", "coco")).lower().strip()
        if self.detector_mode not in ("coco", "specialized", "hybrid"):
            self.detector_mode = "coco"

        self.model_path = model_path or os.getenv("YOLO_MODEL", "yolov8n.pt")
        self.specialized_model_path = (
            specialized_model_path or os.getenv("YOLO_SPECIALIZED_MODEL") or None
        )
        self.conf = conf if conf is not None else float(os.getenv("YOLO_CONFIDENCE", "0.35"))
        self.unknown_conf = (
            unknown_conf if unknown_conf is not None
            else float(os.getenv("YOLO_UNKNOWN_CONFIDENCE", "0.25"))
        )
        self.process_fps = process_fps if process_fps is not None else float(
            os.getenv("PROCESS_FPS", "5"))
        self.class_whitelist = (
            class_whitelist if class_whitelist is not None else parse_class_whitelist()
        )

        device = device or os.getenv("COMPUTE_DEVICE", "auto")
        if device == "auto":
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self.device = device

        # Always keep base COCO model available for rollback/hybrid foundation
        self.model = YOLO(self.model_path) if self.detector_mode in ("coco", "hybrid") else None
        self.specialized_model = None
        if self.detector_mode in ("specialized", "hybrid"):
            if self.specialized_model_path and os.path.exists(self.specialized_model_path):
                self.specialized_model = YOLO(self.specialized_model_path)
            else:
                # Safe rollback to COCO when specialized weights are absent
                if self.model is None:
                    self.model = YOLO(self.model_path)
                self.detector_mode = "coco"

        self.stabilizer = TemporalLabelStabilizer(accept_conf=self.conf)
        self.camera = CameraSource(source, loop_file=loop_file) if source is not None else None
        self.last_detections: list = []     # for live-view metadata

    def _raw_predict(self, model, frame, source_tag: str, infer_conf: float) -> list[dict]:
        r = model.predict(frame, conf=infer_conf, device=self.device, verbose=False)[0]
        out: list[dict] = []
        if r.boxes is None:
            return out
        for box, c_val, cls_i in zip(r.boxes.xywh, r.boxes.conf, r.boxes.cls):
            name = normalize_label(str(model.names[int(cls_i)]))
            cx, cy, w, h = [float(v) for v in box]
            out.append({
                "cls": name,
                "conf": float(c_val),
                "bbox": (int(cx - w / 2), int(cy - h / 2), int(w), int(h)),
                "source": source_tag,
            })
        return out

    def track_frame(self, frame) -> list[tuple[int, Detection]]:
        """Run YOLO, fuse detections, and use one shared ByteTrack tracker."""
        if self.detector_mode == "coco":
            r = self.model.track(
                frame, persist=True, conf=self.conf,
                device=self.device, verbose=False,
                tracker="bytetrack.yaml"
            )[0]

            dets = []
            if r.boxes is not None and r.boxes.id is not None:
                for box, tid, conf_v, cls_i in zip(
                    r.boxes.xywh, r.boxes.id, r.boxes.conf, r.boxes.cls
                ):
                    name = normalize_label(str(self.model.names[int(cls_i)]))
                    if self.class_whitelist is not None and name not in self.class_whitelist:
                        continue

                    cx, cy, w, h = [float(v) for v in box]
                    stab_cls, stab_conf = self.stabilizer.update(
                        int(tid), name, float(conf_v)
                    )
                    det = Detection(
                        cls=stab_cls,
                        conf=stab_conf,
                        bbox=(int(cx - w / 2), int(cy - h / 2), int(w), int(h))
                    )
                    dets.append((int(tid), det))
            return dets

        # Initialize one shared ByteTrack tracker for fused detections.
        if getattr(self, "shared_tracker", None) is None:
            from ultralytics.trackers.byte_tracker import BYTETracker
            from ultralytics.utils import IterableSimpleNamespace, YAML
            from ultralytics.utils.checks import check_yaml

            tracker_config = check_yaml("bytetrack.yaml")
            tracker_args = IterableSimpleNamespace(**YAML.load(tracker_config))
            self.shared_tracker = BYTETracker(args=tracker_args)

        import numpy as np
        import torch
        from ultralytics.engine.results import Boxes

        infer_conf = min(self.conf, self.unknown_conf)

        coco_raw = (
            self._raw_predict(self.model, frame, "coco", infer_conf)
            if self.model is not None else []
        )
        spec_raw = (
            self._raw_predict(self.specialized_model, frame, "specialized", infer_conf)
            if self.specialized_model is not None else []
        )

        fused = fuse_detections(
            coco_raw, spec_raw,
            unknown_conf=self.unknown_conf,
            accept_conf=self.conf,
        )

        # Apply the class whitelist before tracking.
        fused = [
            item for item in fused
            if self.class_whitelist is None
            or item["cls"] == "unknown"
            or item["cls"] in self.class_whitelist
        ]

        # ByteTrack input: x1, y1, x2, y2, confidence, class.
        # Class is fixed because ECHO restores semantic labels from fused items.
        rows = []
        for item in fused:
            x, y, w, h = item["bbox"]
            rows.append([
                x, y, x + w, y + h,
                float(item["conf"]), 0
            ])

        height, width = frame.shape[:2]
        data = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
        boxes = Boxes(torch.from_numpy(data), (height, width)).cpu().numpy()

        tracked = self.shared_tracker.update(boxes, frame)

        dets = []
        for track in tracked:
            fused_index = int(track[7])
            track_id = int(track[4])

            if not 0 <= fused_index < len(fused):
                continue

            item = fused[fused_index]
            stab_cls, stab_conf = self.stabilizer.update(
                track_id, item["cls"], item["conf"]
            )

            dets.append((
                track_id,
                Detection(
                    cls=stab_cls,
                    conf=stab_conf,
                    bbox=item["bbox"]
                )
            ))

        return dets

    def frames(self):
        import time
        from PIL import Image

        if self.camera is None:
            return
        min_interval = 1.0 / max(self.process_fps, 0.1)
        last_processed = -1e18
        t0 = time.time()
        file_fps = max(self.camera.state.capture_fps or 10.0, 1.0)

        while True:
            frame = self.camera.read()
            if frame is None:
                if self.camera.state.status in ("ended", "disconnected"):
                    return                      # file finished / gave up
                yield time.time(), None, []     # reconnecting: let agent heartbeat
                continue
            if self.camera.is_file:
                now = t0 + self.camera.state.frames_read / file_fps
            else:
                now = time.time()
            if now - last_processed < min_interval:
                continue
            last_processed = now

            try:
                dets = self.track_frame(frame)
            except Exception:
                continue                        # one bad frame must not kill the loop

            pil = Image.fromarray(frame[:, :, ::-1])  # BGR -> RGB
            self.last_detections = dets
            yield now, pil, dets


# ----------------------------------------------------------------------------
# Simulated detector (scripted demo world)
# ----------------------------------------------------------------------------
from PIL import Image, ImageDraw

W, H = 640, 360

PALETTE = {
    "person":     (235, 180, 120),
    "laptop":     (35, 38, 46),
    "backpack":   (190, 45, 45),
    "bottle":     (45, 95, 195),
    "book":       (220, 205, 165),
    "tv":         (180, 140, 220),
    "cell phone": (140, 220, 160),
    "chair":      (150, 120, 90),
}
SIZES = {  # w, h in px
    "person": (46, 130), "laptop": (64, 40), "backpack": (44, 56),
    "bottle": (22, 48), "book": (46, 34),
    "tv": (110, 70), "cell phone": (18, 32), "chair": (60, 80),
}


class SimObject:
    """One scripted object: present during [t0, t1], moving between waypoints."""
    def __init__(self, track_id, cls, t0, t1, waypoints, conf=0.85, color=None):
        self.track_id, self.cls, self.t0, self.t1 = track_id, cls, t0, t1
        self.waypoints = waypoints  # [(t, x, y), ...] centroid positions
        self.conf = conf
        self.color = color

    def at(self, t):
        if not (self.t0 <= t <= self.t1):
            return None
        wp = self.waypoints
        if t <= wp[0][0]:
            x, y = wp[0][1], wp[0][2]
        elif t >= wp[-1][0]:
            x, y = wp[-1][1], wp[-1][2]
        else:
            for (ta, xa, ya), (tb, xb, yb) in zip(wp, wp[1:]):
                if ta <= t <= tb:
                    f = (t - ta) / max(tb - ta, 1e-6)
                    x, y = xa + f * (xb - xa), ya + f * (yb - ya)
                    break
        w, h = SIZES[self.cls]
        # deterministic jitter: seeded by (track_id, sim-time) so every run of
        # the simulation produces identical detections (Phase 2 requirement)
        import random
        rng = random.Random(self.track_id * 1_000_003 + int(round(t, 1) * 10))
        jx, jy = rng.uniform(-2, 2), rng.uniform(-2, 2)
        conf = min(0.95, max(0.4, self.conf + rng.uniform(-0.06, 0.06)))
        return Detection(cls=self.cls, conf=conf,
                         bbox=(int(x - w / 2 + jx), int(y - h / 2 + jy), w, h))


def _room_background(name: str, tint) -> Image.Image:
    img = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(img)
    for y in range(H):  # wall gradient
        k = y / H
        d.line([(0, y), (W, y)], fill=(int(tint[0] * (0.55 + 0.25 * k)),
                                       int(tint[1] * (0.55 + 0.25 * k)),
                                       int(tint[2] * (0.55 + 0.25 * k))))
    d.rectangle([0, int(H * 0.72), W, H], fill=(int(tint[0] * 0.38), int(tint[1] * 0.36), int(tint[2] * 0.34)))  # floor
    d.rectangle([W - 120, 60, W - 60, int(H * 0.72)], outline=(200, 200, 210), width=3)  # door
    d.text((W - 112, 66), "DOOR", fill=(210, 210, 220))
    d.rectangle([40, 150, 300, 158], fill=(90, 70, 55))     # table
    d.rectangle([60, 158, 68, 220], fill=(80, 62, 48))
    d.rectangle([272, 158, 280, 220], fill=(80, 62, 48))
    d.text((10, 8), name, fill=(235, 235, 245))
    return img


def _draw_object(d: ImageDraw.ImageDraw, det: Detection, color=None):
    x, y, w, h = det.bbox
    c = color or PALETTE.get(det.cls, (200, 200, 200))
    if det.cls == "person":
        d.ellipse([x + w // 2 - 11, y, x + w // 2 + 11, y + 22], fill=c)          # head
        d.rounded_rectangle([x + 6, y + 24, x + w - 6, y + int(h * 0.62)], 8, fill=c)  # body
        d.rectangle([x + 10, y + int(h * 0.62), x + w // 2 - 3, y + h], fill=(70, 70, 90))
        d.rectangle([x + w // 2 + 3, y + int(h * 0.62), x + w - 10, y + h], fill=(70, 70, 90))
    elif det.cls == "tv":
        d.rounded_rectangle([x, y, x + w, y + h - 8], 4, fill=(30, 30, 36), outline=c, width=3)
        d.rectangle([x + w // 2 - 8, y + h - 8, x + w // 2 + 8, y + h], fill=c)
    elif det.cls == "laptop":
        d.polygon([(x, y + h), (x + w, y + h), (x + w - 8, y + h // 2), (x + 8, y + h // 2)], fill=c)
        d.rounded_rectangle([x + 6, y, x + w - 6, y + h // 2], 3, fill=c, outline=(95, 110, 130), width=2)
    elif det.cls == "bottle":
        d.rectangle([x + w // 3, y, x + 2 * w // 3, y + 10], fill=(200, 210, 225))
        d.rounded_rectangle([x, y + 8, x + w, y + h], 5, fill=c, outline=(210, 225, 245), width=2)
    elif det.cls == "book":
        d.rounded_rectangle([x, y, x + w, y + h], 3, fill=c, outline=(120, 105, 85), width=2)
        d.line([(x + 8, y + 4), (x + 8, y + h - 4)], fill=(120, 105, 85), width=2)
    else:
        d.rounded_rectangle([x, y, x + w, y + h], 6, fill=c, outline=tuple(min(255, v + 40) for v in c), width=2)


class SimulatedDetector:
    """Replays a scripted scenario. frames() yields the same tuple shape as the
    real detector: (sim_ts, frame, [(track_id, Detection)])."""
    def __init__(self, camera_name: str, tint, objects: list[SimObject],
                 duration: float, step: float = 5.0):
        self.bg = _room_background(camera_name, tint)
        self.objects = objects
        self.duration = duration
        self.step = step

    def frames(self):
        t = 0.0
        while t <= self.duration:
            frame = self.bg.copy()
            d = ImageDraw.Draw(frame)
            dets = []
            for obj in self.objects:
                det = obj.at(t)
                if det is not None:
                    _draw_object(d, det, color=obj.color)
                    dets.append((obj.track_id, det))
            yield t, frame, dets
            t += self.step
