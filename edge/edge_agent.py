"""ECHO edge agent — main loop.

Modes:
  DEMO  : python edge_agent.py --sim
          deterministic scripted scenario, no camera/GPU/internet needed
  MODEL : python edge_agent.py --camera 0                  (USB webcam)
          python edge_agent.py --camera data/test.mp4      (video file)
          python edge_agent.py --camera rtsp://...         (IP camera)

Environment (all optional, CLI flags win):
  CAMERA_SOURCE, CAMERA_NAME, CAMERA_ID, BACKEND_URL, ECHO_API_KEY,
  YOLO_MODEL, YOLO_CONFIDENCE, COMPUTE_DEVICE, PROCESS_FPS

Pipeline (both modes): capture -> detect -> track -> event rules ->
evidence -> uplink, plus annotated live frames + heartbeats for the dashboard.
"""
from __future__ import annotations

import argparse
import io
import os
import time

from track_manager import TrackManager
from common import load_dotenv
from event_engine import EventEngine
from person_tracker import PersonSessionTracker
from ring_buffer import RingBuffer
from uplink import Uplink
import live_view

load_dotenv()


def run_camera(camera_id: str, detector, uplink: Uplink, cfg: dict,
               mode: str = "DEMO", live_fps: float = 3.0,
               heartbeat_every: float = 3.0, snapshot_every: float | None = None,
               record: bool = False):
    run_id = f"r{int(time.time()) % 100000}"
    tm = TrackManager(camera_id, run_id,
                      min_hits=cfg.get("min_hits", 5),
                      conf_event=cfg.get("conf_event", 0.55),
                      lost_timeout=cfg.get("lost_timeout", 30.0))
    person_tracker = PersonSessionTracker(
        camera_id=camera_id,
        min_hits_enter=cfg.get("person_min_hits", 2),
        occlusion_grace_s=cfg.get("occlusion_grace_s", 6.0),
    )
    ring = RingBuffer(seconds=cfg.get("ring_seconds", 150.0))
    engine = EventEngine(camera_id, cfg, ring, uplink)
    print(f"[{camera_id}] event model: "
          + ("ACTIVE (trained ECHO Event Model, threshold "
             f"{engine.model_rule.model.threshold})" if engine.model_rule
             else "unavailable -> deterministic rules only"))
    camera = getattr(detector, "camera", None)      # CameraSource in MODEL mode
    last_live = last_beat = -1e9
    last_frame = None
    active_recording_id = uplink.start_recording(camera_id, fps=live_fps) if record else None

    for ts, frame, dets in detector.frames():
        now = time.time()
        if frame is None:                            # camera dropped: stay honest
            if now - last_beat >= heartbeat_every and camera is not None:
                uplink.send_heartbeat(camera_id, live_view.detections_meta(
                    [], camera.status_dict(), mode))
                last_beat = now
            continue

        ring.push(ts, frame)
        newly_lost = tm.update(dets, ts)
        engine.on_frame(tm.active_eventworthy(), newly_lost, ts)
        p_payload = person_tracker.update(
            dets, ts, frame=frame, frame_w=frame.width, frame_h=frame.height,
        )
        person_map = {p["raw_track_id"]: p["person_label"] for p in p_payload["people"]}
        activity_map = {
            p["raw_track_id"]: {
                "activity": p.get("activity", "unknown"),
                "confidence": p.get("activity_confidence", 0.0),
            }
            for p in p_payload["people"]
        }
        if p_payload["people"] or p_payload["events"]:
            uplink.send_person_frame(p_payload)
        last_frame = (ts, frame)

        cam_status = camera.status_dict() if camera is not None else {
            "status": "simulated", "measured_fps": None}
        interval = snapshot_every if snapshot_every is not None else 1.0 / live_fps
        if now - last_live >= interval:
            last_live = now
            jpeg = live_view.annotate(frame, dets,
                                      fps=cam_status.get("measured_fps"),
                                      status=cam_status.get("status", "simulated"),
                                      mode=mode, person_map=person_map,
                                      activity_map=activity_map)
            raw_jpeg = None
            if active_recording_id:
                buf = io.BytesIO()
                frame.save(buf, format="JPEG", quality=80)
                raw_jpeg = buf.getvalue()
            meta = live_view.detections_meta(
                dets, cam_status, mode, person_map=person_map,
                activity_map=activity_map,
            )
            meta["frame_quality"] = getattr(detector, "last_quality", None)
            meta["people"] = p_payload["people"]
            resp = uplink.send_snapshot(camera_id, jpeg, ts, meta=meta, raw_jpeg=raw_jpeg)
            if isinstance(resp, dict) and resp.get("recording_id") is not None:
                active_recording_id = resp.get("recording_id")
            elif isinstance(resp, dict) and "recording_active" in resp and not resp["recording_active"]:
                active_recording_id = None
        if now - last_beat >= heartbeat_every:
            last_beat = now
            uplink.send_heartbeat(camera_id,
                                  live_view.detections_meta(
                                      dets, cam_status, mode,
                                      person_map=person_map,
                                      frame_quality=getattr(detector, "last_quality", None),
                                      activity_map=activity_map,
                                  ))

    # end of stream: flush remaining person exits & stop recording if started
    if last_frame:
        ts = last_frame[0] + cfg.get("lost_timeout", 30.0) + 1
        p_exit = person_tracker.update([], ts)
        if p_exit["events"]:
            uplink.send_person_frame(p_exit)
        newly_lost = tm.update([], ts)
        newly_lost = [t for t in newly_lost
                      if last_frame[0] - t.last_seen > cfg.get("lost_timeout", 30.0)]
        engine.on_frame([], newly_lost, ts)
    if record and active_recording_id:
        uplink.stop_recording(camera_id, active_recording_id)
    if camera is not None:
        uplink.send_heartbeat(camera_id, live_view.detections_meta(
            [], camera.status_dict(), mode))
        camera.release()
    uplink.flush()
    print(f"[{camera_id}] done: {engine.emitted} events emitted, {uplink.sent} delivered")


def _register(backend, key, camera_id, name, location, mode):
    import requests
    try:
        requests.post(f"{backend}/api/cameras", json={
            "camera_id": camera_id, "name": name,
            "location_desc": location, "mode": mode},
            headers={"X-Echo-Key": key}, timeout=10)
    except requests.RequestException:
        pass  # backend may come up later; ingest will auto-create the camera


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=os.getenv("BACKEND_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--camera", default=os.getenv("CAMERA_SOURCE"),
                    help="camera index / video file / RTSP url (MODEL mode)")
    ap.add_argument("--camera-id", default=os.getenv("CAMERA_ID", "cam_01"))
    ap.add_argument("--camera-name", default=os.getenv("CAMERA_NAME"))
    ap.add_argument("--loop", action="store_true", help="loop a video file source")
    ap.add_argument("--process-fps", type=float,
                    default=float(os.getenv("PROCESS_FPS", "5")))
    ap.add_argument("--record", action="store_true",
                    help="start and save a synchronized local video recording")
    args = ap.parse_args()
    key = os.getenv("ECHO_API_KEY", "dev-key")

    cfg = {"min_hits": 5, "conf_event": 0.55, "lost_timeout": 30.0,
           "crowd_n": 4, "crowd_sustain_s": 10.0}

    if args.sim:
        from scenario import CAMERAS, DURATION
        for cid, meta in CAMERAS.items():
            _register(args.backend, key, cid, meta["name"],
                      meta["location_desc"], "demo")
        offset = time.time() - DURATION       # scenario ends "now"
        for cid, meta in CAMERAS.items():
            uplink = Uplink(args.backend, api_key=key,
                            outbox_path=f"outbox_{cid}.db", sim_time_offset=offset)
            print(f"[{cid}] replaying DEMO scenario ({meta['name']}) ...")
            run_camera(cid, meta["factory"](), uplink, cfg,
                       mode="DEMO", snapshot_every=0.5)   # wall-clock seconds
        return

    if args.camera is None:
        ap.error("MODEL mode needs --camera (or CAMERA_SOURCE env); "
                 "or use --sim for DEMO mode")

    from detector import YoloByteTrackDetector
    name = args.camera_name or args.camera_id
    _register(args.backend, key, args.camera_id, name, "live camera", "model")
    # MODEL mode: lost objects confirm faster than the 30 s demo default? No —
    # keep the documented semantics; override via env if a demo needs it.
    cfg["lost_timeout"] = float(os.getenv("LOST_TIMEOUT", cfg["lost_timeout"]))
    cfg["min_hits"] = int(os.getenv("MIN_HITS", cfg["min_hits"]))
    det = YoloByteTrackDetector(source=args.camera, loop_file=args.loop,
                                process_fps=args.process_fps)
    print(f"[{args.camera_id}] MODEL mode: source={args.camera!r} "
          f"model={det.model_path} device={det.device} "
          f"conf={det.conf} process_fps={det.process_fps}")
    uplink = Uplink(args.backend, api_key=key,
                    outbox_path=f"outbox_{args.camera_id}.db")
    run_camera(args.camera_id, det, uplink, cfg, mode="MODEL", live_fps=4.0,
               record=args.record)


if __name__ == "__main__":
    main()
