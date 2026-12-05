"""API routes for Physical World Memory, Reality Replay, Intelligent Object
Protection, Memory Graph, and What-If Physical Intelligence."""
from __future__ import annotations

import base64
import json
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..db import get_db
from ..services import (
    graph_service,
    memory_service,
    protection_service,
    replay_service,
    whatif_service,
)

memory_router = APIRouter()


def _decode_b64_image(b64_str: str | None) -> bytes | None:
    if not b64_str:
        return None
    try:
        if "," in b64_str and b64_str.startswith("data:"):
            b64_str = b64_str.split(",", 1)[1]
        return base64.b64decode(b64_str)
    except Exception:
        raise HTTPException(422, "snapshot_b64 must be valid base64 image data")


# ------------------------------------------------ Observations & Baselines ---
class DetectionIn(BaseModel):
    object_id: str | None = None
    object_class: str | None = None
    class_name: str | None = Field(default=None, alias="class")
    color: str | None = None
    label: str | None = None
    bbox: list[float] | None = None
    centroid: list[float] | None = None
    zone: str | None = None
    confidence: float = 0.85
    track_uid: str | None = None
    attributes: dict = Field(default_factory=dict)

    model_config = {"populate_by_name": True}

    def to_service_dict(self) -> dict:
        d = self.model_dump()
        if not d.get("object_class") and d.get("class_name"):
            d["object_class"] = d["class_name"]
        return d


class ObservationIngestIn(BaseModel):
    camera_id: str
    ts: float | None = None
    objects: list[DetectionIn] | None = None
    source: str = "camera_snapshot"
    zone_id: str | None = None
    zone_name: str | None = None
    frame_w: int = 640
    frame_h: int = 360
    notes: str | None = None
    evaluate_protection: bool = True
    snapshot_b64: str | None = None


@memory_router.post("/memory/observations/ingest", status_code=201)
def ingest_observation(req: ObservationIngestIn, db: Session = Depends(get_db)):
    img = _decode_b64_image(req.snapshot_b64)
    objs = [o.to_service_dict() for o in req.objects] if req.objects is not None else None
    return memory_service.ingest_observation(
        db,
        camera_id=req.camera_id,
        ts=req.ts,
        objects=objs,
        jpeg_bytes=img,
        source=req.source,
        zone_id=req.zone_id,
        zone_name=req.zone_name,
        frame_w=req.frame_w,
        frame_h=req.frame_h,
        notes=req.notes,
        evaluate_protection=req.evaluate_protection,
    )


@memory_router.post("/memory/observations/upload", status_code=201)
async def upload_observation(
    camera_id: str = Form(...),
    ts: float | None = Form(None),
    objects: str = Form(default="[]"),
    zone_name: str | None = Form(None),
    source: str = Form(default="camera_snapshot"),
    evaluate_protection: bool = Form(default=True),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    try:
        parsed_objs = json.loads(objects)
        if not isinstance(parsed_objs, list):
            raise ValueError("objects must be a JSON array")
    except Exception as exc:
        raise HTTPException(422, f"invalid objects JSON: {exc}")
    data = await file.read()
    return memory_service.ingest_observation(
        db,
        camera_id=camera_id,
        ts=ts,
        objects=parsed_objs,
        jpeg_bytes=data,
        source=source,
        zone_name=zone_name,
        evaluate_protection=evaluate_protection,
    )


@memory_router.get("/memory/observations")
def list_observations(
    camera_id: str | None = None,
    from_ts: float | None = Query(None, alias="from"),
    to_ts: float | None = Query(None, alias="to"),
    limit: int = 100,
    db: Session = Depends(get_db),
):
    items = memory_service.list_observations(db, camera_id=camera_id,
                                             from_ts=from_ts, to_ts=to_ts, limit=limit)
    return {"total": len(items), "observations": items}


class LearnBaselineIn(BaseModel):
    camera_id: str
    name: str
    zone_id: str | None = None
    zone_name: str | None = None
    observation_id: str | None = None
    objects: list[DetectionIn] | None = None
    notes: str | None = None
    ts: float | None = None
    activate: bool = True
    snapshot_b64: str | None = None


@memory_router.post("/memory/baselines/learn", status_code=201)
def learn_baseline(req: LearnBaselineIn, db: Session = Depends(get_db)):
    img = _decode_b64_image(req.snapshot_b64)
    objs = [o.to_service_dict() for o in req.objects] if req.objects is not None else None
    try:
        return memory_service.learn_baseline(
            db,
            camera_id=req.camera_id,
            name=req.name,
            zone_id=req.zone_id,
            zone_name=req.zone_name,
            observation_id=req.observation_id,
            objects=objs,
            jpeg_bytes=img,
            notes=req.notes,
            ts=req.ts,
            activate=req.activate,
        )
    except ValueError as exc:
        raise HTTPException(404, str(exc))


@memory_router.get("/memory/baselines")
def list_baselines(camera_id: str | None = None, active_only: bool = False,
                   db: Session = Depends(get_db)):
    items = memory_service.list_baselines(db, camera_id=camera_id, active_only=active_only)
    return {"total": len(items), "baselines": items}


@memory_router.get("/memory/baselines/{baseline_id}")
def get_baseline(baseline_id: str, db: Session = Depends(get_db)):
    bl = memory_service.get_baseline(db, baseline_id)
    if bl is None:
        raise HTTPException(404, "baseline not found")
    return bl


class UpdateBaselineIn(BaseModel):
    name: str | None = None
    zone_name: str | None = None
    notes: str | None = None
    is_active: bool | None = None


@memory_router.patch("/memory/baselines/{baseline_id}")
def update_baseline(baseline_id: str, req: UpdateBaselineIn, db: Session = Depends(get_db)):
    bl = memory_service.update_baseline(db, baseline_id, req.model_dump(exclude_unset=True))
    if bl is None:
        raise HTTPException(404, "baseline not found")
    return bl


class BaselineObjectEditIn(BaseModel):
    label: str | None = None
    object_class: str | None = None
    color: str | None = None
    expected_zone: str | None = None
    bbox: list[float] | None = None
    confidence: float | None = None
    object_key: str | None = None


@memory_router.post("/memory/baselines/{baseline_id}/objects", status_code=201)
def add_baseline_object(baseline_id: str, req: BaselineObjectEditIn,
                        db: Session = Depends(get_db)):
    if not req.object_class:
        raise HTTPException(422, "object_class is required")
    bl = memory_service.upsert_baseline_object(db, baseline_id, req.model_dump(exclude_none=True))
    if bl is None:
        raise HTTPException(404, "baseline not found")
    return bl


@memory_router.patch("/memory/baselines/{baseline_id}/objects/{obj_row_id}")
def edit_baseline_object(baseline_id: str, obj_row_id: int, req: BaselineObjectEditIn,
                         db: Session = Depends(get_db)):
    bl = memory_service.upsert_baseline_object(
        db, baseline_id, req.model_dump(exclude_unset=True), obj_row_id=obj_row_id)
    if bl is None:
        raise HTTPException(404, "baseline or object not found")
    return bl


@memory_router.delete("/memory/baselines/{baseline_id}/objects/{obj_row_id}")
def remove_baseline_object(baseline_id: str, obj_row_id: int,
                           db: Session = Depends(get_db)):
    bl = memory_service.delete_baseline_object(db, baseline_id, obj_row_id)
    if bl is None:
        raise HTTPException(404, "baseline or object not found")
    return bl


@memory_router.delete("/memory/baselines/{baseline_id}")
def delete_baseline(baseline_id: str, db: Session = Depends(get_db)):
    if not memory_service.delete_baseline(db, baseline_id):
        raise HTTPException(404, "baseline not found")
    return {"status": "deleted", "baseline_id": baseline_id}


class BaselineCompareIn(BaseModel):
    observation_id: str | None = None
    move_threshold_px: float = 30.0


@memory_router.post("/memory/baselines/{baseline_id}/compare")
def compare_baseline(baseline_id: str, req: BaselineCompareIn,
                     db: Session = Depends(get_db)):
    try:
        return memory_service.compare_with_baseline(
            db, baseline_id, observation_id=req.observation_id,
            move_threshold_px=req.move_threshold_px)
    except ValueError as exc:
        raise HTTPException(404, str(exc))


# --------------------------------------------------------- Reality Replay ----
@memory_router.get("/replay/timeline")
def get_replay_timeline(
    camera_id: str | None = None,
    from_ts: float | None = Query(None, alias="from"),
    to_ts: float | None = Query(None, alias="to"),
    limit: int = 200,
    db: Session = Depends(get_db),
):
    return replay_service.replay_timeline(
        db, camera_id=camera_id, from_ts=from_ts, to_ts=to_ts, limit=limit)


class ReplayDiffIn(BaseModel):
    camera_id: str | None = None
    obs_a_id: str | None = None
    obs_b_id: str | None = None
    period_a: tuple[float, float] | None = None
    period_b: tuple[float, float] | None = None
    from_ts: float | None = None
    to_ts: float | None = None
    move_threshold_px: float = 30.0


@memory_router.post("/replay/diff")
def post_replay_diff(req: ReplayDiffIn, db: Session = Depends(get_db)):
    return replay_service.replay_diff(
        db,
        camera_id=req.camera_id,
        obs_a_id=req.obs_a_id,
        obs_b_id=req.obs_b_id,
        period_a=req.period_a,
        period_b=req.period_b,
        from_ts=req.from_ts,
        to_ts=req.to_ts,
        move_threshold_px=req.move_threshold_px,
    )


# ---------------------------------------------- Intelligent Object Protection ---
class ZoneIn(BaseModel):
    camera_id: str
    name: str
    bbox: list[float] | None = None
    description: str | None = None
    zone_id: str | None = None


@memory_router.get("/protection/zones")
def list_zones(camera_id: str | None = None, db: Session = Depends(get_db)):
    return {"zones": protection_service.list_zones(db, camera_id=camera_id)}


@memory_router.post("/protection/zones", status_code=201)
def create_zone(req: ZoneIn, db: Session = Depends(get_db)):
    return protection_service.upsert_zone(
        db, camera_id=req.camera_id, name=req.name, bbox=req.bbox,
        description=req.description, zone_id=req.zone_id)


class PhysicalObjectIn(BaseModel):
    object_id: str | None = None
    canonical_name: str | None = None
    object_class: str | None = None
    color: str | None = None
    camera_id: str | None = None
    expected_zone: str | None = None
    monitoring_mode: Literal["PROTECTED", "TRACK_ONLY", "IGNORE"] = "TRACK_ONLY"
    missing_confirm_s: float = 15.0
    min_frames_confirm: int = 3
    conf_threshold: float = 0.50
    cooldown_s: float = 60.0


class PhysicalObjectPatch(BaseModel):
    canonical_name: str | None = None
    expected_zone: str | None = None
    camera_id: str | None = None
    monitoring_mode: Literal["PROTECTED", "TRACK_ONLY", "IGNORE"] | None = None
    missing_confirm_s: float | None = None
    min_frames_confirm: int | None = None
    conf_threshold: float | None = None
    cooldown_s: float | None = None


@memory_router.get("/protection/objects")
def list_protected_objects(camera_id: str | None = None, mode: str | None = None,
                           db: Session = Depends(get_db)):
    items = protection_service.list_physical_objects(db, camera_id=camera_id, mode=mode)
    return {"total": len(items), "objects": items}


@memory_router.post("/protection/objects", status_code=201)
def upsert_protected_object(req: PhysicalObjectIn, db: Session = Depends(get_db)):
    try:
        return protection_service.upsert_physical_object(db, req.model_dump())
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@memory_router.patch("/protection/objects/{object_id}")
def patch_protected_object(object_id: str, req: PhysicalObjectPatch,
                           db: Session = Depends(get_db)):
    try:
        obj = protection_service.update_object_protection(
            db, object_id, req.model_dump(exclude_unset=True))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    if obj is None:
        raise HTTPException(404, "object not found")
    return obj


@memory_router.get("/protection/alerts")
def list_protection_alerts(status: str | None = None, camera_id: str | None = None,
                           object_id: str | None = None, limit: int = 50,
                           db: Session = Depends(get_db)):
    items = protection_service.list_alerts(db, status=status, camera_id=camera_id,
                                           object_id=object_id, limit=limit)
    return {"total": len(items), "alerts": items}


class AlertAckIn(BaseModel):
    status: Literal["CONFIRMED", "ACKNOWLEDGED", "RESOLVED"] = "ACKNOWLEDGED"


@memory_router.post("/protection/alerts/{alert_id}/ack")
def ack_protection_alert(alert_id: str, req: AlertAckIn, db: Session = Depends(get_db)):
    res = protection_service.acknowledge_alert(db, alert_id, req.status)
    if res is None:
        raise HTTPException(404, "alert not found")
    return res


# ---------------------------------------------- Physical World Memory Graph ---
@memory_router.get("/graph")
def get_memory_graph(camera_id: str | None = None, object_id: str | None = None,
                     relation: str | None = None, limit: int = 200,
                     db: Session = Depends(get_db)):
    return graph_service.query_graph(db, camera_id=camera_id, object_id=object_id,
                                     relation=relation, limit=limit)


@memory_router.get("/graph/object/{object_id}")
def get_object_graph(object_id: str, db: Session = Depends(get_db)):
    return graph_service.object_graph(db, object_id)


@memory_router.post("/graph/rebuild")
def rebuild_memory_graph(db: Session = Depends(get_db)):
    return {"status": "rebuilt", "stats": graph_service.rebuild_graph(db)}


# ---------------------------------------------- What-If Physical Intelligence --
class WhatIfSimulateIn(BaseModel):
    action: Literal["remove", "move", "zone_exit"]
    object_id: str | None = None
    object_query: str = ""
    camera_id: str | None = None
    target_zone: str | None = None
    duration_absent_s: float | None = None
    frames_absent: int | None = None


@memory_router.post("/whatif/simulate")
def simulate_physical_whatif(req: WhatIfSimulateIn, db: Session = Depends(get_db)):
    return whatif_service.simulate_physical_scenario(
        db,
        action=req.action,
        object_id=req.object_id,
        object_query=req.object_query,
        camera_id=req.camera_id,
        target_zone=req.target_zone,
        duration_absent_s=req.duration_absent_s,
        frames_absent=req.frames_absent,
    )
