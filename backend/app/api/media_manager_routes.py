"""Authenticated API routes for the Detection & Media Manager."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..db import get_db
from ..services import media_manager_service
from .deps import require_key

media_manager_router = APIRouter()


@media_manager_router.get("/media/gallery")
def get_media_gallery(
    q: str = "",
    kind: Literal["all", "event", "observation", "image"] = "all",
    origin: Literal["all", "test_or_simulated", "real_camera", "unknown"] = "all",
    camera_id: str | None = None,
    object_class: str | None = None,
    from_ts: float | None = Query(None, alias="from"),
    to_ts: float | None = Query(None, alias="to"),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    return media_manager_service.list_gallery(
        db,
        q=q,
        kind=kind,
        origin=origin,
        camera_id=camera_id,
        object_class=object_class,
        from_ts=from_ts,
        to_ts=to_ts,
        limit=limit,
        offset=offset,
    )


@media_manager_router.delete(
    "/media/detections/{kind}/{detection_id}",
    dependencies=[Depends(require_key)],
)
def delete_single_detection(
    kind: Literal["event", "observation", "observation_item"],
    detection_id: str,
    delete_unshared_media: bool = True,
    db: Session = Depends(get_db),
):
    res = media_manager_service.delete_detection(
        db, kind=kind, detection_id=detection_id,
        delete_unshared_media=delete_unshared_media,
    )
    if res is None:
        raise HTTPException(404, "detection not found")
    return {"status": "deleted", **res}


class BulkDeleteItem(BaseModel):
    kind: Literal["event", "observation", "observation_item"]
    detection_id: str


class BulkDeleteIn(BaseModel):
    items: list[BulkDeleteItem] = Field(min_length=1)
    delete_unshared_media: bool = True


@media_manager_router.post(
    "/media/detections/bulk-delete",
    dependencies=[Depends(require_key)],
)
def bulk_delete_detections(req: BulkDeleteIn, db: Session = Depends(get_db)):
    return media_manager_service.bulk_delete_detections(
        db,
        items=[i.model_dump() for i in req.items],
        delete_unshared_media=req.delete_unshared_media,
    )


class DeleteImagesIn(BaseModel):
    media_ids: list[str] = Field(min_length=1)


@media_manager_router.post(
    "/media/images/delete",
    dependencies=[Depends(require_key)],
)
def delete_selected_images(req: DeleteImagesIn, db: Session = Depends(get_db)):
    return media_manager_service.delete_images(db, req.media_ids)


class ClearTestingIn(BaseModel):
    camera_id: str | None = None
    delete_unshared_media: bool = True


@media_manager_router.post(
    "/media/clear/testing-detections",
    dependencies=[Depends(require_key)],
)
def clear_testing_detections(req: ClearTestingIn, db: Session = Depends(get_db)):
    return media_manager_service.clear_testing_detections(
        db,
        camera_id=req.camera_id,
        delete_unshared_media=req.delete_unshared_media,
    )


class ClearTestMediaIn(BaseModel):
    camera_id: str | None = None


@media_manager_router.post(
    "/media/clear/test-media",
    dependencies=[Depends(require_key)],
)
def clear_test_media(req: ClearTestMediaIn, db: Session = Depends(get_db)):
    return media_manager_service.clear_test_media(db, camera_id=req.camera_id)
