"""Bi-temporal optical change detection routes mounted under /api/v1."""
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from backend.image_utils import validate_and_read_image_bytes
from backend.models import model_manager
from backend.schemas import ChangeDetectionResponse, ErrorResponse

router = APIRouter()


@router.post(
    "/change-detection",
    response_model=ChangeDetectionResponse,
    tags=["Change Detection"],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid image pair or threshold"},
        413: {"model": ErrorResponse, "description": "Uploaded image file exceeds size limit"},
        503: {"model": ErrorResponse, "description": "Change detection weights not loaded or memory exhausted"},
    },
    summary="Detect changes between aligned Before & After optical satellite images",
)
async def detect_image_changes(
    before: UploadFile = File(..., description="Earlier optical satellite image (PNG, JPG, WEBP, BMP, or GeoTIFF)"),
    after: UploadFile = File(..., description="Later optical satellite image of the same area and dimensions"),
    threshold: Optional[float] = Form(None, description="Optional probability threshold between 0.0 and 1.0"),
    include_mask: bool = Form(False, description="Include raw binary change mask PNG (base64) in response"),
) -> ChangeDetectionResponse:
    if threshold is not None and not (0.0 <= threshold <= 1.0):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Threshold must be between 0.0 and 1.0. Received: {threshold}.",
        )

    before_bytes, before_ext = await validate_and_read_image_bytes(before)
    after_bytes, after_ext = await validate_and_read_image_bytes(after)
    return await model_manager.detect_changes(
        before_bytes,
        before_ext,
        after_bytes,
        after_ext,
        threshold=threshold,
        include_mask=include_mask,
    )
