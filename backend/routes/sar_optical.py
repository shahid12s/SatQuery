"""SAR and optical GeoTIFF routes that preprocess imagery for Grounding DINO."""
import os
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from backend.routes.grounding import detect_uploaded_image
from backend.schemas import DetectResponse, ErrorResponse

router = APIRouter()


@router.post(
    "/sar-optical/detect",
    response_model=DetectResponse,
    tags=["SAR & Optical Grounding"],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid prompt or non-GeoTIFF input"},
        413: {"model": ErrorResponse, "description": "Uploaded image file exceeds size limit"},
        503: {"model": ErrorResponse, "description": "Grounding DINO unavailable or memory exhausted"},
    },
    summary="Preprocess SAR or multispectral GeoTIFF and ground objects",
)
async def detect_sar_or_optical_objects(
    image: UploadFile = File(..., description="Sentinel-1 SAR or Sentinel-2 optical GeoTIFF"),
    text_prompt: str = Form(..., description="Target objects to locate, separated by commas if multiple"),
    confidence_threshold: Optional[float] = Form(None, description="Optional confidence threshold between 0.0 and 1.0"),
) -> DetectResponse:
    extension = os.path.splitext(image.filename or "")[1].lower()
    if extension not in {".tif", ".tiff"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="SAR and optical processing requires a GeoTIFF image (.tif or .tiff).",
        )

    return await detect_uploaded_image(image, text_prompt, confidence_threshold)
