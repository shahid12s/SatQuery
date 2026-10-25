"""
Object Grounding and Localization Endpoint
"""
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from backend.schemas.detect import DetectResponse
from backend.schemas.common import ErrorResponse
from backend.services.model_manager import model_manager
from backend.utils.image_utils import validate_and_read_image_bytes, load_image_to_pil

router = APIRouter(tags=["Object Detection & Grounding"])


@router.post(
    "/detect",
    response_model=DetectResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid image, empty prompt, or invalid threshold"},
        413: {"model": ErrorResponse, "description": "Uploaded image file exceeds size limit"},
        503: {"model": ErrorResponse, "description": "Model unavailable or memory exhausted"}
    },
    summary="Text-Conditioned Object Grounding with Grounding DINO",
    description="Upload a satellite image and one or more target labels (e.g. 'ships, storage tanks, buildings, roads, water'). Returns detected bounding boxes in original-image pixel coordinates."
)
async def detect_satellite_objects(
    image: UploadFile = File(..., description="Uploaded satellite image (PNG, JPG, WEBP, or GeoTIFF)"),
    text_prompt: str = Form(..., description="Target objects to locate, separated by commas if multiple"),
    confidence_threshold: Optional[float] = Form(
        None,
        description="Optional confidence threshold between 0.0 and 1.0 (default: 0.25)"
    )
) -> DetectResponse:
    # 1. Validate prompt
    cleaned_prompt = text_prompt.strip() if text_prompt else ""
    if not cleaned_prompt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The 'text_prompt' field must not be empty."
        )

    # 2. Validate confidence threshold if supplied
    if confidence_threshold is not None:
        if not (0.0 <= confidence_threshold <= 1.0):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Confidence threshold must be between 0.0 and 1.0. Received: {confidence_threshold}."
            )

    # 3. Validate and decode image
    contents, ext = await validate_and_read_image_bytes(image)
    pil_image = load_image_to_pil(contents, ext)

    # 4. Run Grounding DINO localization
    response = await model_manager.detect_objects(pil_image, cleaned_prompt, confidence_threshold)
    return response
