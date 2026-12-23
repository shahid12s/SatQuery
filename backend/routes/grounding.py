"""Grounding DINO routes used by the frontend object-detection workflows."""
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from backend.image_utils import load_image_to_pil, validate_and_read_image_bytes
from backend.models import model_manager
from backend.schemas import (
    AnalyzeAndDetectResponse,
    DetectResponse,
    ErrorResponse,
)
router = APIRouter()

async def detect_uploaded_image(
    image: UploadFile,
    text_prompt: str,
    confidence_threshold: Optional[float],
) -> DetectResponse:
    cleaned_prompt = text_prompt.strip() if text_prompt else ""
    if not cleaned_prompt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The 'text_prompt' field must not be empty.",
        )

    if confidence_threshold is not None and not (0.0 <= confidence_threshold <= 1.0):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Confidence threshold must be between 0.0 and 1.0. "
                f"Received: {confidence_threshold}."
            ),
        )

    contents, ext = await validate_and_read_image_bytes(image)
    pil_image = load_image_to_pil(contents, ext)
    return await model_manager.detect_objects(pil_image, cleaned_prompt, confidence_threshold)


@router.post(
    "/detect",
    response_model=DetectResponse,
    tags=["Object Detection & Grounding"],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid image, empty prompt, or invalid threshold"},
        413: {"model": ErrorResponse, "description": "Uploaded image file exceeds size limit"},
        503: {"model": ErrorResponse, "description": "Model unavailable or memory exhausted"},
    },
    summary="Text-Conditioned Object Grounding with Grounding DINO",
)
async def detect_satellite_objects(
    image: UploadFile = File(..., description="Uploaded satellite image (PNG, JPG, WEBP, or GeoTIFF)"),
    text_prompt: str = Form(..., description="Target objects to locate, separated by commas if multiple"),
    confidence_threshold: Optional[float] = Form(None, description="Optional confidence threshold between 0.0 and 1.0"),
) -> DetectResponse:
    return await detect_uploaded_image(image, text_prompt, confidence_threshold)


@router.post(
    "/analyze-and-detect",
    response_model=AnalyzeAndDetectResponse,
    tags=["Combined Multimodal Operations"],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input, empty question or prompt"},
        413: {"model": ErrorResponse, "description": "Uploaded image file exceeds size limit"},
        503: {"model": ErrorResponse, "description": "Models unavailable or memory exhausted"},
    },
    summary="Combined VQA and Object Grounding",
)
async def analyze_and_detect(
    image: UploadFile = File(..., description="Uploaded satellite image (PNG, JPG, WEBP, or GeoTIFF)"),
    question: str = Form(..., description="Natural-language question for Qwen3-VL"),
    text_prompt: str = Form(..., description="Grounding text prompt for Grounding DINO"),
    confidence_threshold: Optional[float] = Form(None, description="Optional detection confidence threshold (0.0 to 1.0)"),
) -> AnalyzeAndDetectResponse:
    cleaned_question = question.strip() if question else ""
    cleaned_prompt = text_prompt.strip() if text_prompt else ""

    if not cleaned_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The 'question' field must not be empty.",
        )
    if not cleaned_prompt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The 'text_prompt' field must not be empty.",
        )
    if confidence_threshold is not None and not (0.0 <= confidence_threshold <= 1.0):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Confidence threshold must be between 0.0 and 1.0. "
                f"Received: {confidence_threshold}."
            ),
        )

    contents, ext = await validate_and_read_image_bytes(image)
    pil_image = load_image_to_pil(contents, ext)
    return await model_manager.analyze_and_detect(
        pil_image,
        cleaned_question,
        cleaned_prompt,
        confidence_threshold,
    )
