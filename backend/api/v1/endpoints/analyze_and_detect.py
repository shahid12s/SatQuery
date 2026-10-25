"""
Combined Question Answering and Object Detection Endpoint
"""
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from backend.schemas.analyze_and_detect import AnalyzeAndDetectResponse
from backend.schemas.common import ErrorResponse
from backend.services.model_manager import model_manager
from backend.utils.image_utils import validate_and_read_image_bytes, load_image_to_pil

router = APIRouter(tags=["Combined Multimodal Operations"])


@router.post(
    "/analyze-and-detect",
    response_model=AnalyzeAndDetectResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input, empty question or prompt"},
        413: {"model": ErrorResponse, "description": "Uploaded image file exceeds size limit"},
        503: {"model": ErrorResponse, "description": "Models unavailable or memory exhausted"}
    },
    summary="Combined VQA and Object Grounding",
    description="Executes both Qwen3-VL question answering and Grounding DINO object detection against the same uploaded satellite image. Supports graceful partial reporting."
)
async def analyze_and_detect(
    image: UploadFile = File(..., description="Uploaded satellite image (PNG, JPG, WEBP, or GeoTIFF)"),
    question: str = Form(..., description="Natural-language question for Qwen3-VL"),
    text_prompt: str = Form(..., description="Grounding text prompt for Grounding DINO"),
    confidence_threshold: Optional[float] = Form(
        None,
        description="Optional detection confidence threshold (0.0 to 1.0)"
    )
) -> AnalyzeAndDetectResponse:
    # 1. Validate inputs
    cleaned_question = question.strip() if question else ""
    cleaned_prompt = text_prompt.strip() if text_prompt else ""

    if not cleaned_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The 'question' field must not be empty."
        )

    if not cleaned_prompt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The 'text_prompt' field must not be empty."
        )

    if confidence_threshold is not None:
        if not (0.0 <= confidence_threshold <= 1.0):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Confidence threshold must be between 0.0 and 1.0. Received: {confidence_threshold}."
            )

    # 2. Validate and decode image
    contents, ext = await validate_and_read_image_bytes(image)
    pil_image = load_image_to_pil(contents, ext)

    # 3. Execute combined pipeline
    response = await model_manager.analyze_and_detect(
        pil_image, cleaned_question, cleaned_prompt, confidence_threshold
    )
    return response
