"""
Satellite Image Question Answering Endpoint
"""
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from backend.schemas.analyze import AnalyzeResponse
from backend.schemas.common import ErrorResponse
from backend.services.model_manager import model_manager
from backend.utils.image_utils import validate_and_read_image_bytes, load_image_to_pil

router = APIRouter(tags=["Satellite Image Analysis"])


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid image or missing question"},
        413: {"model": ErrorResponse, "description": "Uploaded image file exceeds size limit"},
        503: {"model": ErrorResponse, "description": "Model unavailable or memory exhausted"}
    },
    summary="Natural-Language Question Answering on Satellite Imagery",
    description="Upload a satellite image (optical RGB, Sentinel-2 GeoTIFF, or SAR) and a natural-language question. Evaluated via Qwen3-VL with LoRA fine-tuning."
)
async def analyze_satellite_image(
    image: UploadFile = File(..., description="Uploaded satellite image file (PNG, JPG, WEBP, or GeoTIFF)"),
    question: str = Form(..., description="Natural-language question about the terrain, land cover, or visual features")
) -> AnalyzeResponse:
    # 1. Validate question
    cleaned_question = question.strip() if question else ""
    if not cleaned_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The 'question' field must not be empty."
        )

    # 2. Validate and decode image
    contents, ext = await validate_and_read_image_bytes(image)
    pil_image = load_image_to_pil(contents, ext)

    # 3. Execute inference through model manager
    response = await model_manager.analyze_image(pil_image, cleaned_question)
    return response
