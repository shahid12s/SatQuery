"""
System health, model status, and capabilities endpoints
"""
from fastapi import APIRouter
from backend.core.config import settings
from backend.schemas.health import (
    RootResponse,
    HealthResponse,
    ModelsStatusResponse,
    CapabilitiesResponse,
)
from backend.services.model_manager import model_manager

router = APIRouter(tags=["System & Status"])


@router.get(
    "/",
    response_model=RootResponse,
    summary="Root service check",
    description="Confirms that the SatQuery API server is online and operational."
)
async def get_root() -> RootResponse:
    return RootResponse(
        status="ok",
        service=settings.PROJECT_NAME,
        version=settings.VERSION
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Detailed system health check",
    description="Returns backend health along with readiness statuses for Qwen and Grounding DINO."
)
async def get_health() -> HealthResponse:
    return model_manager.get_health()


@router.get(
    "/models/status",
    response_model=ModelsStatusResponse,
    summary="Get active model statuses",
    description="Reports the loaded status, training type (Fine-Tuned vs Pretrained Zero-Shot), and supported operations for each model."
)
async def get_models_status() -> ModelsStatusResponse:
    return model_manager.get_models_status()


@router.get(
    "/capabilities",
    response_model=CapabilitiesResponse,
    summary="Get supported modalities and capabilities",
    description="Enumerates genuine sensor modalities (Optical RGB, Multi-spectral S2, SAR S1, DFC rasters) and supported operations."
)
async def get_capabilities() -> CapabilitiesResponse:
    return model_manager.get_capabilities()
