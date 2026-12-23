"""SatQuery FastAPI application entry point."""
import logging
from contextlib import asynccontextmanager
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.config import settings
from backend.image_utils import load_image_to_pil, validate_and_read_image_bytes
from backend.models import SatQueryException, model_manager
from backend.routes.agentic import router as agentic_router
from backend.routes.change_detection import router as change_detection_router
from backend.routes.grounding import router as grounding_router
from backend.routes.sar_optical import router as sar_optical_router
from backend.schemas import (
    AnalyzeResponse,
    CapabilitiesResponse,
    ErrorResponse,
    HealthResponse,
    LandCoverResponse,
    ModelsStatusResponse,
    RootResponse,
)

logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("satquery.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting {settings.PROJECT_NAME} v{settings.VERSION}...")
    logger.info(f"Configured Inference Device: {model_manager.device}")
    model_manager.initialize()
    yield
    logger.info(f"Shutting down {settings.PROJECT_NAME}...")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=(
        "SatQuery API: Multimodal satellite Earth observation and natural-language QA. "
        "Integrates Qwen3-VL-4B-Instruct and Grounding DINO Tiny."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Global Exception Handlers
# --------------------------------------------------------------------------
@app.exception_handler(SatQueryException)
async def satquery_exception_handler(request: Request, exc: SatQueryException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": exc.message, "detail": exc.detail},
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    detail_str = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": detail_str, "detail": exc.detail},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"success": False, "error": "Request validation failed", "detail": exc.errors()},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled server error: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "error": "Internal server error occurred",
            "detail": "An unexpected server error occurred during processing.",
        },
    )


# --------------------------------------------------------------------------
# Top-Level Root & Health Routes
# --------------------------------------------------------------------------
@app.get("/", response_model=RootResponse, tags=["Root"], summary="Root Service Check")
async def root() -> RootResponse:
    return RootResponse(status="ok", service=settings.PROJECT_NAME, version=settings.VERSION)


@app.get("/health", response_model=HealthResponse, tags=["Root"], summary="System & Model Health Check")
async def health() -> HealthResponse:
    return model_manager.get_health()


# --------------------------------------------------------------------------
# API V1 Routes
# --------------------------------------------------------------------------
v1_router = APIRouter()


@v1_router.get("/", response_model=RootResponse, tags=["System & Status"], summary="Root service check")
async def get_root() -> RootResponse:
    return RootResponse(status="ok", service=settings.PROJECT_NAME, version=settings.VERSION)


@v1_router.get("/health", response_model=HealthResponse, tags=["System & Status"], summary="Detailed system health check")
async def get_health() -> HealthResponse:
    return model_manager.get_health()


@v1_router.get("/models/status", response_model=ModelsStatusResponse, tags=["System & Status"], summary="Get active model statuses")
async def get_models_status() -> ModelsStatusResponse:
    return model_manager.get_models_status()


@v1_router.get("/capabilities", response_model=CapabilitiesResponse, tags=["System & Status"], summary="Get supported modalities and capabilities")
async def get_capabilities() -> CapabilitiesResponse:
    return model_manager.get_capabilities()


@v1_router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    tags=["Satellite Image Analysis"],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid image or missing question"},
        413: {"model": ErrorResponse, "description": "Uploaded image file exceeds size limit"},
        503: {"model": ErrorResponse, "description": "Model unavailable or memory exhausted"},
    },
    summary="Natural-Language Question Answering on Satellite Imagery",
)
async def analyze_satellite_image(
    image: UploadFile = File(..., description="Uploaded satellite image file (PNG, JPG, WEBP, or GeoTIFF)"),
    question: str = Form(..., description="Natural-language question about the terrain, land cover, or visual features"),
) -> AnalyzeResponse:
    cleaned_question = question.strip() if question else ""
    if not cleaned_question:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="The 'question' field must not be empty.")

    contents, ext = await validate_and_read_image_bytes(image)
    pil_image = load_image_to_pil(contents, ext)
    return await model_manager.analyze_image(pil_image, cleaned_question)


@v1_router.post(
    "/land-cover",
    response_model=LandCoverResponse,
    tags=["Land-Cover Raster Analysis"],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid file format or non-GeoTIFF raster"},
        413: {"model": ErrorResponse, "description": "File exceeds permitted upload size limit"},
    },
    summary="Compute Verified Land-Cover Class Distribution",
)
async def analyze_land_cover(
    image: UploadFile = File(..., description="DFC/SEN12MS GeoTIFF classification raster (.tif or .tiff)"),
) -> LandCoverResponse:
    contents, ext = await validate_and_read_image_bytes(image)
    return model_manager.analyze_land_cover(contents, ext)


app.include_router(v1_router, prefix=settings.API_V1_PREFIX)
app.include_router(agentic_router, prefix=settings.API_V1_PREFIX)
app.include_router(grounding_router, prefix=settings.API_V1_PREFIX)
app.include_router(sar_optical_router, prefix=settings.API_V1_PREFIX)
app.include_router(change_detection_router, prefix=settings.API_V1_PREFIX)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )
