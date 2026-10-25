"""
SatQuery FastAPI Application Entry Point
"""
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.core.config import settings
from backend.services.model_manager import model_manager
from backend.api.v1.router import v1_router
from backend.schemas.health import RootResponse, HealthResponse
from backend.utils.exceptions import SatQueryException

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("satquery.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Handles startup model initialization and resource teardown.
    """
    logger.info(f"Starting {settings.PROJECT_NAME} v{settings.VERSION}...")
    logger.info(f"Configured Inference Device: {model_manager.device}")
    model_manager.initialize()
    yield
    logger.info(f"Shutting down {settings.PROJECT_NAME}...")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=(
        "SatQuery API: High-performance backend for multimodal satellite Earth observation "
        "and natural-language question answering. Integrates Qwen3-VL-4B-Instruct (LoRA fine-tuned) "
        "and Grounding DINO Tiny (Pretrained Zero-Shot Object Grounding)."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan
)

# --------------------------------------------------------------------------
# CORS Configuration
# --------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------------------------------
# Global Exception Handlers (Clean, Consistent JSON Responses)
# --------------------------------------------------------------------------
@app.exception_handler(SatQueryException)
async def satquery_exception_handler(request: Request, exc: SatQueryException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.message,
            "detail": exc.detail
        }
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    detail_str = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": detail_str,
            "detail": exc.detail
        }
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "success": False,
            "error": "Request validation failed",
            "detail": exc.errors()
        }
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled server error: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "error": "Internal server error occurred",
            "detail": "An unexpected server error occurred during processing."
        }
    )


# --------------------------------------------------------------------------
# Top-Level Root & Health Routes
# --------------------------------------------------------------------------
@app.get(
    "/",
    response_model=RootResponse,
    tags=["Root"],
    summary="Root Service Check"
)
async def root() -> RootResponse:
    """Confirm server is running and return basic service identifier."""
    return RootResponse(
        status="ok",
        service=settings.PROJECT_NAME,
        version=settings.VERSION
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Root"],
    summary="System & Model Health Check"
)
async def health() -> HealthResponse:
    """Check backend operational health and model readiness status."""
    return model_manager.get_health()


# --------------------------------------------------------------------------
# API V1 Router Registration
# --------------------------------------------------------------------------
app.include_router(v1_router, prefix=settings.API_V1_PREFIX)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
