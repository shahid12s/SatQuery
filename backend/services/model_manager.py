"""
Unified Model Manager & Orchestration Service
"""
import time
import asyncio
import logging
from typing import Optional, Dict
from PIL import Image
import torch

from backend.core.config import settings
from backend.services.qwen_service import QwenService
from backend.services.dino_service import GroundingDinoService
from backend.services.landcover_service import LandCoverService
from backend.schemas.health import (
    HealthResponse,
    ComponentHealth,
    ModelInfo,
    ModelsStatusResponse,
    CapabilitiesResponse,
)
from backend.schemas.analyze import AnalyzeResponse
from backend.schemas.detect import DetectResponse
from backend.schemas.analyze_and_detect import AnalyzeAndDetectResponse
from backend.schemas.land_cover import LandCoverResponse

logger = logging.getLogger(__name__)


class ModelManager:
    """
    Singleton orchestrator for model loading, lifecycle management,
    thread-safe inference, and health/status reporting.
    """
    _instance: Optional["ModelManager"] = None

    def __init__(self):
        # Determine device
        if settings.DEVICE == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(settings.DEVICE)

        logger.info(f"Initializing SatQuery ModelManager on device: {self.device}")

        self.qwen_service = QwenService(self.device)
        self.dino_service = GroundingDinoService(self.device)
        self.landcover_service = LandCoverService()

        # Concurrency lock to prevent simultaneous GPU execution race conditions
        self.inference_lock = asyncio.Lock()

    @classmethod
    def get_instance(cls) -> "ModelManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def initialize(self):
        """
        Called during app startup.
        If LOAD_MODELS_ON_STARTUP is enabled, pre-loads models.
        """
        if settings.LOAD_MODELS_ON_STARTUP:
            logger.info("LOAD_MODELS_ON_STARTUP=True: Loading models now...")
            self.qwen_service.load_model()
            self.dino_service.load_model()
        else:
            logger.info("LOAD_MODELS_ON_STARTUP=False: Models will load on-demand.")

    def get_health(self) -> HealthResponse:
        """
        Returns structured health info for API, Qwen, and Grounding DINO.
        """
        q_status = "ready" if self.qwen_service.is_loaded else (
            "error" if self.qwen_service.initialization_error else "available_on_demand"
        )
        d_status = "ready" if self.dino_service.is_loaded else (
            "error" if self.dino_service.initialization_error else "available_on_demand"
        )

        overall = "healthy"
        if q_status == "error" or d_status == "error":
            overall = "degraded"

        return HealthResponse(
            status=overall,
            api="healthy",
            device=str(self.device),
            qwen=ComponentHealth(
                status=q_status,
                details=self.qwen_service.initialization_error or (
                    "LoRA fine-tuned adapter active" if self.qwen_service.is_finetuned else "Pretrained base model"
                )
            ),
            grounding_dino=ComponentHealth(
                status=d_status,
                details=self.dino_service.initialization_error or "Certified zero-shot detector active"
            )
        )

    def get_models_status(self) -> ModelsStatusResponse:
        """
        Returns status information about model weights, adapters, and capabilities.
        Does not expose private file paths or sensitive credentials.
        """
        models: Dict[str, ModelInfo] = {
            "qwen_vl": ModelInfo(
                model_identifier=self.qwen_service.model_identifier,
                loaded=self.qwen_service.is_loaded,
                training_status="FINE_TUNED_LORA" if self.qwen_service.is_finetuned else "PRETRAINED_ZERO_SHOT",
                is_finetuned=self.qwen_service.is_finetuned,
                device=str(self.device),
                supported_operations=[
                    "satellite_vqa",
                    "terrain_reasoning",
                    "land_cover_description"
                ],
                notes="LoRA fine-tuned on verified DFC Sentinel-2 optical imagery with strict token loss masking.",
                initialization_error=self.qwen_service.initialization_error
            ),
            "grounding_dino": ModelInfo(
                model_identifier=self.dino_service.model_identifier,
                loaded=self.dino_service.is_loaded,
                training_status="PRETRAINED_ZERO_SHOT",
                is_finetuned=False,
                device=str(self.device),
                supported_operations=[
                    "text_conditioned_object_detection",
                    "bounding_box_localization"
                ],
                notes="Certified zero-shot model. DFC 2020 provides land-cover rasters, not object boxes. Synthetic boxes rejected per safety policy.",
                initialization_error=self.dino_service.initialization_error
            )
        }
        return ModelsStatusResponse(success=True, models=models)

    def get_capabilities(self) -> CapabilitiesResponse:
        """
        Returns verified modalities and supported operations without exaggeration.
        """
        return CapabilitiesResponse(
            success=True,
            supported_modalities=[
                "Optical Satellite Imagery (RGB PNG, JPEG, WEBP)",
                "Multi-Spectral Sentinel-2 GeoTIFF (Bands 4, 3, 2 with 2%-98% contrast stretching)",
                "Sentinel-1 SAR GeoTIFF (Dual-polarization VV/VH normalized composite)",
                "DFC/SEN12MS Land-Cover Classification Masks (GeoTIFF integer rasters)"
            ],
            supported_operations=[
                "natural_language_question_answering",
                "text_conditioned_object_localization",
                "combined_analysis_and_detection",
                "raster_ground_truth_land_cover_statistics"
            ],
            model_architectures={
                "vqa": "Qwen3-VL-4B-Instruct with PEFT-LoRA adapter (Rank 16, Alpha 32)",
                "detection": "IDEA-Research/grounding-dino-tiny (Pretrained Zero-Shot)",
                "preprocessing": "Cumulative 2%-98% Contrast Stretching & Band Selection"
            },
            coordinate_convention="pixel coordinates [x_min, y_min, x_max, y_max], origin at top-left corner",
            limitations=[
                "Object bounding boxes are text-prompted via Grounding DINO, not generated directly by Qwen.",
                "Pixel-level land-cover percentage calculation is strictly supported for verified GeoTIFF classification rasters; arbitrary RGB pixel classification is not simulated.",
                "Concurrent requests are queued through an inference lock to protect GPU memory."
            ]
        )

    async def analyze_image(self, image: Image.Image, question: str) -> AnalyzeResponse:
        """
        Thread-safe visual question answering.
        """
        async with self.inference_lock:
            # Lazy load if needed
            if not self.qwen_service.is_loaded:
                self.qwen_service.load_model()

            start_t = time.perf_counter()
            # Run in worker thread to prevent blocking the async event loop during CPU/GPU compute
            answer = await asyncio.to_thread(self.qwen_service.generate_answer, image, question)
            elapsed = time.perf_counter() - start_t

            return AnalyzeResponse(
                success=True,
                question=question.strip(),
                answer=answer,
                model="Qwen3-VL-4B-Instruct" + (" (LoRA Fine-Tuned)" if self.qwen_service.is_finetuned else " (Pretrained)"),
                processing_time_seconds=round(max(0.0001, elapsed), 4)
            )

    async def detect_objects(
        self,
        image: Image.Image,
        text_prompt: str,
        confidence_threshold: Optional[float] = None
    ) -> DetectResponse:
        """
        Thread-safe text-prompted object localization.
        """
        async with self.inference_lock:
            # Lazy load if needed
            if not self.dino_service.is_loaded:
                self.dino_service.load_model()

            start_t = time.perf_counter()
            detections, w, h = await asyncio.to_thread(
                self.dino_service.detect_objects,
                image,
                text_prompt,
                box_threshold=confidence_threshold
            )
            elapsed = time.perf_counter() - start_t

            return DetectResponse(
                success=True,
                detections=detections,
                image_width=w,
                image_height=h,
                detection_count=len(detections),
                processing_time_seconds=round(max(0.0001, elapsed), 4),
                coordinate_convention="pixel coordinates [x_min, y_min, x_max, y_max], origin at top-left"
            )

    async def analyze_and_detect(
        self,
        image: Image.Image,
        question: str,
        text_prompt: str,
        confidence_threshold: Optional[float] = None
    ) -> AnalyzeAndDetectResponse:
        """
        Runs both Qwen VQA and Grounding DINO detection on the same image.
        Supports partial failure reporting without fabricating outputs.
        """
        start_t = time.perf_counter()
        analysis_res: Optional[AnalyzeResponse] = None
        detect_res: Optional[DetectResponse] = None
        errors = []

        try:
            analysis_res = await self.analyze_image(image, question)
        except Exception as e:
            logger.error(f"Analysis branch failed in analyze-and-detect: {str(e)}")
            errors.append(f"Analysis failed: {str(e)}")

        try:
            detect_res = await self.detect_objects(image, text_prompt, confidence_threshold)
        except Exception as e:
            logger.error(f"Detection branch failed in analyze-and-detect: {str(e)}")
            errors.append(f"Detection failed: {str(e)}")

        elapsed = time.perf_counter() - start_t

        if analysis_res is None and detect_res is None:
            # Both failed
            return AnalyzeAndDetectResponse(
                success=False,
                analysis=None,
                detection=None,
                processing_time_seconds=round(max(0.0001, elapsed), 4),
                partial_failure=False,
                errors=errors
            )

        partial = (analysis_res is None or detect_res is None)
        return AnalyzeAndDetectResponse(
            success=True,
            analysis=analysis_res,
            detection=detect_res,
            processing_time_seconds=round(max(0.0001, elapsed), 4),
            partial_failure=partial,
            errors=errors if errors else None
        )

    def analyze_land_cover(self, raster_bytes: bytes, ext: str) -> LandCoverResponse:
        """
        Runs land-cover statistics calculation on a verified GeoTIFF classification raster.
        """
        return self.landcover_service.analyze_raster(raster_bytes, ext)


model_manager = ModelManager.get_instance()
