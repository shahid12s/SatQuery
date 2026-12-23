"""
SatQuery Model Services, Exceptions & Orchestration Manager
"""
import asyncio
import gc
import io
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import httpx
from PIL import Image
import torch

from backend.change_detection_service import (
    MODEL_NAME as CD_MODEL_NAME,
    TILE_SIZE as CD_TILE_SIZE,
    TILE_STRIDE as CD_TILE_STRIDE,
    ChangeDetectionService,
)
from backend.config import settings
from backend.schemas import (
    AnalyzeAndDetectResponse,
    AnalyzeResponse,
    BoundingBox,
    CapabilitiesResponse,
    ChangeDetectionResponse,
    ChangeDetectionTrace,
    ComponentHealth,
    DetectResponse,
    DetectionItem,
    HealthResponse,
    LandCoverResponse,
    ModelInfo,
    ModelsStatusResponse,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Custom Exceptions
# ------------------------------------------------------------------------------
class SatQueryException(Exception):
    """Base exception for all SatQuery backend errors."""
    def __init__(self, message: str, status_code: int = 500, detail: Optional[Any] = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.detail = detail


class InvalidImageException(SatQueryException):
    def __init__(self, message: str = "Invalid or unparseable image file.", detail: Optional[Any] = None):
        super().__init__(message, status_code=400, detail=detail)


class FileTooLargeException(SatQueryException):
    def __init__(self, message: str = "Uploaded file exceeds maximum permitted size.", detail: Optional[Any] = None):
        super().__init__(message, status_code=413, detail=detail)


class ModelNotAvailableException(SatQueryException):
    def __init__(self, message: str = "Requested model is currently unavailable.", detail: Optional[Any] = None):
        super().__init__(message, status_code=503, detail=detail)


class ModelInferenceException(SatQueryException):
    def __init__(self, message: str = "An error occurred during model inference.", detail: Optional[Any] = None):
        super().__init__(message, status_code=500, detail=detail)


class OutOfMemoryException(SatQueryException):
    def __init__(self, message: str = "Inference server out of memory. Please retry later.", detail: Optional[Any] = None):
        super().__init__(message, status_code=503, detail=detail)


def _cleanup_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


# ------------------------------------------------------------------------------
# Qwen3-VL VQA Service (External GPU Service Integration)
# ------------------------------------------------------------------------------
class QwenService:
    """
    Modular client for Qwen3-VL visual reasoning and summarization.
    Reads QWEN_VLM_API_URL from environment configuration and does not load
    the 4B model locally so CPU/free-tier deployments remain lightweight.
    """
    def __init__(self, device: torch.device):
        self.device = device
        self.is_finetuned = False
        self.model_identifier = settings.QWEN_BASE_MODEL_ID
        self.initialization_error: Optional[str] = (
            None
            if self.is_configured
            else "Qwen3-VL service is not configured. Set QWEN_VLM_API_URL to connect a GPU-hosted Qwen3-VL endpoint."
        )

    @property
    def api_url(self) -> str:
        return (settings.QWEN_VLM_API_URL or "").strip()

    @property
    def is_configured(self) -> bool:
        return bool(self.api_url)

    @property
    def is_loaded(self) -> bool:
        return self.is_configured

    def load_model(self) -> bool:
        if not self.is_configured:
            self.initialization_error = (
                "Qwen3-VL service is not configured. Set QWEN_VLM_API_URL to connect a GPU-hosted Qwen3-VL endpoint."
            )
            logger.info("Qwen3-VL skipped local load: QWEN_VLM_API_URL is not configured.")
            return False

        self.initialization_error = None
        return True

    def _resolve_analyze_endpoint(self) -> str:
        base = self.api_url.rstrip("/")
        if base.endswith(("/analyze", "/vqa", "/predict", "/generate")):
            return base
        return f"{base}/api/v1/analyze"

    def generate_answer(self, image: Image.Image, question: str) -> str:
        if not self.is_configured:
            raise ModelNotAvailableException(
                "Qwen3-VL service is not configured or unavailable. Set QWEN_VLM_API_URL to connect your GPU-hosted Qwen3-VL model."
            )

        endpoint = self._resolve_analyze_endpoint()
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)

        try:
            with httpx.Client(timeout=settings.QWEN_VLM_TIMEOUT_SECONDS) as client:
                response = client.post(
                    endpoint,
                    files={"image": ("satellite.png", buf.getvalue(), "image/png")},
                    data={"question": question.strip()},
                )
        except httpx.RequestError as exc:
            err_msg = f"Qwen3-VL service at '{endpoint}' is unreachable: {str(exc)}"
            logger.error(err_msg)
            self.initialization_error = err_msg
            raise ModelNotAvailableException(err_msg)

        if response.status_code == 503:
            detail = response.text
            try:
                payload = response.json()
                detail = payload.get("error") or payload.get("detail") or detail
            except Exception:
                pass
            raise ModelNotAvailableException(f"Qwen3-VL service unavailable: {detail}")

        if response.status_code >= 400:
            raise ModelInferenceException(
                f"Qwen3-VL remote service error (HTTP {response.status_code}): {response.text}"
            )

        try:
            payload = response.json()
        except Exception as exc:
            raise ModelInferenceException(f"Invalid JSON returned by Qwen3-VL service: {str(exc)}")

        answer = (payload.get("answer") or payload.get("response") or payload.get("text") or "").strip()
        if not answer:
            raise ModelInferenceException("Qwen3-VL service returned an empty answer.")

        self.initialization_error = None
        return answer


# ------------------------------------------------------------------------------
# Grounding DINO Zero-Shot Detection Service
# ------------------------------------------------------------------------------
class GroundingDinoService:
    """Manages loading and zero-shot object localization for Grounding DINO Tiny."""
    def __init__(self, device: torch.device):
        self.device = device
        self.model = None
        self.processor = None
        self.is_loaded = False
        self.is_finetuned = False
        self.initialization_error: Optional[str] = None
        self.model_identifier = settings.DINO_MODEL_ID

    def load_model(self) -> bool:
        if self.is_loaded:
            return True

        local_path = settings.DINO_MODEL_PATH
        load_source = local_path if os.path.exists(local_path) and os.listdir(local_path) else self.model_identifier
        logger.info(f"Loading Grounding DINO from '{load_source}' on device: {self.device}")
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            self.processor = AutoProcessor.from_pretrained(load_source)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(load_source).to(self.device)
            self.model.eval()
            self.is_loaded = True
            self.is_finetuned = False
            self.initialization_error = None
            return True
        except Exception as e:
            err_msg = f"Failed to initialize Grounding DINO: {str(e)}"
            logger.error(err_msg, exc_info=True)
            self.initialization_error = err_msg
            self.is_loaded = False
            return False

    def detect_objects(
        self,
        image: Image.Image,
        text_prompt: str,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
    ) -> Tuple[List[DetectionItem], int, int]:
        if not self.is_loaded or self.model is None or self.processor is None:
            raise ModelNotAvailableException(
                "Grounding DINO model is not loaded. Check model status endpoint."
            )

        b_thresh = box_threshold if box_threshold is not None else settings.DINO_DEFAULT_BOX_THRESHOLD
        t_thresh = text_threshold if text_threshold is not None else settings.DINO_DEFAULT_TEXT_THRESHOLD
        w, h = image.size

        prompt_str = text_prompt.strip()
        prompts = [p.strip() for p in prompt_str.split(",") if p.strip()] if "," in prompt_str else [prompt_str]
        if not prompts:
            return [], w, h

        try:
            inputs = self.processor(images=image, text=[prompts], return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)

            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=b_thresh,
                text_threshold=t_thresh,
                target_sizes=[(h, w)],
            )[0]

            detections: List[DetectionItem] = []
            boxes = results.get("boxes", torch.tensor([])).cpu().tolist()
            scores = results.get("scores", torch.tensor([])).cpu().tolist()
            text_labels = results.get("text_labels", [])

            for b, s, l in zip(boxes, scores, text_labels):
                clean_lbl = l.replace("[SEP]", "").replace(".", "").strip()
                detections.append(
                    DetectionItem(
                        label=clean_lbl,
                        confidence=round(float(s), 4),
                        box=BoundingBox(
                            x_min=max(0.0, min(float(w), round(float(b[0]), 1))),
                            y_min=max(0.0, min(float(h), round(float(b[1]), 1))),
                            x_max=max(0.0, min(float(w), round(float(b[2]), 1))),
                            y_max=max(0.0, min(float(h), round(float(b[3]), 1))),
                        ),
                    )
                )

            return detections, w, h
        except torch.cuda.OutOfMemoryError:
            logger.error("CUDA Out of Memory during Grounding DINO inference", exc_info=True)
            _cleanup_cuda()
            raise OutOfMemoryException("GPU ran out of memory during Grounding DINO object detection.")
        except Exception as e:
            logger.error(f"Inference error in GroundingDinoService: {str(e)}", exc_info=True)
            raise ModelInferenceException(f"Grounding DINO detection failure: {str(e)}")


# ------------------------------------------------------------------------------
# Land-Cover Raster Service
# ------------------------------------------------------------------------------
class LandCoverService:
    """Computes verified DFC / SEN12MS land-cover percentages from GeoTIFF masks."""
    def analyze_raster(self, raster_bytes: bytes, ext: str) -> LandCoverResponse:
        from backend.image_utils import extract_dfc_raster_statistics

        if ext not in [".tif", ".tiff"]:
            raise InvalidImageException(
                "Land-cover analysis endpoint requires a single-band GeoTIFF (.tif/.tiff) classification mask "
                "from DFC 2020 or SEN12MS. For RGB optical images, use POST /api/v1/analyze for natural-language "
                "land-cover characterization."
            )

        stats = extract_dfc_raster_statistics(raster_bytes, ext)
        return LandCoverResponse(
            success=True,
            source_type="raster_ground_truth",
            class_percentages=stats["class_percentages"],
            total_pixels=stats["total_pixels"],
            classified_pixels=stats["classified_pixels"],
            scene_description=stats["scene_description"],
            note=(
                "Land-cover statistics are computed directly from certified DFC 2020 / SEN12MS integer class masks. "
                "No synthetic segmentation masks or fabricated RGB pixel ratios were used."
            ),
        )


# ------------------------------------------------------------------------------
# Unified Model Manager
# ------------------------------------------------------------------------------
class ModelManager:
    """Singleton orchestrator for model lifecycle, thread-safe inference, and status reporting."""
    _instance: Optional["ModelManager"] = None

    def __init__(self):
        if settings.DEVICE == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(settings.DEVICE)

        logger.info(f"Initializing SatQuery ModelManager on device: {self.device}")
        self.qwen_service = QwenService(self.device)
        self.dino_service = GroundingDinoService(self.device)
        self.landcover_service = LandCoverService()
        self.change_detection_service = ChangeDetectionService(self.device)
        # Separate locks on CPU so a slow/failing Qwen load never blocks Grounding DINO;
        # on CUDA, share one lock to protect GPU VRAM.
        if self.device.type == "cuda":
            shared_lock = asyncio.Lock()
            self._qwen_lock = shared_lock
            self._dino_lock = shared_lock
            self._cd_lock = shared_lock
        else:
            self._qwen_lock = asyncio.Lock()
            self._dino_lock = asyncio.Lock()
            self._cd_lock = asyncio.Lock()
        self.inference_lock = self._qwen_lock

    @classmethod
    def get_instance(cls) -> "ModelManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def initialize(self) -> None:
        if settings.LOAD_MODELS_ON_STARTUP:
            logger.info("LOAD_MODELS_ON_STARTUP=True: Loading models now...")
            self.qwen_service.load_model()
            self.dino_service.load_model()
            self.change_detection_service.load_model()
        else:
            logger.info("LOAD_MODELS_ON_STARTUP=False: Models will load on-demand.")

    def get_health(self) -> HealthResponse:
        q_status = "ready" if self.qwen_service.is_configured else "unavailable"
        d_status = "ready" if self.dino_service.is_loaded else (
            "error" if self.dino_service.initialization_error else "available_on_demand"
        )
        cd_status = "ready" if self.change_detection_service.is_loaded else "unavailable"
        overall = "degraded" if (q_status in {"error", "unavailable"} or d_status == "error") else "healthy"

        return HealthResponse(
            status=overall,
            api="healthy",
            device=str(self.device),
            qwen=ComponentHealth(
                status=q_status,
                details=(
                    "Remote GPU inference service configured"
                    if self.qwen_service.is_configured
                    else self.qwen_service.initialization_error
                ),
            ),
            grounding_dino=ComponentHealth(
                status=d_status,
                details=self.dino_service.initialization_error or "Certified zero-shot detector active",
            ),
            change_detection=ComponentHealth(
                status=cd_status,
                details=(
                    "Siamese ResNet-18 change detector active"
                    if self.change_detection_service.is_loaded
                    else self.change_detection_service.initialization_error
                ),
            ),
        )

    def get_models_status(self) -> ModelsStatusResponse:
        models: Dict[str, ModelInfo] = {
            "qwen_vl": ModelInfo(
                model_identifier=self.qwen_service.model_identifier,
                loaded=self.qwen_service.is_configured,
                training_status="FINE_TUNED_LORA" if self.qwen_service.is_finetuned else "PRETRAINED_ZERO_SHOT",
                is_finetuned=self.qwen_service.is_finetuned,
                device="remote_gpu" if self.qwen_service.is_configured else "unconfigured",
                supported_operations=["satellite_vqa", "terrain_reasoning", "land_cover_description"],
                notes=(
                    "Connected to external GPU-hosted Qwen3-VL service via QWEN_VLM_API_URL."
                    if self.qwen_service.is_configured
                    else "Not connected locally. Set QWEN_VLM_API_URL to connect a GPU-hosted Qwen3-VL service."
                ),
                initialization_error=None if self.qwen_service.is_configured else self.qwen_service.initialization_error,
            ),
            "grounding_dino": ModelInfo(
                model_identifier=self.dino_service.model_identifier,
                loaded=self.dino_service.is_loaded,
                training_status="PRETRAINED_ZERO_SHOT",
                is_finetuned=False,
                device=str(self.device),
                supported_operations=["text_conditioned_object_detection", "bounding_box_localization"],
                notes="Certified zero-shot model for text-conditioned bounding-box localization.",
                initialization_error=self.dino_service.initialization_error,
            ),
            "change_detection": ModelInfo(
                model_identifier=self.change_detection_service.model_identifier,
                loaded=self.change_detection_service.is_loaded,
                training_status="TRAINED" if self.change_detection_service.is_loaded else "WEIGHTS_MISSING",
                is_finetuned=self.change_detection_service.is_finetuned,
                device=str(self.device),
                supported_operations=["bi_temporal_change_detection"],
                notes="Siamese ResNet-18 with skip-connection decoder (LEVIR-CD+ & SYSU-CD). Optical imagery only.",
                initialization_error=self.change_detection_service.initialization_error,
            ),
        }
        return ModelsStatusResponse(success=True, models=models)

    def get_capabilities(self) -> CapabilitiesResponse:
        return CapabilitiesResponse(
            success=True,
            supported_modalities=[
                "Optical Satellite Imagery (RGB PNG, JPEG, WEBP)",
                "Multi-Spectral Sentinel-2 GeoTIFF (Bands 4, 3, 2 with 2%-98% contrast stretching)",
                "Sentinel-1 SAR GeoTIFF (Dual-polarization VV/VH normalized composite)",
                "DFC/SEN12MS Land-Cover Classification Masks (GeoTIFF integer rasters)",
            ],
            supported_operations=[
                "natural_language_question_answering",
                "text_conditioned_object_localization",
                "combined_analysis_and_detection",
                "raster_ground_truth_land_cover_statistics",
                "bi_temporal_change_detection",
            ],
            model_architectures={
                "vqa": "Qwen/Qwen3-VL-4B-Instruct (Pretrained Zero-Shot / Optional PEFT-LoRA)",
                "detection": "IDEA-Research/grounding-dino-tiny (Pretrained Zero-Shot)",
                "change_detection": CD_MODEL_NAME,
                "preprocessing": "Cumulative 2%-98% Contrast Stretching & Band Selection",
            },
            coordinate_convention="pixel coordinates [x_min, y_min, x_max, y_max], origin at top-left corner",
            limitations=[
                "Object bounding boxes are text-prompted via Grounding DINO, not generated directly by Qwen.",
                "Pixel-level land-cover percentage calculation is strictly supported for verified GeoTIFF classification rasters; arbitrary RGB pixel classification is not simulated.",
                "Concurrent requests are queued through an inference lock to protect GPU memory.",
            ],
        )

    async def analyze_image(self, image: Image.Image, question: str) -> AnalyzeResponse:
        async with self._qwen_lock:
            if not self.qwen_service.is_loaded:
                await asyncio.to_thread(self.qwen_service.load_model)

            start_t = time.perf_counter()
            answer = await asyncio.to_thread(self.qwen_service.generate_answer, image, question)
            elapsed = time.perf_counter() - start_t

            return AnalyzeResponse(
                success=True,
                question=question.strip(),
                answer=answer,
                model="Qwen3-VL-4B-Instruct" + (" (LoRA Fine-Tuned)" if self.qwen_service.is_finetuned else " (Pretrained)"),
                processing_time_seconds=round(max(0.0001, elapsed), 4),
            )

    async def detect_objects(
        self,
        image: Image.Image,
        text_prompt: str,
        confidence_threshold: Optional[float] = None,
    ) -> DetectResponse:
        async with self._dino_lock:
            if not self.dino_service.is_loaded:
                await asyncio.to_thread(self.dino_service.load_model)

            start_t = time.perf_counter()
            detections, w, h = await asyncio.to_thread(
                self.dino_service.detect_objects,
                image,
                text_prompt,
                box_threshold=confidence_threshold,
            )
            elapsed = time.perf_counter() - start_t

            return DetectResponse(
                success=True,
                detections=detections,
                image_width=w,
                image_height=h,
                detection_count=len(detections),
                processing_time_seconds=round(max(0.0001, elapsed), 4),
                coordinate_convention="pixel coordinates [x_min, y_min, x_max, y_max], origin at top-left",
            )

    async def analyze_and_detect(
        self,
        image: Image.Image,
        question: str,
        text_prompt: str,
        confidence_threshold: Optional[float] = None,
    ) -> AnalyzeAndDetectResponse:
        start_t = time.perf_counter()
        analysis_res: Optional[AnalyzeResponse] = None
        detect_res: Optional[DetectResponse] = None
        errors: List[str] = []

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
            return AnalyzeAndDetectResponse(
                success=False,
                analysis=None,
                detection=None,
                processing_time_seconds=round(max(0.0001, elapsed), 4),
                partial_failure=False,
                errors=errors,
            )

        return AnalyzeAndDetectResponse(
            success=True,
            analysis=analysis_res,
            detection=detect_res,
            processing_time_seconds=round(max(0.0001, elapsed), 4),
            partial_failure=(analysis_res is None or detect_res is None),
            errors=errors if errors else None,
        )

    def analyze_land_cover(self, raster_bytes: bytes, ext: str) -> LandCoverResponse:
        return self.landcover_service.analyze_raster(raster_bytes, ext)

    async def detect_changes(
        self,
        before_bytes: bytes,
        before_ext: str,
        after_bytes: bytes,
        after_ext: str,
        threshold: Optional[float] = None,
        include_mask: bool = False,
    ) -> ChangeDetectionResponse:
        req_start = time.perf_counter()
        async with self._cd_lock:
            if not self.change_detection_service.is_loaded:
                loaded = await asyncio.to_thread(self.change_detection_service.load_model)
                if not loaded:
                    raise ModelNotAvailableException(
                        self.change_detection_service.initialization_error
                        or "Change detection weights are not loaded."
                    )

            t0 = time.perf_counter()
            try:
                out = await asyncio.to_thread(
                    self.change_detection_service.detect_pair,
                    before_bytes,
                    before_ext,
                    after_bytes,
                    after_ext,
                    threshold,
                    include_mask,
                )
            except ValueError as exc:
                raise InvalidImageException(str(exc))
            except torch.cuda.OutOfMemoryError:
                _cleanup_cuda()
                raise OutOfMemoryException("GPU ran out of memory during change detection.")
            except OSError as exc:
                raise InvalidImageException(f"Could not read uploaded image pair: {exc}")
            except Exception as exc:
                logger.error(f"Inference error in ChangeDetectionService: {exc}", exc_info=True)
                raise ModelInferenceException(f"Change detection failure: {exc}")

            inf_seconds = round(max(0.0001, time.perf_counter() - t0), 4)
            total_seconds = round(max(0.0001, time.perf_counter() - req_start), 4)

            return ChangeDetectionResponse(
                success=True,
                description=out["description"],
                confidence=out["confidence"],
                num_regions=out["num_regions"],
                percent_changed=out["percent_changed"],
                overlay_png_base64=out["overlay_png_base64"],
                mask_png_base64=out["mask_png_base64"],
                trace=ChangeDetectionTrace(
                    task="change_detection",
                    model=CD_MODEL_NAME,
                    weights=out["weights"],
                    threshold=out["threshold"],
                    tile_size=CD_TILE_SIZE,
                    tile_stride=CD_TILE_STRIDE,
                    device=str(self.device),
                    image_size=out["image_size"],
                    seconds=inf_seconds,
                ),
                processing_time_seconds=total_seconds,
            )


model_manager = ModelManager.get_instance()
