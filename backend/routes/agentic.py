"""
SatQuery Agentic Router
Routes user questions via explicit if / elif / else intent rules to:
  1. Grounding DINO (object detection and bounding-box localization)
  2. Qwen3-VL (summarization and visual-language reasoning via QWEN_VLM_API_URL)
  3. Clarification fallback when intent is ambiguous
"""
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.image_utils import load_image_to_pil, validate_and_read_image_bytes
from backend.models import ModelNotAvailableException, model_manager

logger = logging.getLogger(__name__)
router = APIRouter()

DETECTION_ACTIONS: Tuple[str, ...] = (
    "detect",
    "find",
    "locate",
    "located",
    "highlight",
    "mark",
    "draw",
    "box",
    "boxes",
    "bounding box",
    "bounding boxes",
    "show where",
    "where is",
    "where are",
    "pinpoint",
)

OBJECT_CLASSES: Tuple[str, ...] = (
    "building",
    "buildings",
    "ship",
    "ships",
    "road",
    "roads",
    "vehicle",
    "vehicles",
    "bridge",
    "bridges",
    "airport",
    "airports",
    "aircraft",
    "plane",
    "planes",
    "storage tank",
    "storage tanks",
    "tank",
    "tanks",
    "tree",
    "trees",
    "vegetation",
    "water body",
    "water bodies",
    "water",
    "lake",
    "lakes",
    "river",
    "rivers",
    "harbor",
    "port",
    "runway",
)

VISUAL_REASONING_TERMS: Tuple[str, ...] = (
    "summarize",
    "summary",
    "describe",
    "explain",
    "interpretation",
    "interpret",
    "layout",
    "arrangement",
    "structure",
    "appearance",
    "characteristics",
    "overview",
    "why",
    "how",
    "what",
    "could",
    "would",
    "might",
    "happen",
    "settlement",
    "area",
    "scene",
    "concentrated",
    "narrow",
    "removed",
)

PROMPT_STOPWORDS = {
    "detect", "find", "locate", "located", "highlight", "mark", "draw",
    "box", "boxes", "bounding", "around", "identify", "show", "where",
    "is", "are", "all", "the", "a", "an", "in", "on", "of", "this",
    "that", "image", "satellite", "sar", "optical", "please", "me", "and",
}


class AgenticTask(BaseModel):
    task: str
    model: str
    status: str
    endpoint: str
    reason: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class AgenticRouteResponse(BaseModel):
    success: bool
    status: str  # "completed" | "failed" | "unavailable" | "needs_clarification"
    question: str
    detected_intent: str  # "object_detection" | "visual_reasoning" | "unclear"
    selected_model: Optional[str] = None
    reason: str
    modalities: List[str]
    intents: List[str]
    selected_models: List[str]
    extracted_prompt: Optional[str] = None
    final_answer: Optional[str] = None
    detections: Optional[List[Dict[str, Any]]] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    detection_count: Optional[int] = None
    overlay_png_base64: Optional[str] = None
    mask_png_base64: Optional[str] = None
    percent_changed: Optional[float] = None
    num_regions: Optional[int] = None
    change_confidence: Optional[float] = None
    processing_time_seconds: Optional[float] = None
    error: Optional[str] = None
    tasks: List[AgenticTask] = []


def _contains_term(normalized_question: str, terms: Tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(term)}\b", normalized_question) for term in terms)


def is_object_detection_request(question: str) -> bool:
    """Return True when the question asks to detect, find, locate, highlight, or box objects."""
    normalized = " ".join(question.lower().split())
    if _contains_term(normalized, DETECTION_ACTIONS):
        return True
    has_object = _contains_term(normalized, OBJECT_CLASSES)
    if has_object and _contains_term(normalized, ("identify", "spot", "count")):
        return True
    return False


def is_visual_reasoning_request(question: str) -> bool:
    """Return True when the question asks for summarization, description, or visual reasoning."""
    normalized = " ".join(question.lower().split())
    return _contains_term(normalized, VISUAL_REASONING_TERMS)


CHANGE_DETECTION_TERMS: Tuple[str, ...] = (
    "change detection",
    "what changes",
    "changes occurred",
    "before and after",
    "between these two",
    "compare these",
)


def is_change_detection_request(question: str) -> bool:
    """Return True when a question explicitly refers to bi-temporal change comparison."""
    normalized = " ".join(question.lower().split())
    return _contains_term(normalized, CHANGE_DETECTION_TERMS)


def extract_object_prompt(question: str) -> str:
    """Extract target object label(s) from a detection request for Grounding DINO."""
    normalized = " ".join(question.lower().split())
    matched = [
        label for label in OBJECT_CLASSES
        if re.search(rf"\b{re.escape(label)}\b", normalized)
    ]
    if matched:
        # Deduplicate while keeping longer multi-word labels (e.g. 'water bodies' before 'water')
        deduped: List[str] = []
        for item in matched:
            if not any(item != existing and item in existing for existing in matched):
                if item not in deduped:
                    deduped.append(item)
        return ", ".join(deduped)

    tokens = [
        tok for tok in re.findall(r"[a-z0-9\-]+", normalized)
        if tok not in PROMPT_STOPWORDS
    ]
    return " ".join(tokens) if tokens else "objects"


def _detect_modality(filename: str, ext: str) -> str:
    name = filename.lower()
    if "sar" in name or "sentinel1" in name or "s1_" in name or "_vv" in name or "_vh" in name:
        return "Sentinel-1 SAR"
    if "optical" in name or "sentinel2" in name or "s2_" in name:
        return "Sentinel-2 Optical"
    if ext in {".tif", ".tiff"}:
        return "GeoTIFF Satellite Raster"
    return "Optical RGB Image"


@router.post(
    "/route",
    response_model=AgenticRouteResponse,
    tags=["Agentic Routing"],
    summary="Route a satellite question via if/elif/else rules to Grounding DINO or Qwen3-VL",
)
async def route_question(
    image: UploadFile = File(..., description="Uploaded satellite image (PNG, JPG, WEBP, or GeoTIFF)"),
    question: str = Form(..., description="Natural-language request about the uploaded imagery"),
    secondary_image: Optional[UploadFile] = File(None, description="Optional second image"),
    confidence_threshold: Optional[float] = Form(None, description="Optional Grounding DINO confidence threshold (0.0 to 1.0)"),
):
    cleaned_question = " ".join((question or "").split())
    if not cleaned_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The 'question' field must not be empty.",
        )
    if confidence_threshold is not None and not (0.0 <= confidence_threshold <= 1.0):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Confidence threshold must be between 0.0 and 1.0.",
        )

    primary_bytes, primary_ext = await validate_and_read_image_bytes(image)
    modalities = [_detect_modality(image.filename or "", primary_ext)]
    secondary_bytes: Optional[bytes] = None
    second_ext: Optional[str] = None
    if secondary_image is not None:
        secondary_bytes, second_ext = await validate_and_read_image_bytes(secondary_image)
        modalities.append(_detect_modality(secondary_image.filename or "", second_ext))

    start_t = time.perf_counter()

    # ------------------------------------------------------------------
    # Explicit if / elif / else Agentic Routing
    # ------------------------------------------------------------------
    if secondary_bytes is not None and second_ext is not None:
        detected_intent = "change_detection"
        selected_model = "Siamese ResNet-18 Change Detector"
        reason = "Before and After image pair provided for bi-temporal change detection."

        try:
            cd_res = await model_manager.detect_changes(
                primary_bytes,
                primary_ext,
                secondary_bytes,
                second_ext,
                include_mask=False,
            )
            cd_dump = cd_res.model_dump()
            task = AgenticTask(
                task="change_detection",
                model=selected_model,
                status="completed",
                endpoint="POST /api/v1/change-detection",
                reason=reason,
                result={
                    "description": cd_res.description,
                    "percent_changed": cd_res.percent_changed,
                    "num_regions": cd_res.num_regions,
                    "confidence": cd_res.confidence,
                },
            )
            return AgenticRouteResponse(
                success=True,
                status="completed",
                question=cleaned_question,
                detected_intent=detected_intent,
                selected_model=selected_model,
                reason=reason,
                modalities=modalities,
                intents=[detected_intent],
                selected_models=[selected_model],
                final_answer=cd_res.description,
                overlay_png_base64=cd_dump["overlay_png_base64"],
                mask_png_base64=cd_dump["mask_png_base64"],
                percent_changed=cd_res.percent_changed,
                num_regions=cd_res.num_regions,
                change_confidence=cd_res.confidence,
                image_height=cd_res.trace.image_size[0],
                image_width=cd_res.trace.image_size[1],
                processing_time_seconds=round(time.perf_counter() - start_t, 4),
                tasks=[task],
            )
        except ModelNotAvailableException as exc:
            err_msg = exc.message
            task = AgenticTask(
                task="change_detection",
                model=selected_model,
                status="unavailable",
                endpoint="POST /api/v1/change-detection",
                reason=reason,
                error=err_msg,
            )
            payload = AgenticRouteResponse(
                success=False,
                status="unavailable",
                question=cleaned_question,
                detected_intent=detected_intent,
                selected_model=selected_model,
                reason=reason,
                modalities=modalities,
                intents=[detected_intent],
                selected_models=[selected_model],
                final_answer=None,
                processing_time_seconds=round(time.perf_counter() - start_t, 4),
                error=err_msg,
                tasks=[task],
            )
            return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload.model_dump())
        except Exception as exc:
            logger.exception("Change Detection routing execution failed")
            err_msg = str(exc)
            task = AgenticTask(
                task="change_detection",
                model=selected_model,
                status="failed",
                endpoint="POST /api/v1/change-detection",
                reason=reason,
                error=err_msg,
            )
            return AgenticRouteResponse(
                success=False,
                status="failed",
                question=cleaned_question,
                detected_intent=detected_intent,
                selected_model=selected_model,
                reason=reason,
                modalities=modalities,
                intents=[detected_intent],
                selected_models=[selected_model],
                final_answer=None,
                processing_time_seconds=round(time.perf_counter() - start_t, 4),
                error=err_msg,
                tasks=[task],
            )

    elif is_change_detection_request(cleaned_question):
        return AgenticRouteResponse(
            success=False,
            status="needs_clarification",
            question=cleaned_question,
            detected_intent="change_detection",
            selected_model="Siamese ResNet-18 Change Detector",
            reason="Change detection requires both Before and After images.",
            modalities=modalities,
            intents=["change_detection"],
            selected_models=[],
            final_answer="Please switch to Change Detection upload mode and provide both a Before image and an After image.",
            processing_time_seconds=round(time.perf_counter() - start_t, 4),
            tasks=[],
        )

    elif is_object_detection_request(cleaned_question):
        detected_intent = "object_detection"
        selected_model = "Grounding DINO Tiny"
        reason = "Question requests object detection, localization, or bounding-box highlighting."
        extracted_prompt = extract_object_prompt(cleaned_question)

        try:
            pil_image = load_image_to_pil(primary_bytes, primary_ext)
            det_res = await model_manager.detect_objects(
                pil_image,
                extracted_prompt,
                confidence_threshold,
            )
            det_dump = det_res.model_dump()
            answer = f"Grounding DINO detected {det_res.detection_count} object(s) for '{extracted_prompt}'."
            task = AgenticTask(
                task="object_detection",
                model=selected_model,
                status="completed",
                endpoint="POST /api/v1/detect",
                reason=reason,
                result=det_dump,
            )
            return AgenticRouteResponse(
                success=True,
                status="completed",
                question=cleaned_question,
                detected_intent=detected_intent,
                selected_model=selected_model,
                reason=reason,
                modalities=modalities,
                intents=[detected_intent],
                selected_models=[selected_model],
                extracted_prompt=extracted_prompt,
                final_answer=answer,
                detections=det_dump["detections"],
                image_width=det_res.image_width,
                image_height=det_res.image_height,
                detection_count=det_res.detection_count,
                processing_time_seconds=round(time.perf_counter() - start_t, 4),
                tasks=[task],
            )
        except ModelNotAvailableException as exc:
            err_msg = exc.message
            task = AgenticTask(
                task="object_detection",
                model=selected_model,
                status="unavailable",
                endpoint="POST /api/v1/detect",
                reason=reason,
                error=err_msg,
            )
            payload = AgenticRouteResponse(
                success=False,
                status="unavailable",
                question=cleaned_question,
                detected_intent=detected_intent,
                selected_model=selected_model,
                reason=reason,
                modalities=modalities,
                intents=[detected_intent],
                selected_models=[selected_model],
                extracted_prompt=extracted_prompt,
                final_answer=None,
                processing_time_seconds=round(time.perf_counter() - start_t, 4),
                error=err_msg,
                tasks=[task],
            )
            return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload.model_dump())
        except Exception as exc:
            logger.exception("Grounding DINO routing execution failed")
            err_msg = str(exc)
            task = AgenticTask(
                task="object_detection",
                model=selected_model,
                status="failed",
                endpoint="POST /api/v1/detect",
                reason=reason,
                error=err_msg,
            )
            return AgenticRouteResponse(
                success=False,
                status="failed",
                question=cleaned_question,
                detected_intent=detected_intent,
                selected_model=selected_model,
                reason=reason,
                modalities=modalities,
                intents=[detected_intent],
                selected_models=[selected_model],
                extracted_prompt=extracted_prompt,
                final_answer=None,
                processing_time_seconds=round(time.perf_counter() - start_t, 4),
                error=err_msg,
                tasks=[task],
            )

    elif is_visual_reasoning_request(cleaned_question):
        detected_intent = "visual_reasoning"
        selected_model = "Qwen3-VL"
        reason = "Question requests image summarization, description, or visual-language reasoning."

        try:
            pil_image = load_image_to_pil(primary_bytes, primary_ext)
            analysis_res = await model_manager.analyze_image(pil_image, cleaned_question)
            task = AgenticTask(
                task="visual_reasoning",
                model=selected_model,
                status="completed",
                endpoint="POST /api/v1/analyze",
                reason=reason,
                result=analysis_res.model_dump(),
            )
            return AgenticRouteResponse(
                success=True,
                status="completed",
                question=cleaned_question,
                detected_intent=detected_intent,
                selected_model=selected_model,
                reason=reason,
                modalities=modalities,
                intents=[detected_intent],
                selected_models=[selected_model],
                final_answer=analysis_res.answer,
                processing_time_seconds=round(time.perf_counter() - start_t, 4),
                tasks=[task],
            )
        except ModelNotAvailableException as exc:
            err_msg = exc.message
            task = AgenticTask(
                task="visual_reasoning",
                model=selected_model,
                status="unavailable",
                endpoint="POST /api/v1/analyze",
                reason=reason,
                error=err_msg,
            )
            payload = AgenticRouteResponse(
                success=False,
                status="unavailable",
                question=cleaned_question,
                detected_intent=detected_intent,
                selected_model=selected_model,
                reason=reason,
                modalities=modalities,
                intents=[detected_intent],
                selected_models=[selected_model],
                final_answer=None,
                processing_time_seconds=round(time.perf_counter() - start_t, 4),
                error=err_msg,
                tasks=[task],
            )
            return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload.model_dump())
        except Exception as exc:
            logger.exception("Qwen3-VL routing execution failed")
            err_msg = str(exc)
            task = AgenticTask(
                task="visual_reasoning",
                model=selected_model,
                status="failed",
                endpoint="POST /api/v1/analyze",
                reason=reason,
                error=err_msg,
            )
            return AgenticRouteResponse(
                success=False,
                status="failed",
                question=cleaned_question,
                detected_intent=detected_intent,
                selected_model=selected_model,
                reason=reason,
                modalities=modalities,
                intents=[detected_intent],
                selected_models=[selected_model],
                final_answer=None,
                processing_time_seconds=round(time.perf_counter() - start_t, 4),
                error=err_msg,
                tasks=[task],
            )

    else:
        clarify_msg = (
            "Please clarify whether you want object detection "
            "(e.g., 'Detect buildings' or 'Find ships') or an image explanation/summary "
            "(e.g., 'Summarize this image' or 'Describe the settlement layout')."
        )
        return AgenticRouteResponse(
            success=False,
            status="needs_clarification",
            question=cleaned_question,
            detected_intent="unclear",
            selected_model=None,
            reason="Question did not clearly match object detection or visual-language reasoning.",
            modalities=modalities,
            intents=["unclear"],
            selected_models=[],
            final_answer=clarify_msg,
            processing_time_seconds=round(time.perf_counter() - start_t, 4),
            tasks=[],
        )
