"""
SatQuery API Pydantic Schemas
"""
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Coordinates in original-image pixel space; origin (0, 0) at top-left."""
    x_min: float = Field(..., description="Minimum x coordinate (pixels from left edge)")
    y_min: float = Field(..., description="Minimum y coordinate (pixels from top edge)")
    x_max: float = Field(..., description="Maximum x coordinate (pixels from left edge)")
    y_max: float = Field(..., description="Maximum y coordinate (pixels from top edge)")


class DetectionItem(BaseModel):
    """Single detected object with label, confidence score, and pixel bounding box."""
    label: str = Field(..., description="Detected object label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")
    box: BoundingBox = Field(..., description="Bounding box in image pixel coordinates")


class ErrorResponse(BaseModel):
    """Standardized API error response format."""
    success: bool = False
    error: str = Field(..., description="Error message or error category")
    detail: Optional[Union[str, List[Dict[str, Any]]]] = Field(
        None, description="Detailed explanation or validation field errors"
    )


class RootResponse(BaseModel):
    status: str = Field("ok", description="Server status indicator")
    service: str = Field("SatQuery API", description="Service identifier")
    version: str = Field("1.0.0", description="API version")


class ComponentHealth(BaseModel):
    status: str = Field(..., description="'ready', 'available_on_demand', 'degraded', or 'error'")
    details: Optional[str] = Field(None, description="Component status details")


class HealthResponse(BaseModel):
    status: str = Field(..., description="Overall system health status: 'healthy', 'degraded', or 'unhealthy'")
    api: str = Field("healthy", description="API web server status")
    device: str = Field(..., description="Inference device (cuda or cpu)")
    qwen: ComponentHealth = Field(..., description="Qwen3-VL VQA component health")
    grounding_dino: ComponentHealth = Field(..., description="Grounding DINO detector component health")
    change_detection: Optional[ComponentHealth] = Field(None, description="Siamese ResNet-18 change detector health")


class ModelInfo(BaseModel):
    model_identifier: str = Field(..., description="Model name or repository identifier")
    loaded: bool = Field(..., description="Whether weights and processor are active in memory")
    training_status: str = Field(..., description="'FINE_TUNED_LORA' or 'PRETRAINED_ZERO_SHOT'")
    is_finetuned: bool = Field(..., description="Whether a fine-tuned adapter is loaded")
    device: str = Field(..., description="Execution device")
    supported_operations: List[str] = Field(..., description="List of operations supported by this model")
    notes: Optional[str] = Field(None, description="Architectural context")
    initialization_error: Optional[str] = Field(None, description="Error message if initialization failed")


class ModelsStatusResponse(BaseModel):
    success: bool = True
    models: Dict[str, ModelInfo] = Field(..., description="Status breakdown by model component")


class CapabilitiesResponse(BaseModel):
    success: bool = True
    supported_modalities: List[str] = Field(..., description="List of verified input modalities")
    supported_operations: List[str] = Field(..., description="List of available operations")
    model_architectures: Dict[str, str] = Field(..., description="Underlying model architectures")
    coordinate_convention: str = Field(..., description="Convention used for bounding box coordinates")
    limitations: List[str] = Field(..., description="Known operational or modality limitations")


class AnalyzeResponse(BaseModel):
    success: bool = Field(True, description="Indicates whether analysis completed successfully")
    question: str = Field(..., description="The query evaluated against the satellite image")
    answer: str = Field(..., description="The model-generated textual answer")
    model: str = Field(..., description="Name of the model used to produce the answer")
    processing_time_seconds: float = Field(..., description="Elapsed execution time in seconds")


class DetectResponse(BaseModel):
    success: bool = Field(True, description="Indicates whether detection completed successfully")
    detections: List[DetectionItem] = Field(..., description="List of detected objects and their bounding boxes")
    image_width: int = Field(..., description="Width of the processed image in pixels")
    image_height: int = Field(..., description="Height of the processed image in pixels")
    detection_count: int = Field(..., description="Total count of detected objects above threshold")
    processing_time_seconds: float = Field(..., description="Elapsed execution time in seconds")
    coordinate_convention: str = Field(
        "pixel coordinates [x_min, y_min, x_max, y_max], origin at top-left",
        description="Bounding box coordinate convention",
    )


class AnalyzeAndDetectResponse(BaseModel):
    success: bool = Field(True, description="Whether combined operation completed")
    analysis: Optional[AnalyzeResponse] = Field(None, description="Qwen question answering result")
    detection: Optional[DetectResponse] = Field(None, description="Grounding DINO detection result")
    processing_time_seconds: float = Field(..., description="Total processing time in seconds")
    partial_failure: bool = Field(False, description="True if one pipeline succeeded while the other failed")
    errors: Optional[List[str]] = Field(None, description="Error messages if a component encountered an issue")


class LandCoverResponse(BaseModel):
    success: bool = Field(True, description="Indicates whether land-cover analysis succeeded")
    source_type: str = Field(
        "raster_ground_truth",
        description="Source of statistics: 'raster_ground_truth' from validated DFC/SEN12MS GeoTIFF rasters",
    )
    class_percentages: Dict[str, float] = Field(
        ..., description="Dictionary mapping DFC land cover class name to coverage percentage (0.0 - 100.0%)"
    )
    total_pixels: int = Field(..., description="Total pixel area analyzed")
    classified_pixels: int = Field(..., description="Number of pixels mapped to known DFC classes")
    scene_description: str = Field(..., description="Summary text description of land-cover distribution")
    note: str = Field(..., description="Scientific note distinguishing verified raster statistics from text VQA")


class ChangeDetectionTrace(BaseModel):
    task: str = "change_detection"
    model: str
    weights: str
    threshold: float
    tile_size: int
    tile_stride: int
    device: str
    image_size: List[int]
    seconds: float


class ChangeDetectionResponse(BaseModel):
    success: bool = True
    description: str
    confidence: float
    num_regions: int
    percent_changed: float
    overlay_png_base64: str
    mask_png_base64: Optional[str] = None
    trace: ChangeDetectionTrace
    processing_time_seconds: float
