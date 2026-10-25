"""
Object grounding / detection schemas
"""
from typing import List
from pydantic import BaseModel, Field
from backend.schemas.common import DetectionItem


class DetectResponse(BaseModel):
    success: bool = Field(True, description="Indicates whether detection completed successfully")
    detections: List[DetectionItem] = Field(..., description="List of detected objects and their bounding boxes")
    image_width: int = Field(..., description="Width of the processed image in pixels")
    image_height: int = Field(..., description="Height of the processed image in pixels")
    detection_count: int = Field(..., description="Total count of detected objects above threshold")
    processing_time_seconds: float = Field(..., description="Elapsed execution time in seconds")
    coordinate_convention: str = Field(
        "pixel coordinates [x_min, y_min, x_max, y_max], origin at top-left",
        description="Bounding box coordinate convention"
    )
