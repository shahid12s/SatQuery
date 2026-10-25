"""
Shared schemas and models across SatQuery API
"""
from typing import List, Optional, Any, Dict, Union
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """
    Coordinates in original-image pixel space.
    Origin (0, 0) is at top-left corner.
    """
    x_min: float = Field(..., description="Minimum x coordinate (pixels from left edge)")
    y_min: float = Field(..., description="Minimum y coordinate (pixels from top edge)")
    x_max: float = Field(..., description="Maximum x coordinate (pixels from left edge)")
    y_max: float = Field(..., description="Maximum y coordinate (pixels from top edge)")


class DetectionItem(BaseModel):
    """
    Single detected object with label, confidence score, and pixel bounding box.
    """
    label: str = Field(..., description="Detected object label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")
    box: BoundingBox = Field(..., description="Bounding box in image pixel coordinates")


class ErrorResponse(BaseModel):
    """
    Standardized API error response format.
    """
    success: bool = False
    error: str = Field(..., description="Error message or error category")
    detail: Optional[Union[str, List[Dict[str, Any]]]] = Field(
        None, description="Detailed explanation or validation field errors"
    )
