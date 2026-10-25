"""
Land-cover analysis response schema
"""
from typing import Dict
from pydantic import BaseModel, Field


class LandCoverResponse(BaseModel):
    success: bool = Field(True, description="Indicates whether land-cover analysis succeeded")
    source_type: str = Field(
        "raster_ground_truth",
        description="Source of statistics: 'raster_ground_truth' from validated DFC/SEN12MS GeoTIFF rasters"
    )
    class_percentages: Dict[str, float] = Field(
        ...,
        description="Dictionary mapping DFC land cover class name to coverage percentage (0.0 - 100.0%)"
    )
    total_pixels: int = Field(..., description="Total pixel area analyzed")
    classified_pixels: int = Field(..., description="Number of pixels mapped to known DFC classes")
    scene_description: str = Field(..., description="Summary text description of land-cover distribution")
    note: str = Field(
        ...,
        description="Scientific note distinguishing verified raster mask statistics from text VQA"
    )
