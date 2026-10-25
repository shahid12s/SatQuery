"""
Combined analysis and detection response schema
"""
from typing import Optional, List
from pydantic import BaseModel, Field
from backend.schemas.analyze import AnalyzeResponse
from backend.schemas.detect import DetectResponse


class AnalyzeAndDetectResponse(BaseModel):
    success: bool = Field(True, description="Whether combined operation completed")
    analysis: Optional[AnalyzeResponse] = Field(None, description="Qwen question answering result")
    detection: Optional[DetectResponse] = Field(None, description="Grounding DINO detection result")
    processing_time_seconds: float = Field(..., description="Total processing time in seconds")
    partial_failure: bool = Field(False, description="True if one pipeline succeeded while the other failed")
    errors: Optional[List[str]] = Field(None, description="Error messages if a component encountered an issue")
