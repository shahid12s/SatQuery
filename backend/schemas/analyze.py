"""
Question answering / image analysis schemas
"""
from pydantic import BaseModel, Field


class AnalyzeResponse(BaseModel):
    success: bool = Field(True, description="Indicates whether analysis completed successfully")
    question: str = Field(..., description="The query evaluated against the satellite image")
    answer: str = Field(..., description="The model-generated textual answer")
    model: str = Field(..., description="Name of the model used to produce the answer")
    processing_time_seconds: float = Field(..., description="Elapsed execution time in seconds")
