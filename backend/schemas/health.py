"""
Health, model status, and capability schemas
"""
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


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


class ModelInfo(BaseModel):
    model_identifier: str = Field(..., description="Model name or repository identifier")
    loaded: bool = Field(..., description="Whether weights and processor are active in memory")
    training_status: str = Field(..., description="'FINE_TUNED_LORA' or 'PRETRAINED_ZERO_SHOT'")
    is_finetuned: bool = Field(..., description="Whether a fine-tuned adapter is loaded")
    device: str = Field(..., description="Execution device")
    supported_operations: List[str] = Field(..., description="List of operations supported by this model")
    notes: Optional[str] = Field(None, description="Important architectural context or reason for configuration")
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
