"""
SatQuery Backend Configuration
"""
from typing import List, Union
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import field_validator
import os


class Settings(BaseSettings):
    PROJECT_NAME: str = "SatQuery API"
    VERSION: str = "1.0.0"
    API_V1_PREFIX: str = "/api/v1"
    DEBUG: bool = False
    
    # Server configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # CORS
    CORS_ORIGINS: Union[List[str], str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "*"
    ]
    
    @field_validator("CORS_ORIGINS", mode="after")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str):
            if v.startswith("[") and v.endswith("]"):
                import json
                try:
                    return json.loads(v)
                except Exception:
                    pass
            return [i.strip() for i in v.split(",") if i.strip()]
        elif isinstance(v, list):
            return v
        return ["*"]

    # Uploads & file validation
    MAX_UPLOAD_SIZE_MB: int = 25
    ALLOWED_IMAGE_EXTENSIONS: Union[List[str], str] = [
        ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"
    ]

    @field_validator("ALLOWED_IMAGE_EXTENSIONS", mode="after")
    @classmethod
    def assemble_extensions(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str):
            return [i.strip() for i in v.split(",") if i.strip()]
        return v
    
    # Hardware & Inference Execution
    DEVICE: str = "auto"  # "auto", "cuda", or "cpu"
    LOAD_MODELS_ON_STARTUP: bool = False
    
    # Qwen3-VL Model Configuration
    QWEN_BASE_MODEL_ID: str = "Qwen/Qwen3-VL-4B-Instruct"
    QWEN_ADAPTER_PATH: str = "outputs/qwen_lora_adapter"
    QWEN_MAX_NEW_TOKENS: int = 256
    
    # Grounding DINO Model Configuration
    DINO_MODEL_ID: str = "IDEA-Research/grounding-dino-tiny"
    DINO_MODEL_PATH: str = "outputs/grounding_dino"
    DINO_DEFAULT_BOX_THRESHOLD: float = 0.25
    DINO_DEFAULT_TEXT_THRESHOLD: float = 0.20
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )


settings = Settings()
