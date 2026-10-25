"""
Endpoints package export
"""
from backend.api.v1.endpoints import (
    health,
    analyze,
    detect,
    analyze_and_detect,
    land_cover,
)

__all__ = ["health", "analyze", "detect", "analyze_and_detect", "land_cover"]
