"""
V1 API Router Aggregator
"""
from fastapi import APIRouter
from backend.api.v1.endpoints import (
    health,
    analyze,
    detect,
    analyze_and_detect,
    land_cover,
)

v1_router = APIRouter()

# Register sub-routers
v1_router.include_router(health.router)
v1_router.include_router(analyze.router)
v1_router.include_router(detect.router)
v1_router.include_router(analyze_and_detect.router)
v1_router.include_router(land_cover.router)
