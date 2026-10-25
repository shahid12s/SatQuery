"""
Land-Cover Raster Analysis Endpoint
"""
from fastapi import APIRouter, UploadFile, File
from backend.schemas.land_cover import LandCoverResponse
from backend.schemas.common import ErrorResponse
from backend.services.model_manager import model_manager
from backend.utils.image_utils import validate_and_read_image_bytes

router = APIRouter(tags=["Land-Cover Raster Analysis"])


@router.post(
    "/land-cover",
    response_model=LandCoverResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid file format or non-GeoTIFF raster"},
        413: {"model": ErrorResponse, "description": "File exceeds permitted upload size limit"}
    },
    summary="Compute Verified Land-Cover Class Distribution",
    description=(
        "Accepts a verified DFC 2020 / SEN12MS GeoTIFF land-cover classification mask (.tif/.tiff). "
        "Computes real raster pixel statistics according to certified IEEE GRSS DFC class definitions. "
        "Strictly distinguishes ground-truth raster data from model-generated text descriptions."
    )
)
async def analyze_land_cover(
    image: UploadFile = File(..., description="DFC/SEN12MS GeoTIFF classification raster (.tif or .tiff)")
) -> LandCoverResponse:
    # 1. Validate file presence and format
    contents, ext = await validate_and_read_image_bytes(image)

    # 2. Extract land-cover statistics directly from raster
    return model_manager.analyze_land_cover(contents, ext)
