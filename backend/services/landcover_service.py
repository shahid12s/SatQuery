"""
Land-Cover Analysis Service
"""
import logging
from backend.schemas.land_cover import LandCoverResponse
from backend.utils.image_utils import extract_dfc_raster_statistics
from backend.utils.exceptions import InvalidImageException

logger = logging.getLogger(__name__)


class LandCoverService:
    """
    Handles land-cover class distribution analysis for real DFC / SEN12MS raster files.
    Clearly distinguishes verified ground-truth raster data from model-generated descriptions.
    """
    def analyze_raster(self, raster_bytes: bytes, ext: str) -> LandCoverResponse:
        """
        Calculates land-cover percentages directly from a verified GeoTIFF classification mask.
        Rejects non-raster files to avoid fabricating fake land-cover masks from arbitrary RGB pixels.
        """
        if ext not in [".tif", ".tiff"]:
            raise InvalidImageException(
                "Land-cover analysis endpoint requires a single-band GeoTIFF (.tif/.tiff) classification mask "
                "from DFC 2020 or SEN12MS. For RGB optical images, use POST /api/v1/analyze for natural-language "
                "land-cover characterization."
            )

        stats = extract_dfc_raster_statistics(raster_bytes, ext)

        return LandCoverResponse(
            success=True,
            source_type="raster_ground_truth",
            class_percentages=stats["class_percentages"],
            total_pixels=stats["total_pixels"],
            classified_pixels=stats["classified_pixels"],
            scene_description=stats["scene_description"],
            note=(
                "Land-cover statistics are computed directly from certified DFC 2020 / SEN12MS integer class masks. "
                "No synthetic segmentation masks or fabricated RGB pixel ratios were used."
            )
        )
