"""
Image validation, GeoTIFF multi-spectral / SAR preprocessing, and format conversion
"""
import io
import os
from typing import Any, Dict, Tuple
import numpy as np
from PIL import Image
from fastapi import UploadFile

from backend.config import settings
from backend.models import FileTooLargeException, InvalidImageException

# DFC / SEN12MS Standard Class Mapping
DFC_CLASSES: Dict[int, str] = {
    1: "Forest",
    2: "Shrubland",
    3: "Savanna",
    4: "Grassland",
    5: "Wetlands",
    6: "Croplands",
    7: "Urban and Built-up Infrastructure",
    8: "Snow and Ice",
    9: "Barren Land",
    10: "Water Bodies",
}


def stretch_band(band: np.ndarray) -> np.ndarray:
    """
    Apply 2%-98% cumulative contrast stretching to raw multi-spectral / SAR raster bands.
    Converts raw float/uint16 into normalized uint8 range [0, 255].
    """
    band = band.astype(np.float32)
    valid = np.isfinite(band)
    if not valid.any():
        return np.zeros(band.shape, dtype=np.uint8)
    low, high = np.percentile(band[valid], [2, 98])
    if high <= low:
        high = low + 1.0
    band = np.clip((band - low) / (high - low), 0.0, 1.0)
    band[~valid] = 0.0
    return (band * 255).astype(np.uint8)


async def validate_and_read_image_bytes(file: UploadFile) -> Tuple[bytes, str]:
    """Validate uploaded file presence, extension, and size limit."""
    if not file or not file.filename:
        raise InvalidImageException("No image file provided in upload request.")

    _, ext = os.path.splitext(file.filename.lower())
    if ext not in settings.ALLOWED_IMAGE_EXTENSIONS:
        allowed = ", ".join(settings.ALLOWED_IMAGE_EXTENSIONS)
        raise InvalidImageException(
            f"Unsupported file format '{ext}'. Supported formats: {allowed}."
        )

    contents = await file.read()
    if not contents:
        raise InvalidImageException("Uploaded image file is empty (0 bytes).")

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if len(contents) > max_bytes:
        raise FileTooLargeException(
            f"Uploaded file size ({len(contents) / (1024 * 1024):.2f} MB) exceeds limit of {settings.MAX_UPLOAD_SIZE_MB} MB."
        )

    return contents, ext


def load_image_to_pil(contents: bytes, ext: str) -> Image.Image:
    """Decode uploaded image bytes (web formats or Sentinel-2/Sentinel-1 GeoTIFF) into RGB PIL Image."""
    if ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp"]:
        try:
            image = Image.open(io.BytesIO(contents))
            image.load()
            return image.convert("RGB")
        except Exception as e:
            raise InvalidImageException(f"Failed to decode image: {str(e)}")

    if ext in [".tif", ".tiff"]:
        try:
            from rasterio.io import MemoryFile

            with MemoryFile(contents) as memfile:
                with memfile.open() as src:
                    band_count = src.count
                    if band_count >= 4:
                        # Sentinel-2 Optical: Bands 4 (R), 3 (G), 2 (B)
                        rgb_array = np.dstack([
                            stretch_band(src.read(4)),
                            stretch_band(src.read(3)),
                            stretch_band(src.read(2)),
                        ])
                    elif band_count == 3:
                        rgb_array = np.dstack([
                            stretch_band(src.read(1)),
                            stretch_band(src.read(2)),
                            stretch_band(src.read(3)),
                        ])
                    elif band_count == 2:
                        # Sentinel-1 SAR: VV, VH -> Composite RGB (VV, VH, VV-VH)
                        b1 = src.read(1)
                        b2 = src.read(2)
                        diff = stretch_band(np.clip(b1.astype(np.float32) - b2.astype(np.float32), -30, 30))
                        rgb_array = np.dstack([stretch_band(b1), stretch_band(b2), diff])
                    else:
                        band = stretch_band(src.read(1))
                        rgb_array = np.dstack([band, band, band])

                    return Image.fromarray(rgb_array).convert("RGB")
        except Exception as e:
            try:
                image = Image.open(io.BytesIO(contents))
                image.load()
                return image.convert("RGB")
            except Exception:
                raise InvalidImageException(f"Failed to process GeoTIFF raster: {str(e)}")

    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
        return image.convert("RGB")
    except Exception as e:
        raise InvalidImageException(f"Unsupported or corrupted image file: {str(e)}")


def extract_dfc_raster_statistics(contents: bytes, ext: str) -> Dict[str, Any]:
    """Compute verified ground-truth DFC / SEN12MS class distribution percentages from a GeoTIFF mask."""
    if ext not in [".tif", ".tiff"]:
        raise InvalidImageException(
            "Land-cover raster statistics require a GeoTIFF (.tif / .tiff) classification mask."
        )

    try:
        from rasterio.io import MemoryFile

        with MemoryFile(contents) as memfile:
            with memfile.open() as src:
                mask = src.read(1)
                total_px = int(mask.size)
                classes, counts = np.unique(mask, return_counts=True)

                class_pcts: Dict[str, float] = {}
                classified_px = 0
                for c, cnt in zip(classes, counts):
                    c_int = int(c)
                    if c_int in DFC_CLASSES:
                        pct = round((float(cnt) / total_px) * 100.0, 2)
                        if pct >= 0.1:
                            class_pcts[DFC_CLASSES[c_int]] = pct
                        classified_px += int(cnt)

                sorted_classes = sorted(class_pcts.items(), key=lambda x: x[1], reverse=True)
                if not sorted_classes:
                    desc = "No standard DFC land-cover classes identified in raster."
                else:
                    desc = ", ".join([f"{cls} ({pct}%)" for cls, pct in sorted_classes])

                return {
                    "class_percentages": dict(sorted_classes),
                    "total_pixels": total_px,
                    "classified_pixels": classified_px,
                    "scene_description": f"Verified land-cover distribution: {desc}.",
                }
    except Exception as e:
        raise InvalidImageException(f"Failed to extract land cover raster statistics: {str(e)}")
