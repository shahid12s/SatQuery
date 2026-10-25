"""
Pytest configuration and mock fixtures for SatQuery API tests
"""
import io
import pytest
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.model_manager import model_manager
from backend.schemas.analyze import AnalyzeResponse
from backend.schemas.detect import DetectResponse
from backend.schemas.analyze_and_detect import AnalyzeAndDetectResponse
from backend.schemas.common import DetectionItem, BoundingBox


@pytest.fixture(scope="session")
def client():
    """FastAPI TestClient session."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_png_bytes():
    """Generates an in-memory 256x256 RGB PNG image for testing."""
    img = Image.new("RGB", (256, 256), color=(73, 109, 137))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


@pytest.fixture
def sample_geotiff_raster_bytes():
    """Generates an in-memory 100x100 single-band GeoTIFF land-cover raster using rasterio."""
    import rasterio
    from rasterio.transform import from_origin

    # Create dummy classification mask: Forest (1), Croplands (6), Water (10)
    data = np.zeros((100, 100), dtype=np.uint8)
    data[:50, :] = 1   # 50% Forest
    data[50:80, :] = 6 # 30% Croplands
    data[80:, :] = 10  # 20% Water Bodies

    transform = from_origin(13.4, 52.5, 10.0, 10.0)
    buf = io.BytesIO()
    with rasterio.open(
        buf,
        "w",
        driver="GTiff",
        height=100,
        width=100,
        count=1,
        dtype=data.dtype,
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(data, 1)

    buf.seek(0)
    return buf.getvalue()


@pytest.fixture
def mock_analyze(monkeypatch):
    """Mocks ModelManager.analyze_image for fast unit tests."""
    async def _mock_analyze(image, question):
        return AnalyzeResponse(
            success=True,
            question=question,
            answer="This satellite scene predominantly features forest (50.0%) and croplands (30.0%).",
            model="Qwen3-VL-4B-Instruct (Mocked)",
            processing_time_seconds=0.042
        )
    monkeypatch.setattr(model_manager, "analyze_image", _mock_analyze)


@pytest.fixture
def mock_detect(monkeypatch):
    """Mocks ModelManager.detect_objects for fast unit tests."""
    async def _mock_detect(image, text_prompt, confidence_threshold=None):
        w, h = image.size
        detections = [
            DetectionItem(
                label="building",
                confidence=0.885,
                box=BoundingBox(x_min=30.0, y_min=45.0, x_max=120.0, y_max=160.0)
            ),
            DetectionItem(
                label="storage tank",
                confidence=0.742,
                box=BoundingBox(x_min=140.0, y_min=80.0, x_max=195.0, y_max=135.0)
            )
        ]
        return DetectResponse(
            success=True,
            detections=detections,
            image_width=w,
            image_height=h,
            detection_count=len(detections),
            processing_time_seconds=0.035,
            coordinate_convention="pixel coordinates [x_min, y_min, x_max, y_max], origin at top-left"
        )
    monkeypatch.setattr(model_manager, "detect_objects", _mock_detect)


@pytest.fixture
def mock_detect_empty(monkeypatch):
    """Mocks ModelManager.detect_objects returning zero detections."""
    async def _mock_detect_empty(image, text_prompt, confidence_threshold=None):
        w, h = image.size
        return DetectResponse(
            success=True,
            detections=[],
            image_width=w,
            image_height=h,
            detection_count=0,
            processing_time_seconds=0.015,
            coordinate_convention="pixel coordinates [x_min, y_min, x_max, y_max], origin at top-left"
        )
    monkeypatch.setattr(model_manager, "detect_objects", _mock_detect_empty)
