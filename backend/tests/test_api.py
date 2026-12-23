"""SatQuery API tests and optional real-model integration coverage."""
import glob
import io
import os
import numpy as np
import pytest
import torch
from fastapi import status
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import settings
from backend.main import app
from backend.models import (
    ModelManager,
    ModelNotAvailableException,
    OutOfMemoryException,
    model_manager,
)
from backend.schemas import (
    AnalyzeResponse,
    BoundingBox,
    ChangeDetectionResponse,
    ChangeDetectionTrace,
    DetectResponse,
    DetectionItem,
)


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_png_bytes():
    img = Image.new("RGB", (256, 256), color=(73, 109, 137))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


@pytest.fixture
def sample_geotiff_raster_bytes():
    import rasterio
    from rasterio.transform import from_origin

    data = np.zeros((100, 100), dtype=np.uint8)
    data[:50, :] = 1    # 50% Forest
    data[50:80, :] = 6  # 30% Croplands
    data[80:, :] = 10   # 20% Water Bodies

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
        transform=from_origin(13.4, 52.5, 10.0, 10.0),
    ) as dst:
        dst.write(data, 1)

    buf.seek(0)
    return buf.getvalue()


@pytest.fixture
def sample_sar_geotiff_bytes():
    import rasterio
    from rasterio.transform import from_origin

    data = np.stack([
        np.full((32, 32), -10.0, dtype=np.float32),
        np.full((32, 32), -15.0, dtype=np.float32),
    ])
    buf = io.BytesIO()
    with rasterio.open(
        buf,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=2,
        dtype=data.dtype,
        crs="EPSG:4326",
        transform=from_origin(13.4, 52.5, 10.0, 10.0),
    ) as dst:
        dst.write(data)

    buf.seek(0)
    return buf.getvalue()


@pytest.fixture
def mock_analyze(monkeypatch):
    async def _mock_analyze(image, question):
        return AnalyzeResponse(
            success=True,
            question=question,
            answer="This satellite scene predominantly features forest (50.0%) and croplands (30.0%).",
            model="Qwen3-VL-4B-Instruct (Mocked)",
            processing_time_seconds=0.042,
        )

    monkeypatch.setattr(model_manager, "analyze_image", _mock_analyze)


@pytest.fixture
def mock_detect(monkeypatch):
    async def _mock_detect(image, text_prompt, confidence_threshold=None):
        w, h = image.size
        detections = [
            DetectionItem(
                label="building",
                confidence=0.885,
                box=BoundingBox(x_min=30.0, y_min=45.0, x_max=120.0, y_max=160.0),
            ),
            DetectionItem(
                label="storage tank",
                confidence=0.742,
                box=BoundingBox(x_min=140.0, y_min=80.0, x_max=195.0, y_max=135.0),
            ),
        ]
        return DetectResponse(
            success=True,
            detections=detections,
            image_width=w,
            image_height=h,
            detection_count=len(detections),
            processing_time_seconds=0.035,
            coordinate_convention="pixel coordinates [x_min, y_min, x_max, y_max], origin at top-left",
        )

    monkeypatch.setattr(model_manager, "detect_objects", _mock_detect)


@pytest.fixture
def mock_detect_empty(monkeypatch):
    async def _mock_detect_empty(image, text_prompt, confidence_threshold=None):
        w, h = image.size
        return DetectResponse(
            success=True,
            detections=[],
            image_width=w,
            image_height=h,
            detection_count=0,
            processing_time_seconds=0.015,
            coordinate_convention="pixel coordinates [x_min, y_min, x_max, y_max], origin at top-left",
        )

    monkeypatch.setattr(model_manager, "detect_objects", _mock_detect_empty)


# --------------------------------------------------------------------------
# Health, Status & Capabilities
# --------------------------------------------------------------------------
def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "SatQuery API"
    assert "version" in data


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["status"] in ["healthy", "degraded", "unhealthy"]
    assert data["api"] == "healthy"
    assert "qwen" in data
    assert "grounding_dino" in data
    assert "device" in data


def test_models_status_endpoint(client):
    response = client.get("/api/v1/models/status")
    assert response.status_code == status.HTTP_200_OK
    models = response.json()["models"]
    assert models["qwen_vl"]["training_status"] in ["FINE_TUNED_LORA", "PRETRAINED_ZERO_SHOT"]
    assert models["grounding_dino"]["training_status"] == "PRETRAINED_ZERO_SHOT"
    assert models["grounding_dino"]["is_finetuned"] is False
    assert "change_detection" in models
    assert models["change_detection"]["training_status"] in ["TRAINED", "WEIGHTS_MISSING"]


def test_capabilities_endpoint(client):
    response = client.get("/api/v1/capabilities")
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["success"] is True
    assert isinstance(data["supported_modalities"], list)
    assert isinstance(data["supported_operations"], list)
    assert "coordinate_convention" in data


# --------------------------------------------------------------------------
# POST /api/v1/analyze
# --------------------------------------------------------------------------
def test_analyze_success(client, sample_png_bytes, mock_analyze):
    response = client.post(
        "/api/v1/analyze",
        files={"image": ("scene.png", sample_png_bytes, "image/png")},
        data={"question": "Describe the land cover in this satellite patch."},
    )
    assert response.status_code == status.HTTP_200_OK
    result = response.json()
    assert result["success"] is True
    assert "predominantly features" in result["answer"]


def test_analyze_missing_image(client):
    response = client.post("/api/v1/analyze", data={"question": "What is in this image?"})
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_analyze_empty_image(client):
    response = client.post(
        "/api/v1/analyze",
        files={"image": ("empty.png", b"", "image/png")},
        data={"question": "Describe terrain"},
    )
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "empty" in response.json()["error"].lower()


def test_analyze_invalid_extension(client):
    response = client.post(
        "/api/v1/analyze",
        files={"image": ("malicious.txt", b"plain text content", "text/plain")},
        data={"question": "Describe terrain"},
    )
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "unsupported" in response.json()["error"].lower()


def test_analyze_empty_question(client, sample_png_bytes):
    response = client.post(
        "/api/v1/analyze",
        files={"image": ("scene.png", sample_png_bytes, "image/png")},
        data={"question": "   "},
    )
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "question" in response.json()["detail"].lower()


def test_analyze_file_too_large(client, monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 0.001)
    response = client.post(
        "/api/v1/analyze",
        files={"image": ("large.png", b"X" * 2048, "image/png")},
        data={"question": "Describe terrain"},
    )
    assert response.status_code == status.HTTP_413_REQUEST_ENTITY_TOO_LARGE


# --------------------------------------------------------------------------
# POST /api/v1/detect
# --------------------------------------------------------------------------
def test_detect_success(client, sample_png_bytes, mock_detect):
    response = client.post(
        "/api/v1/detect",
        files={"image": ("scene.png", sample_png_bytes, "image/png")},
        data={"text_prompt": "buildings, storage tanks", "confidence_threshold": 0.3},
    )
    assert response.status_code == status.HTTP_200_OK
    result = response.json()
    assert result["detection_count"] == 2
    assert result["detections"][0]["label"] == "building"
    assert result["detections"][0]["box"]["x_min"] == 30.0


def test_detect_empty_results(client, sample_png_bytes, mock_detect_empty):
    response = client.post(
        "/api/v1/detect",
        files={"image": ("empty_scene.png", sample_png_bytes, "image/png")},
        data={"text_prompt": "ships"},
    )
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["detection_count"] == 0


def test_detect_empty_prompt(client, sample_png_bytes):
    response = client.post(
        "/api/v1/detect",
        files={"image": ("scene.png", sample_png_bytes, "image/png")},
        data={"text_prompt": "   "},
    )
    assert response.status_code == status.HTTP_400_BAD_REQUEST


def test_detect_invalid_threshold_negative(client, sample_png_bytes):
    response = client.post(
        "/api/v1/detect",
        files={"image": ("scene.png", sample_png_bytes, "image/png")},
        data={"text_prompt": "buildings", "confidence_threshold": -0.1},
    )
    assert response.status_code == status.HTTP_400_BAD_REQUEST


def test_detect_invalid_threshold_above_one(client, sample_png_bytes):
    response = client.post(
        "/api/v1/detect",
        files={"image": ("scene.png", sample_png_bytes, "image/png")},
        data={"text_prompt": "buildings", "confidence_threshold": 1.5},
    )
    assert response.status_code == status.HTTP_400_BAD_REQUEST


# --------------------------------------------------------------------------
# POST /api/v1/sar-optical/detect
# --------------------------------------------------------------------------
def test_sar_optical_detect_success(client, sample_sar_geotiff_bytes, mock_detect):
    response = client.post(
        "/api/v1/sar-optical/detect",
        files={"image": ("sentinel1_sar.tif", sample_sar_geotiff_bytes, "image/tiff")},
        data={"text_prompt": "ships", "confidence_threshold": 0.3},
    )
    assert response.status_code == status.HTTP_200_OK
    result = response.json()
    assert result["image_width"] == 32
    assert result["image_height"] == 32
    assert result["detection_count"] == 2


def test_sar_optical_detect_rejects_non_geotiff(client, sample_png_bytes):
    response = client.post(
        "/api/v1/sar-optical/detect",
        files={"image": ("scene.png", sample_png_bytes, "image/png")},
        data={"text_prompt": "ships"},
    )
    assert response.status_code == status.HTTP_400_BAD_REQUEST


# --------------------------------------------------------------------------
# POST /api/v1/analyze-and-detect
# --------------------------------------------------------------------------
def test_analyze_and_detect_success(client, sample_png_bytes, mock_analyze, mock_detect):
    response = client.post(
        "/api/v1/analyze-and-detect",
        files={"image": ("combined.png", sample_png_bytes, "image/png")},
        data={
            "question": "What land features exist here?",
            "text_prompt": "buildings, storage tanks",
            "confidence_threshold": 0.25,
        },
    )
    assert response.status_code == status.HTTP_200_OK
    result = response.json()
    assert result["success"] is True
    assert result["partial_failure"] is False
    assert result["detection"]["detection_count"] == 2


def test_analyze_and_detect_partial_failure(client, sample_png_bytes, monkeypatch, mock_detect):
    async def _failing_analyze(image, question):
        raise RuntimeError("Qwen GPU memory timeout simulation")

    monkeypatch.setattr(model_manager, "analyze_image", _failing_analyze)

    response = client.post(
        "/api/v1/analyze-and-detect",
        files={"image": ("combined.png", sample_png_bytes, "image/png")},
        data={"question": "What land features exist here?", "text_prompt": "buildings"},
    )
    assert response.status_code == status.HTTP_200_OK
    result = response.json()
    assert result["partial_failure"] is True
    assert result["analysis"] is None
    assert result["detection"] is not None
    assert "Analysis failed" in result["errors"][0]


def test_analyze_and_detect_missing_fields(client, sample_png_bytes):
    response = client.post(
        "/api/v1/analyze-and-detect",
        files={"image": ("combined.png", sample_png_bytes, "image/png")},
        data={"question": "What is here?", "text_prompt": "   "},
    )
    assert response.status_code == status.HTTP_400_BAD_REQUEST


# --------------------------------------------------------------------------
# POST /api/v1/land-cover
# --------------------------------------------------------------------------
def test_land_cover_geotiff_success(client, sample_geotiff_raster_bytes):
    response = client.post(
        "/api/v1/land-cover",
        files={"image": ("classification_mask.tif", sample_geotiff_raster_bytes, "image/tiff")},
    )
    assert response.status_code == status.HTTP_200_OK
    result = response.json()
    assert result["source_type"] == "raster_ground_truth"
    assert result["class_percentages"]["Forest"] == 50.0
    assert result["class_percentages"]["Croplands"] == 30.0
    assert result["class_percentages"]["Water Bodies"] == 20.0


def test_land_cover_rejects_non_geotiff(client, sample_png_bytes):
    response = client.post(
        "/api/v1/land-cover",
        files={"image": ("photo.png", sample_png_bytes, "image/png")},
    )
    assert response.status_code == status.HTTP_400_BAD_REQUEST


# --------------------------------------------------------------------------
# Validation & Error Schema
# --------------------------------------------------------------------------
def test_model_not_available_exception_handling(client, sample_png_bytes, monkeypatch):
    async def _mock_unavailable(image, question):
        raise ModelNotAvailableException("Qwen3-VL weights are not currently loaded.")

    monkeypatch.setattr(model_manager, "analyze_image", _mock_unavailable)
    response = client.post(
        "/api/v1/analyze",
        files={"image": ("scene.png", sample_png_bytes, "image/png")},
        data={"question": "What is here?"},
    )
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert response.json()["success"] is False


def test_out_of_memory_exception_handling(client, sample_png_bytes, monkeypatch):
    async def _mock_oom(image, question):
        raise OutOfMemoryException("GPU ran out of memory during inference.")

    monkeypatch.setattr(model_manager, "analyze_image", _mock_oom)
    response = client.post(
        "/api/v1/analyze",
        files={"image": ("scene.png", sample_png_bytes, "image/png")},
        data={"question": "What is here?"},
    )
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert "out of memory" in response.json()["error"].lower()


def test_consistent_422_schema(client):
    response = client.post("/api/v1/analyze", data={})
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    result = response.json()
    assert result["success"] is False
    assert "error" in result
    assert "detail" in result


# --------------------------------------------------------------------------
# POST /api/v1/route (Agentic Router if/elif/else tests)
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "question,expected_prompt",
    [
        ("Detect all buildings", "buildings"),
        ("Find ships", "ships"),
        ("Highlight roads", "roads"),
        ("Locate the airport", "airport"),
        ("Draw boxes around vehicles", "vehicles"),
    ],
)
def test_agentic_router_grounding_dino_cases(client, sample_png_bytes, mock_detect, question, expected_prompt):
    response = client.post(
        "/api/v1/route",
        files={"image": ("scene.png", sample_png_bytes, "image/png")},
        data={"question": question},
    )
    assert response.status_code == status.HTTP_200_OK
    result = response.json()
    assert result["success"] is True
    assert result["status"] == "completed"
    assert result["detected_intent"] == "object_detection"
    assert result["selected_model"] == "Grounding DINO Tiny"
    assert result["extracted_prompt"] == expected_prompt
    assert result["detection_count"] == 2


@pytest.mark.parametrize(
    "question",
    [
        "Summarize this image",
        "Explain the buildings",
        "Why are these roads narrow?",
        "Describe the settlement layout",
    ],
)
def test_agentic_router_qwen_unavailable_without_url(client, sample_png_bytes, monkeypatch, question):
    monkeypatch.setattr(settings, "QWEN_VLM_API_URL", None)
    response = client.post(
        "/api/v1/route",
        files={"image": ("scene.png", sample_png_bytes, "image/png")},
        data={"question": question},
    )
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    result = response.json()
    assert result["success"] is False
    assert result["status"] == "unavailable"
    assert result["detected_intent"] == "visual_reasoning"
    assert result["selected_model"] == "Qwen3-VL"
    assert "QWEN_VLM_API_URL" in result["error"]


def test_agentic_router_qwen_succeeds_when_mocked_or_connected(client, sample_png_bytes, mock_analyze):
    response = client.post(
        "/api/v1/route",
        files={"image": ("scene.png", sample_png_bytes, "image/png")},
        data={"question": "Summarize this image"},
    )
    assert response.status_code == status.HTTP_200_OK
    result = response.json()
    assert result["success"] is True
    assert result["status"] == "completed"
    assert result["detected_intent"] == "visual_reasoning"
    assert result["selected_model"] == "Qwen3-VL"
    assert "predominantly features" in result["final_answer"]


def test_agentic_router_fallback_needs_clarification(client, sample_png_bytes):
    response = client.post(
        "/api/v1/route",
        files={"image": ("scene.png", sample_png_bytes, "image/png")},
        data={"question": "hello"},
    )
    assert response.status_code == status.HTTP_200_OK
    result = response.json()
    assert result["success"] is False
    assert result["status"] == "needs_clarification"
    assert result["detected_intent"] == "unclear"
    assert result["selected_model"] is None
    assert "clarify" in result["final_answer"].lower()


# --------------------------------------------------------------------------
# POST /api/v1/change-detection & Agentic Change Detection Routing
# --------------------------------------------------------------------------
def test_change_detection_unavailable_without_weights(client, sample_png_bytes, monkeypatch):
    monkeypatch.setattr(model_manager.change_detection_service, "is_loaded", False)
    monkeypatch.setattr(model_manager.change_detection_service, "load_model", lambda: False)

    response = client.post(
        "/api/v1/change-detection",
        files={
            "before": ("before.png", sample_png_bytes, "image/png"),
            "after": ("after.png", sample_png_bytes, "image/png"),
        },
    )
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert response.json()["success"] is False


def test_agentic_router_change_detection_unavailable_without_weights(client, sample_png_bytes, monkeypatch):
    monkeypatch.setattr(model_manager.change_detection_service, "is_loaded", False)
    monkeypatch.setattr(model_manager.change_detection_service, "load_model", lambda: False)

    response = client.post(
        "/api/v1/route",
        files={
            "image": ("before.png", sample_png_bytes, "image/png"),
            "secondary_image": ("after.png", sample_png_bytes, "image/png"),
        },
        data={"question": "What changes occurred between these two images?"},
    )
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    result = response.json()
    assert result["success"] is False
    assert result["status"] == "unavailable"
    assert result["detected_intent"] == "change_detection"
    assert result["selected_model"] == "Siamese ResNet-18 Change Detector"


def test_agentic_router_change_detection_success_when_mocked(client, sample_png_bytes, monkeypatch):
    async def _mock_detect_changes(before_bytes, before_ext, after_bytes, after_ext, threshold=None, include_mask=False):
        return ChangeDetectionResponse(
            success=True,
            description="Change detected in a small area (1.2% of the image), mainly in the north-west part. 1 separate change region(s) found.",
            confidence=0.84,
            num_regions=1,
            percent_changed=1.2,
            overlay_png_base64="ZmFrZQ==",
            mask_png_base64=None,
            trace=ChangeDetectionTrace(
                model="Siamese ResNet-18 with skip-connection decoder",
                weights="change_detector.pth",
                threshold=0.7,
                tile_size=256,
                tile_stride=128,
                device="cpu",
                image_size=[256, 256],
                seconds=0.05,
            ),
            processing_time_seconds=0.06,
        )

    monkeypatch.setattr(model_manager, "detect_changes", _mock_detect_changes)
    response = client.post(
        "/api/v1/route",
        files={
            "image": ("before.png", sample_png_bytes, "image/png"),
            "secondary_image": ("after.png", sample_png_bytes, "image/png"),
        },
        data={"question": "What changes occurred between these two images?"},
    )
    assert response.status_code == status.HTTP_200_OK
    result = response.json()
    assert result["success"] is True
    assert result["status"] == "completed"
    assert result["detected_intent"] == "change_detection"
    assert result["percent_changed"] == 1.2
    assert result["overlay_png_base64"] == "ZmFrZQ=="


# --------------------------------------------------------------------------
# Optional Real-Model Integration Test
# --------------------------------------------------------------------------
@pytest.mark.integration
def test_real_model_loading_and_inference():
    img_candidates = glob.glob("ft_dataset/images/*.png")
    if not img_candidates:
        pytest.skip("No sample satellite images found in ft_dataset/images to test.")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is not available on this machine. Skipping heavy 4B real model forward pass.")

    test_image_path = img_candidates[0]
    assert os.path.exists(test_image_path)
    pil_image = Image.open(test_image_path).convert("RGB")
    manager = ModelManager()

    if not manager.dino_service.load_model():
        pytest.skip("Grounding DINO weights could not be loaded.")
    detections, w, h = manager.dino_service.detect_objects(
        pil_image, text_prompt="buildings, water, roads", box_threshold=0.25
    )
    assert isinstance(detections, list) and w > 0 and h > 0

    if not manager.qwen_service.load_model():
        pytest.skip("Qwen3-VL weights could not be loaded.")
    answer = manager.qwen_service.generate_answer(
        pil_image,
        question="Identify the verified land-cover categories and geographical characteristics visible in this satellite patch.",
    )
    assert isinstance(answer, str) and len(answer) > 0
