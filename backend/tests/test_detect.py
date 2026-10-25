"""
Tests for POST /api/v1/detect
"""
from fastapi import status


def test_detect_success(client, sample_png_bytes, mock_detect):
    files = {"image": ("scene.png", sample_png_bytes, "image/png")}
    data = {
        "text_prompt": "buildings, storage tanks",
        "confidence_threshold": 0.3
    }

    response = client.post("/api/v1/detect", files=files, data=data)
    assert response.status_code == status.HTTP_200_OK

    result = response.json()
    assert result["success"] is True
    assert result["detection_count"] == 2
    assert len(result["detections"]) == 2
    assert result["image_width"] == 256
    assert result["image_height"] == 256
    assert "coordinate_convention" in result

    first_det = result["detections"][0]
    assert first_det["label"] == "building"
    assert first_det["confidence"] > 0
    assert first_det["box"]["x_min"] == 30.0
    assert first_det["box"]["y_min"] == 45.0


def test_detect_empty_results(client, sample_png_bytes, mock_detect_empty):
    files = {"image": ("empty_scene.png", sample_png_bytes, "image/png")}
    data = {"text_prompt": "ships"}

    response = client.post("/api/v1/detect", files=files, data=data)
    assert response.status_code == status.HTTP_200_OK

    result = response.json()
    assert result["success"] is True
    assert result["detection_count"] == 0
    assert result["detections"] == []


def test_detect_empty_prompt(client, sample_png_bytes):
    files = {"image": ("scene.png", sample_png_bytes, "image/png")}
    data = {"text_prompt": "   "}
    response = client.post("/api/v1/detect", files=files, data=data)
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "text_prompt" in response.json()["detail"].lower()


def test_detect_invalid_threshold_negative(client, sample_png_bytes):
    files = {"image": ("scene.png", sample_png_bytes, "image/png")}
    data = {
        "text_prompt": "buildings",
        "confidence_threshold": -0.1
    }
    response = client.post("/api/v1/detect", files=files, data=data)
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "threshold" in response.json()["detail"].lower()


def test_detect_invalid_threshold_above_one(client, sample_png_bytes):
    files = {"image": ("scene.png", sample_png_bytes, "image/png")}
    data = {
        "text_prompt": "buildings",
        "confidence_threshold": 1.5
    }
    response = client.post("/api/v1/detect", files=files, data=data)
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "threshold" in response.json()["detail"].lower()
