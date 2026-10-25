"""
Tests for POST /api/v1/analyze
"""
import io
from fastapi import status


def test_analyze_success(client, sample_png_bytes, mock_analyze):
    files = {"image": ("scene.png", sample_png_bytes, "image/png")}
    data = {"question": "Describe the land cover in this satellite patch."}

    response = client.post("/api/v1/analyze", files=files, data=data)
    assert response.status_code == status.HTTP_200_OK

    result = response.json()
    assert result["success"] is True
    assert result["question"] == "Describe the land cover in this satellite patch."
    assert "predominantly features" in result["answer"]
    assert "model" in result
    assert result["processing_time_seconds"] > 0


def test_analyze_missing_image(client):
    data = {"question": "What is in this image?"}
    response = client.post("/api/v1/analyze", data=data)
    # FastAPI returns 422 for missing required multipart form fields
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_analyze_empty_image(client):
    files = {"image": ("empty.png", b"", "image/png")}
    data = {"question": "Describe terrain"}
    response = client.post("/api/v1/analyze", files=files, data=data)
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "empty" in response.json()["error"].lower()


def test_analyze_invalid_extension(client):
    files = {"image": ("malicious.txt", b"plain text content", "text/plain")}
    data = {"question": "Describe terrain"}
    response = client.post("/api/v1/analyze", files=files, data=data)
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "unsupported" in response.json()["error"].lower()


def test_analyze_empty_question(client, sample_png_bytes):
    files = {"image": ("scene.png", sample_png_bytes, "image/png")}
    data = {"question": "   "}
    response = client.post("/api/v1/analyze", files=files, data=data)
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "question" in response.json()["detail"].lower()


def test_analyze_file_too_large(client, monkeypatch):
    from backend.core.config import settings
    # Temporarily set max upload to 1KB to test size limits without generating 25MB
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 0.001)

    large_bytes = b"X" * 2048
    files = {"image": ("large.png", large_bytes, "image/png")}
    data = {"question": "Describe terrain"}
    response = client.post("/api/v1/analyze", files=files, data=data)
    assert response.status_code == status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
