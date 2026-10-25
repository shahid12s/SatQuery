"""
Tests for POST /api/v1/analyze-and-detect
"""
from fastapi import status


def test_analyze_and_detect_success(client, sample_png_bytes, mock_analyze, mock_detect):
    files = {"image": ("combined.png", sample_png_bytes, "image/png")}
    data = {
        "question": "What land features exist here?",
        "text_prompt": "buildings, storage tanks",
        "confidence_threshold": 0.25
    }

    response = client.post("/api/v1/analyze-and-detect", files=files, data=data)
    assert response.status_code == status.HTTP_200_OK

    result = response.json()
    assert result["success"] is True
    assert result["partial_failure"] is False
    assert result["analysis"] is not None
    assert result["detection"] is not None

    assert result["analysis"]["question"] == "What land features exist here?"
    assert result["detection"]["detection_count"] == 2
    assert result["processing_time_seconds"] > 0


def test_analyze_and_detect_partial_failure(client, sample_png_bytes, monkeypatch, mock_detect):
    from backend.services.model_manager import model_manager

    # Force analyze to fail while detect succeeds
    async def _failing_analyze(image, question):
        raise RuntimeError("Qwen GPU memory timeout simulation")

    monkeypatch.setattr(model_manager, "analyze_image", _failing_analyze)

    files = {"image": ("combined.png", sample_png_bytes, "image/png")}
    data = {
        "question": "What land features exist here?",
        "text_prompt": "buildings"
    }

    response = client.post("/api/v1/analyze-and-detect", files=files, data=data)
    assert response.status_code == status.HTTP_200_OK

    result = response.json()
    assert result["success"] is True
    assert result["partial_failure"] is True
    assert result["analysis"] is None
    assert result["detection"] is not None
    assert result["errors"] is not None
    assert len(result["errors"]) == 1
    assert "Analysis failed" in result["errors"][0]


def test_analyze_and_detect_missing_fields(client, sample_png_bytes):
    files = {"image": ("combined.png", sample_png_bytes, "image/png")}
    data = {
        "question": "What is here?",
        "text_prompt": "   "  # Empty prompt
    }
    response = client.post("/api/v1/analyze-and-detect", files=files, data=data)
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "text_prompt" in response.json()["detail"].lower()
