"""
Tests for API error handling and validation responses
"""
from fastapi import status
from backend.utils.exceptions import ModelNotAvailableException, OutOfMemoryException


def test_model_not_available_exception_handling(client, sample_png_bytes, monkeypatch):
    from backend.services.model_manager import model_manager

    async def _mock_unavailable(image, question):
        raise ModelNotAvailableException("Qwen3-VL weights are not currently loaded.")

    monkeypatch.setattr(model_manager, "analyze_image", _mock_unavailable)

    files = {"image": ("scene.png", sample_png_bytes, "image/png")}
    data = {"question": "What is here?"}

    response = client.post("/api/v1/analyze", files=files, data=data)
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE

    result = response.json()
    assert result["success"] is False
    assert "not currently loaded" in result["error"]


def test_out_of_memory_exception_handling(client, sample_png_bytes, monkeypatch):
    from backend.services.model_manager import model_manager

    async def _mock_oom(image, question):
        raise OutOfMemoryException("GPU ran out of memory during inference.")

    monkeypatch.setattr(model_manager, "analyze_image", _mock_oom)

    files = {"image": ("scene.png", sample_png_bytes, "image/png")}
    data = {"question": "What is here?"}

    response = client.post("/api/v1/analyze", files=files, data=data)
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE

    result = response.json()
    assert result["success"] is False
    assert "out of memory" in result["error"].lower()


def test_consistent_422_schema(client):
    # Request without required multipart field
    response = client.post("/api/v1/analyze", data={})
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    result = response.json()
    assert result["success"] is False
    assert "error" in result
    assert "detail" in result
