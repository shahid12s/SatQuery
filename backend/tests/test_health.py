"""
Tests for root, health, model status, and capabilities endpoints
"""
from fastapi import status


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
    assert "status" in data["qwen"]
    assert "status" in data["grounding_dino"]


def test_models_status_endpoint(client):
    response = client.get("/api/v1/models/status")
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["success"] is True
    assert "models" in data
    models = data["models"]
    
    assert "qwen_vl" in models
    assert "grounding_dino" in models
    
    qwen = models["qwen_vl"]
    assert qwen["training_status"] in ["FINE_TUNED_LORA", "PRETRAINED_ZERO_SHOT"]
    assert isinstance(qwen["supported_operations"], list)
    
    dino = models["grounding_dino"]
    assert dino["training_status"] == "PRETRAINED_ZERO_SHOT"
    assert dino["is_finetuned"] is False
    assert "bounding_box_localization" in dino["supported_operations"]


def test_capabilities_endpoint(client):
    response = client.get("/api/v1/capabilities")
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["success"] is True
    assert isinstance(data["supported_modalities"], list)
    assert isinstance(data["supported_operations"], list)
    assert "coordinate_convention" in data
    assert "limitations" in data
