"""
Real-Model Integration Tests (Optional / Hardware-Dependent)

NOTE: These tests run against REAL model weights and processors.
They require sufficient memory (GPU recommended, or substantial CPU RAM)
and internet access or pre-downloaded weights in outputs/ or Hugging Face cache.

Run explicitly with:
    pytest backend/tests/test_real_models_integration.py -m integration
"""
import os
import glob
import pytest
from PIL import Image
import torch

from backend.services.model_manager import ModelManager


@pytest.mark.integration
def test_real_model_loading_and_inference():
    """
    Attempts to load real model weights if available on this machine.
    Uses an authentic satellite PNG from ft_dataset/images.
    """
    # 1. Discover a sample satellite image
    img_candidates = glob.glob("ft_dataset/images/*.png")
    if not img_candidates:
        pytest.skip("No sample satellite images found in ft_dataset/images to test.")

    test_image_path = img_candidates[0]
    assert os.path.exists(test_image_path)
    pil_image = Image.open(test_image_path).convert("RGB")

    manager = ModelManager()

    # Check if GPU is present or if user specified running heavy real models
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is not available on this machine. Skipping heavy 4B real model forward pass.")

    # 2. Test Grounding DINO Real Loading and Inference
    dino_loaded = manager.dino_service.load_model()
    if not dino_loaded:
        pytest.skip("Grounding DINO weights could not be loaded on this environment.")

    detections, w, h = manager.dino_service.detect_objects(
        pil_image,
        text_prompt="buildings, water, roads",
        box_threshold=0.25
    )
    assert isinstance(detections, list)
    assert w > 0 and h > 0
    print(f"\n[Real Grounding DINO] Found {len(detections)} authentic detections on {test_image_path}.")

    # 3. Test Qwen3-VL Real Loading and Inference
    qwen_loaded = manager.qwen_service.load_model()
    if not qwen_loaded:
        pytest.skip("Qwen3-VL weights could not be loaded on this environment.")

    answer = manager.qwen_service.generate_answer(
        pil_image,
        question="Identify the verified land-cover categories and geographical characteristics visible in this satellite patch."
    )
    assert isinstance(answer, str) and len(answer) > 0
    print(f"\n[Real Qwen3-VL Answer]:\n{answer}")
