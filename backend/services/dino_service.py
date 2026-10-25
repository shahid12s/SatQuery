"""
Grounding DINO Object Detection & Localization Service
"""
import os
import gc
import logging
from typing import List, Tuple, Optional
from PIL import Image
import torch

from backend.core.config import settings
from backend.schemas.common import DetectionItem, BoundingBox
from backend.utils.exceptions import ModelNotAvailableException, ModelInferenceException, OutOfMemoryException

logger = logging.getLogger(__name__)


class GroundingDinoService:
    """
    Manages loading and object localization for Grounding DINO Tiny.
    Status is certified PRETRAINED_ZERO_SHOT.
    """
    def __init__(self, device: torch.device):
        self.device = device
        self.model = None
        self.processor = None
        self.is_loaded = False
        self.is_finetuned = False
        self.initialization_error: Optional[str] = None
        self.model_identifier = settings.DINO_MODEL_ID

    def load_model(self) -> bool:
        """
        Loads Grounding DINO processor and model weights.
        Checks local artifact directory first, falls back to Hugging Face model id.
        """
        if self.is_loaded:
            return True

        local_path = settings.DINO_MODEL_PATH
        load_source = local_path if os.path.exists(local_path) and os.listdir(local_path) else self.model_identifier

        logger.info(f"Loading Grounding DINO from '{load_source}' on device: {self.device}")
        try:
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

            self.processor = AutoProcessor.from_pretrained(load_source)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(load_source).to(self.device)
            self.model.eval()

            self.is_loaded = True
            self.is_finetuned = False  # Certified zero-shot per project safety audit
            self.initialization_error = None
            return True

        except Exception as e:
            err_msg = f"Failed to initialize Grounding DINO: {str(e)}"
            logger.error(err_msg, exc_info=True)
            self.initialization_error = err_msg
            self.is_loaded = False
            return False

    def detect_objects(
        self,
        image: Image.Image,
        text_prompt: str,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None
    ) -> Tuple[List[DetectionItem], int, int]:
        """
        Executes text-conditioned zero-shot object localization on the input image.
        Returns detected objects, image width, and image height.
        """
        if not self.is_loaded or self.model is None or self.processor is None:
            raise ModelNotAvailableException(
                "Grounding DINO model is not loaded. Check model status endpoint."
            )

        b_thresh = box_threshold if box_threshold is not None else settings.DINO_DEFAULT_BOX_THRESHOLD
        t_thresh = text_threshold if text_threshold is not None else settings.DINO_DEFAULT_TEXT_THRESHOLD

        w, h = image.size

        # Parse text prompt: split comma-separated items or use single prompt
        prompt_str = text_prompt.strip()
        if "," in prompt_str:
            prompts = [p.strip() for p in prompt_str.split(",") if p.strip()]
        else:
            prompts = [prompt_str]

        if not prompts:
            return [], w, h

        try:
            # Query text format expected by Grounding DINO processor: list of prompt strings
            query_text = [prompts]
            inputs = self.processor(images=image, text=query_text, return_tensors="pt").to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)

            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=b_thresh,
                text_threshold=t_thresh,
                target_sizes=[(h, w)]
            )[0]

            detections: List[DetectionItem] = []
            boxes = results.get("boxes", torch.tensor([])).cpu().tolist()
            scores = results.get("scores", torch.tensor([])).cpu().tolist()
            text_labels = results.get("text_labels", [])

            for b, s, l in zip(boxes, scores, text_labels):
                clean_lbl = l.replace("[SEP]", "").replace(".", "").strip()
                # Ensure box coordinates are bounded within image dimensions
                x1 = max(0.0, min(float(w), round(float(b[0]), 1)))
                y1 = max(0.0, min(float(h), round(float(b[1]), 1)))
                x2 = max(0.0, min(float(w), round(float(b[2]), 1)))
                y2 = max(0.0, min(float(h), round(float(b[3]), 1)))

                detections.append(
                    DetectionItem(
                        label=clean_lbl,
                        confidence=round(float(s), 4),
                        box=BoundingBox(
                            x_min=x1,
                            y_min=y1,
                            x_max=x2,
                            y_max=y2
                        )
                    )
                )

            return detections, w, h

        except torch.cuda.OutOfMemoryError as e:
            logger.error("CUDA Out of Memory during Grounding DINO inference", exc_info=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            raise OutOfMemoryException("GPU ran out of memory during Grounding DINO object detection.")
        except Exception as e:
            logger.error(f"Inference error in GroundingDinoService: {str(e)}", exc_info=True)
            raise ModelInferenceException(f"Grounding DINO detection failure: {str(e)}")
