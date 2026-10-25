"""
Qwen3-VL VQA Inference Service
"""
import os
import gc
import logging
from typing import Optional
from PIL import Image
import torch

from backend.core.config import settings
from backend.utils.exceptions import ModelNotAvailableException, ModelInferenceException, OutOfMemoryException

logger = logging.getLogger(__name__)


class QwenService:
    """
    Manages loading and visual question answering for Qwen3-VL-4B-Instruct,
    supporting both base model and PEFT-LoRA adapter.
    """
    def __init__(self, device: torch.device):
        self.device = device
        self.model = None
        self.processor = None
        self.is_loaded = False
        self.is_finetuned = False
        self.initialization_error: Optional[str] = None
        self.model_identifier = settings.QWEN_BASE_MODEL_ID

    def load_model(self) -> bool:
        """
        Loads processor and model weights (base + optional LoRA adapter).
        Does NOT run fine-tuning.
        """
        if self.is_loaded:
            return True

        logger.info(f"Loading Qwen3-VL processor and model: {self.model_identifier} on device: {self.device}")
        try:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
            from peft import PeftModel

            # 1. Load Processor
            self.processor = AutoProcessor.from_pretrained(self.model_identifier)

            # 2. Load Base Model
            is_cuda = (self.device.type == "cuda")
            model_kwargs = {
                "torch_dtype": torch.float16 if is_cuda else torch.float32,
                "device_map": "auto" if is_cuda else None
            }
            base_model = Qwen3VLForConditionalGeneration.from_pretrained(
                self.model_identifier,
                **model_kwargs
            )
            if not is_cuda:
                base_model.to(self.device)

            # 3. Check for trained LoRA adapter
            adapter_path = settings.QWEN_ADAPTER_PATH
            has_adapter = False
            if os.path.exists(adapter_path):
                # Verify that adapter directory contains actual weights or config
                adapter_files = os.listdir(adapter_path)
                if any(f.endswith((".safetensors", ".bin", ".json")) for f in adapter_files):
                    has_adapter = True

            if has_adapter:
                logger.info(f"Loading verified LoRA fine-tuning adapter from: {adapter_path}")
                self.model = PeftModel.from_pretrained(base_model, adapter_path)
                self.is_finetuned = True
            else:
                logger.info(f"No LoRA adapter found in {adapter_path}. Operating in pretrained zero-shot mode.")
                self.model = base_model
                self.is_finetuned = False

            self.model.eval()
            self.is_loaded = True
            self.initialization_error = None
            return True

        except Exception as e:
            err_msg = f"Failed to initialize Qwen3-VL: {str(e)}"
            logger.error(err_msg, exc_info=True)
            self.initialization_error = err_msg
            self.is_loaded = False
            return False

    def generate_answer(self, image: Image.Image, question: str) -> str:
        """
        Runs visual question answering using Qwen3-VL prompt template.
        """
        if not self.is_loaded or self.model is None or self.processor is None:
            raise ModelNotAvailableException(
                "Qwen3-VL model is not loaded. Check model status endpoint."
            )

        try:
            from qwen_vl_utils import process_vision_info

            # Build standard conversation payload matching training format
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question.strip()}
                ]
            }]

            text_prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs, *_ = process_vision_info(messages)

            inputs = self.processor(
                text=[text_prompt],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=settings.QWEN_MAX_NEW_TOKENS
                )

            # Strip prompt tokens and decode assistant response
            generated_ids_trimmed = generated_ids[:, inputs.input_ids.shape[1]:]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0].strip()

            return output_text

        except torch.cuda.OutOfMemoryError as e:
            logger.error("CUDA Out of Memory during Qwen inference", exc_info=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            raise OutOfMemoryException("GPU ran out of memory during Qwen visual inference.")
        except Exception as e:
            logger.error(f"Inference error in QwenService: {str(e)}", exc_info=True)
            raise ModelInferenceException(f"Qwen VQA inference failure: {str(e)}")
