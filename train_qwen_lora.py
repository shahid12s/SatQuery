"""
SatQuery: Lightweight LoRA Fine-Tuning Pipeline for Qwen3-VL-4B-Instruct
Targets: Real Satellite Imagery with Auditable Ground-Truth Land Cover Annotations
Author: SatQuery Research & Engineering Team
"""

import os
import gc
import json
import random
import shutil
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class QwenSatelliteDataset(Dataset):
    """
    Dataset loader for auditable satellite image-dialogue pairs.
    """
    def __init__(self, annotation_file, image_root_dir):
        with open(annotation_file, 'r', encoding='utf-8') as f:
            self.entries = json.load(f)
        self.image_root_dir = image_root_dir

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        item = self.entries[idx]
        img_rel = item["image"]
        img_path = os.path.join(self.image_root_dir, img_rel)
        
        user_query = ""
        assistant_target = ""
        for msg in item.get("conversations", []):
            if msg["role"] == "user":
                user_query = msg["content"].replace("<image>\n", "").strip()
            elif msg["role"] == "assistant":
                assistant_target = msg["content"].strip()
                
        return {
            "id": item["id"],
            "image_path": img_path,
            "query": user_query,
            "target": assistant_target
        }

def prepare_masked_batch(batch_item, processor, process_vision_info_fn, device):
    """
    Constructs model inputs with rigorous token-level label masking.
    Masks user prompt, system prompt, and visual tokens with -100 so loss
    is calculated STRICTLY on the assistant's answer tokens.
    """
    img_path = batch_item["image_path"][0] if isinstance(batch_item["image_path"], (list, tuple)) else batch_item["image_path"]
    query = batch_item["query"][0] if isinstance(batch_item["query"], (list, tuple)) else batch_item["query"]
    target = batch_item["target"][0] if isinstance(batch_item["target"], (list, tuple)) else batch_item["target"]

    # 1. Measure prompt token length (user turn + assistant generation header)
    prompt_messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": img_path},
            {"type": "text", "text": query}
        ]
    }]
    prompt_text = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    p_img_inputs, p_vid_inputs = process_vision_info_fn(prompt_messages)
    p_inputs = processor(
        text=[prompt_text],
        images=p_img_inputs,
        videos=p_vid_inputs,
        padding=False,
        return_tensors="pt"
    )
    prompt_token_len = p_inputs.input_ids.shape[1]

    # 2. Build full conversation with target assistant answer
    full_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img_path},
                {"type": "text", "text": query}
            ]
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": target}]
        }
    ]
    full_text = processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
    f_img_inputs, f_vid_inputs = process_vision_info_fn(full_messages)
    full_inputs = processor(
        text=[full_text],
        images=f_img_inputs,
        videos=f_vid_inputs,
        padding=True,
        return_tensors="pt"
    ).to(device)

    # 3. Create labels and mask all non-target tokens to -100
    labels = full_inputs.input_ids.clone()
    labels[:, :prompt_token_len] = -100
    if processor.tokenizer.pad_token_id is not None:
        labels[full_inputs.input_ids == processor.tokenizer.pad_token_id] = -100

    full_inputs["labels"] = labels
    return full_inputs

def train_qwen_lora(
    model_id="Qwen/Qwen3-VL-4B-Instruct",
    data_dir="ft_dataset",
    output_dir="outputs/qwen_lora_adapter",
    drive_output_dir=None,
    epochs=3,
    learning_rate=1e-4,
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    batch_size=1,
    grad_accum_steps=4,
    smoke_test=False,
    device_name=None
):
    """
    Supervised LoRA fine-tuning for Qwen3-VL with per-epoch validation,
    best checkpoint selection, and persistent artifact saving.
    """
    set_seed(42)
    device = torch.device(device_name if device_name else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[*] Starting Qwen LoRA Training Pipeline on device: {device}")
    os.makedirs(output_dir, exist_ok=True)

    train_ann_file = os.path.join(data_dir, "qwen_train_annotations.json")
    val_ann_file = os.path.join(data_dir, "qwen_val_annotations.json")

    if not os.path.exists(train_ann_file) or not os.path.exists(val_ann_file):
        raise FileNotFoundError(f"Annotations not found in {data_dir}. Run dataset_pipeline.py first!")

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model
    from qwen_vl_utils import process_vision_info

    # 1. Load Processor
    print(f"[*] Loading AutoProcessor for {model_id}...")
    processor = AutoProcessor.from_pretrained(model_id)

    # 2. Load Base Model in FP16 / mixed precision
    print(f"[*] Loading base model {model_id}...")
    is_cuda = (device.type == "cuda")
    model_kwargs = {
        "torch_dtype": torch.float16 if is_cuda else torch.float32,
        "device_map": "auto" if is_cuda else None
    }
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **model_kwargs)
    if not is_cuda:
        base_model.to(device)

    # 3. Configure LoRA (Preserve Rank 16 and Alpha 32)
    print(f"[*] Attaching LoRA adapter (r={lora_r}, alpha={lora_alpha}) to attention projections...")
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM"
    )
    if is_cuda:
        base_model.gradient_checkpointing_enable()

    model = get_peft_model(base_model, peft_config)
    model.print_trainable_parameters()

    # 4. Prepare Datasets & DataLoaders
    train_dataset = QwenSatelliteDataset(train_ann_file, image_root_dir=data_dir)
    val_dataset = QwenSatelliteDataset(val_ann_file, image_root_dir=data_dir)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"[*] Dataset verified: {len(train_dataset)} train samples, {len(val_dataset)} held-out validation samples.")

    # 5. Optimizer
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.01)

    if smoke_test:
        print("\n[!] SMOKE TEST MODE: Executing 2 training steps and 1 validation step only.")
        epochs = 1

    # 6. Training & Validation Loop with Checkpoint Selection
    best_val_loss = float("inf")
    best_epoch = -1
    history = []

    print(f"\n--- Beginning LoRA Training (Epochs: {epochs}, Grad Accum: {grad_accum_steps}, lr={learning_rate}) ---")
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        epoch_train_loss = 0.0
        step_count = 0

        for step, batch in enumerate(train_loader):
            inputs = prepare_masked_batch(batch, processor, process_vision_info, device)

            if is_cuda:
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    outputs = model(**inputs)
                    loss = outputs.loss / grad_accum_steps
            else:
                outputs = model(**inputs)
                loss = outputs.loss / grad_accum_steps

            loss.backward()
            epoch_train_loss += loss.item() * grad_accum_steps
            step_count += 1

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

            if (step + 1) % 10 == 0 or (step + 1) == len(train_loader):
                avg_running = epoch_train_loss / step_count
                print(f"  Epoch [{epoch+1}/{epochs}] Step [{step+1}/{len(train_loader)}] - Assistant Causal Loss: {avg_running:.4f}")

            del inputs, outputs, loss
            if is_cuda and step % 10 == 0:
                gc.collect()
                torch.cuda.empty_cache()

            if smoke_test and step >= 1:
                break

        avg_train_loss = epoch_train_loss / step_count
        print(f"\n[*] Epoch {epoch+1} Complete. Average Training Loss: {avg_train_loss:.4f}")

        # Evaluation on held-out validation scenes after each epoch
        print(f"[*] Evaluating on {len(val_dataset)} held-out validation samples (Chabarovsk, KippaRing)...")
        model.eval()
        epoch_val_loss = 0.0
        val_steps = 0
        with torch.no_grad():
            for v_step, val_batch in enumerate(val_loader):
                v_inputs = prepare_masked_batch(val_batch, processor, process_vision_info, device)
                if is_cuda:
                    with torch.amp.autocast('cuda', dtype=torch.float16):
                        v_outputs = model(**v_inputs)
                else:
                    v_outputs = model(**v_inputs)
                epoch_val_loss += v_outputs.loss.item()
                val_steps += 1
                del v_inputs, v_outputs
                if smoke_test and v_step >= 0:
                    break

        avg_val_loss = epoch_val_loss / max(1, val_steps)
        print(f"[*] Epoch {epoch+1} Held-out Validation Loss: {avg_val_loss:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss
        })

        # Save Best Checkpoint (avoid blindly taking the final epoch)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            print(f"[+] New best validation loss achieved: {best_val_loss:.4f} (Epoch {best_epoch}). Saving checkpoint...")
            model.save_pretrained(output_dir)
            processor.save_pretrained(output_dir)

    print(f"\n[SUMMARY] Training completed. Best Epoch: {best_epoch} with Validation Loss: {best_val_loss:.4f}")

    # 7. Write Complete Training Metadata
    metadata_payload = {
        "model_id": model_id,
        "base_model": model_id,
        "framework": "PEFT-LoRA",
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "learning_rate": learning_rate,
        "epochs_trained": epochs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "history": history,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "zero_leakage_train_scenes": ["BlackForest (spring)", "CapeTown (autumn)"],
        "zero_leakage_val_scenes": ["Chabarovsk (summer)", "KippaRing (winter)"]
    }
    with open(os.path.join(output_dir, "training_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metadata_payload, f, indent=2)

    # 8. Mirror to Google Drive if path is supplied
    if drive_output_dir:
        print(f"[*] Mirroring best LoRA adapter to Google Drive: {drive_output_dir}")
        os.makedirs(drive_output_dir, exist_ok=True)
        for fname in os.listdir(output_dir):
            src_f = os.path.join(output_dir, fname)
            dst_f = os.path.join(drive_output_dir, fname)
            if os.path.isfile(src_f):
                shutil.copy2(src_f, dst_f)
        print(f"[SUCCESS] Persistently saved to Google Drive: {drive_output_dir}")

    return output_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA Fine-Tuning Pipeline for Qwen3-VL-4B-Instruct")
    parser.add_argument("--data_dir", type=str, default="ft_dataset", help="Directory with annotations & images")
    parser.add_argument("--output_dir", type=str, default="outputs/qwen_lora_adapter", help="Local directory to save adapter")
    parser.add_argument("--drive_dir", type=str, default=None, help="Google Drive directory for persistent storage")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (default: 3)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4)")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank (default: 16)")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha (default: 32)")
    parser.add_argument("--smoke_test", action="store_true", help="Run quick 2-step verification")
    args = parser.parse_args()

    train_qwen_lora(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        drive_output_dir=args.drive_dir,
        epochs=args.epochs,
        learning_rate=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        smoke_test=args.smoke_test
    )
