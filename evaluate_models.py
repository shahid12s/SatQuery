"""
SatQuery: Comprehensive Evaluation Pipeline
Compares Pretrained Baseline vs Fine-Tuned Models on Held-Out Validation Data
Author: SatQuery Research & Engineering Team
"""

import os
import json
import argparse
import torch
from PIL import Image

def evaluate_qwen_comparison(
    val_annotation_file="ft_dataset/qwen_val_annotations.json",
    image_root_dir="ft_dataset",
    adapter_dir="outputs/qwen_lora_adapter",
    base_model_id="Qwen/Qwen3-VL-4B-Instruct",
    num_samples=5,
    output_eval_file=None,
    device_name=None
):
    """
    Evaluates both Pretrained Baseline Qwen3-VL and LoRA Fine-Tuned Qwen3-VL on the exact same
    held-out validation images and questions.
    """
    device = torch.device(device_name if device_name else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"\n=======================================================")
    print(f"[*] Running Qwen3-VL Baseline vs. Fine-Tuned Evaluation")
    print(f"[*] Device: {device}")
    print(f"=======================================================")

    if not os.path.exists(val_annotation_file):
        raise FileNotFoundError(f"Validation file not found: {val_annotation_file}")

    with open(val_annotation_file, 'r', encoding='utf-8') as f:
        val_entries = json.load(f)

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from peft import PeftModel
    from qwen_vl_utils import process_vision_info

    print(f"[*] Loading AutoProcessor for {base_model_id}...")
    processor = AutoProcessor.from_pretrained(base_model_id)

    # 1. Load Pretrained Baseline
    print(f"\n[*] Loading Base Model ({base_model_id}) for baseline evaluation...")
    is_cuda = (device.type == "cuda")
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16 if is_cuda else torch.float32,
        device_map="auto" if is_cuda else None
    )
    if not is_cuda:
        base_model.to(device)

    base_model.eval()

    def generate_response(model, img_path, question):
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": img_path},
                {"type": "text", "text": question}
            ]
        }]
        text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        img_in, vid_in = process_vision_info(messages)
        inputs = processor(text=[text_prompt], images=img_in, videos=vid_in, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=150)
        new_ids = out_ids[:, inputs.input_ids.shape[1]:]
        return processor.batch_decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    eval_samples = val_entries[:num_samples]
    comparison_results = []

    print(f"\n[*] Generating baseline predictions on {len(eval_samples)} held-out validation patches...")
    baseline_responses = []
    for entry in eval_samples:
        img_path = os.path.join(image_root_dir, entry["image"])
        query = entry["conversations"][0]["content"].replace("<image>\n", "").strip()
        resp = generate_response(base_model, img_path, query)
        baseline_responses.append(resp)

    # 2. Evaluate LoRA Fine-Tuned Model (if adapter exists)
    finetuned_responses = []
    if os.path.exists(adapter_dir):
        print(f"\n[*] Loading LoRA Adapter from {adapter_dir}...")
        ft_model = PeftModel.from_pretrained(base_model, adapter_dir)
        ft_model.eval()
        for entry in eval_samples:
            img_path = os.path.join(image_root_dir, entry["image"])
            query = entry["conversations"][0]["content"].replace("<image>\n", "").strip()
            resp = generate_response(ft_model, img_path, query)
            finetuned_responses.append(resp)
    else:
        print(f"[!] Notice: LoRA adapter directory '{adapter_dir}' not found. Reporting baseline only.")
        finetuned_responses = [None] * len(eval_samples)

    # 3. Side-by-Side Comparison Output
    print("\n" + "=" * 95)
    print("                    SIDE-BY-SIDE EVALUATION ON HELD-OUT SCENES                           ")
    print("=" * 95)

    for idx, (entry, b_resp, ft_resp) in enumerate(zip(eval_samples, baseline_responses, finetuned_responses)):
        ref = entry["conversations"][1]["content"].strip()
        print(f"\n[Sample {idx+1}] Patch: {entry['id']} | Scene: {entry['scene']} ({entry['season']})")
        print(f"Verified Ground Truth Classes: {entry.get('ground_truth_classes', {})}")
        print(f"\n  --- [BASELINE PRETRAINED] ---")
        print(f"  {b_resp}")
        print(f"\n  --- [FINE-TUNED LORA] ---")
        print(f"  {ft_resp if ft_resp else 'N/A (Adapter Not Found)'}")
        print(f"\n  --- [GROUND-TRUTH REFERENCE] ---")
        print(f"  {ref}")
        print("-" * 95)

        comparison_results.append({
            "id": entry["id"],
            "scene": entry["scene"],
            "season": entry["season"],
            "ground_truth_classes": entry.get("ground_truth_classes", {}),
            "reference_answer": ref,
            "baseline_prediction": b_resp,
            "finetuned_prediction": ft_resp
        })

    if output_eval_file:
        os.makedirs(os.path.dirname(os.path.abspath(output_eval_file)), exist_ok=True)
        with open(output_eval_file, "w", encoding="utf-8") as f:
            json.dump(comparison_results, f, indent=2)
        print(f"\n[SUCCESS] Evaluation results saved to: {output_eval_file}")

    return comparison_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Pretrained vs Fine-Tuned Qwen3-VL")
    parser.add_argument("--val_file", type=str, default="ft_dataset/qwen_val_annotations.json")
    parser.add_argument("--image_dir", type=str, default="ft_dataset")
    parser.add_argument("--adapter_dir", type=str, default="outputs/qwen_lora_adapter")
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--output_file", type=str, default="outputs/evaluation_comparison.json")
    args = parser.parse_args()

    evaluate_qwen_comparison(
        val_annotation_file=args.val_file,
        image_root_dir=args.image_dir,
        adapter_dir=args.adapter_dir,
        num_samples=args.num_samples,
        output_eval_file=args.output_file
    )
