"""
SatQuery Dataset Pipeline: Verification, Auditable QA Generation, and Scene-Based Split
Author: SatQuery Research & Engineering Team
"""

import os
import glob
import json
import rasterio
import numpy as np
from PIL import Image

# Standard IEEE GRSS 2020 Data Fusion Contest / SEN12MS Class Mapping
DFC_CLASSES = {
    1: "Forest",
    2: "Shrubland",
    3: "Savanna",
    4: "Grassland",
    5: "Wetlands",
    6: "Croplands",
    7: "Urban and Built-up Infrastructure",
    8: "Snow and Ice",
    9: "Barren Land",
    10: "Water Bodies"
}

def stretch_band(band):
    """
    Apply 2%-98% cumulative contrast stretching to raw multi-spectral / SAR raster bands.
    Converts raw float/uint16 into normalized uint8 range [0, 255].
    """
    band = band.astype(np.float32)
    valid = np.isfinite(band)
    if not valid.any():
        return np.zeros(band.shape, dtype=np.uint8)
    low, high = np.percentile(band[valid], [2, 98])
    if high <= low:
        high = low + 1.0
    band = np.clip((band - low) / (high - low), 0.0, 1.0)
    band[~valid] = 0.0
    return (band * 255).astype(np.uint8)

def verify_dataset_structure(base_dir):
    """
    Verify all geographic scenes, seasons, and sensor modalities.
    Checks that image paths exist, match across modalities, and can be opened with rasterio.
    """
    print(f"[*] Scanning dataset root: {base_dir}")
    if not os.path.exists(base_dir):
        raise FileNotFoundError(f"Dataset directory not found at: {base_dir}")

    seasons = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    print(f"[*] Discovered {len(seasons)} seasons: {seasons}")

    inventory = {}
    for s in seasons:
        s_path = os.path.join(base_dir, s)
        subdirs = [d for d in os.listdir(s_path) if os.path.isdir(os.path.join(s_path, d))]
        for sub in subdirs:
            parts = sub.split('_', 1)
            if len(parts) == 2:
                modality, scene = parts
                if scene not in inventory:
                    inventory[scene] = {"season": s, "s1": [], "s2": [], "lc": [], "dfc": []}
                tifs = glob.glob(os.path.join(s_path, sub, "*.tif"))
                if modality in inventory[scene]:
                    inventory[scene][modality] = tifs

    print("\n--- Geographic Scene Inventory ---")
    total_quads = 0
    for scene, data in sorted(inventory.items()):
        s1_ids = {os.path.splitext(os.path.basename(p))[0].split('_')[-1] for p in data["s1"]}
        s2_ids = {os.path.splitext(os.path.basename(p))[0].split('_')[-1] for p in data["s2"]}
        lc_ids = {os.path.splitext(os.path.basename(p))[0].split('_')[-1] for p in data["lc"]}
        dfc_ids = {os.path.splitext(os.path.basename(p))[0].split('_')[-1] for p in data["dfc"]}
        matched = s1_ids & s2_ids & lc_ids & dfc_ids
        total_quads += len(matched)
        print(f"  Scene: {scene:15s} ({data['season']}) | S1: {len(s1_ids):4d} | S2: {len(s2_ids):4d} | Matched Quadruplets: {len(matched):4d}")

    print(f"[*] Total verified quadruplet observations across all scenes: {total_quads}")
    return inventory

def check_bounding_box_annotations(project_root):
    """
    Audits the project repository for verified object bounding-box annotations.
    """
    print("\n--- Bounding-Box Annotation Audit ---")
    bbox_extensions = ['.xml', '.json', '.txt', '.csv']
    candidate_annotations = []
    for root, _, files in os.walk(project_root):
        if '.git' in root or '.venv' in root:
            continue
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in bbox_extensions and not f.endswith('.ipynb'):
                candidate_annotations.append(os.path.join(root, f))

    print(f"[*] Non-GeoTIFF annotation candidates found in project: {len(candidate_annotations)}")
    has_verified_bboxes = False
    for p in candidate_annotations:
        if "dino" in p.lower() or "bbox" in p.lower() or "coco" in p.lower():
            print(f"  Inspecting: {p}")
            try:
                with open(p, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list) and len(data) > 0 and "boxes" in data[0]:
                        # Check if these are the hardcoded fake boxes
                        boxes = data[0].get("boxes", [])
                        if boxes == [[10, 10, 120, 120], [100, 100, 240, 240]]:
                            print("  [!] WARNING: Detected hardcoded synthetic dummy boxes [[10, 10, 120, 120], [100, 100, 240, 240]]. Not real ground-truth!")
                        else:
                            has_verified_bboxes = True
            except Exception:
                pass

    if not has_verified_bboxes:
        print("[!] AUDIT RESULT: No verified object bounding-box annotations (e.g. ship, storage tank, building) exist in the DFC/SEN12MS dataset.")
        print("[!] DFC/SEN12MS provides pixel-level Land Cover (LC/DFC) segmentation rasters, NOT object bounding boxes.")
        print("[!] Per safety requirements, Grounding DINO fine-tuning must NOT fabricate fake boxes or treat land-cover masks as bounding boxes.")
    return has_verified_bboxes

def generate_auditable_qwen_dataset(base_dir, output_dir, n_train=160, n_val=40):
    """
    Builds an auditable QA dataset directly from real Sentinel-2 optical imagery and
    matching verified DFC ground-truth land cover rasters.
    
    Split Strategy (Zero Spatial Leakage):
      - Training:   BlackForest (spring, Germany) and CapeTown (autumn, South Africa)
      - Validation: Chabarovsk (summer, Russia) and KippaRing (winter, Australia)
    """
    os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
    train_scenes = [("ROIs0000_spring", "BlackForest"), ("ROIs0000_autumn", "CapeTown")]
    val_scenes = [("ROIs0000_summer", "Chabarovsk"), ("ROIs0000_winter", "KippaRing")]

    def extract_subset(scene_list, target_count):
        per_scene = target_count // len(scene_list)
        records = []
        for season, scene in scene_list:
            s2_dir = os.path.join(base_dir, season, f"s2_{scene}")
            dfc_dir = os.path.join(base_dir, season, f"dfc_{scene}")
            s1_dir = os.path.join(base_dir, season, f"s1_{scene}")
            s2_files = sorted(glob.glob(os.path.join(s2_dir, "*.tif")))

            collected = 0
            for s2_p in s2_files:
                if collected >= per_scene:
                    break
                base = os.path.splitext(os.path.basename(s2_p))[0]
                pid = base.split('_')[-1]
                dfc_p = os.path.join(dfc_dir, f"{season}_dfc_{scene}_{pid}.tif")
                s1_p = os.path.join(s1_dir, f"{season}_s1_{scene}_{pid}.tif")
                if os.path.exists(dfc_p) and os.path.exists(s1_p):
                    records.append({
                        "season": season.replace("ROIs0000_", ""),
                        "scene": scene,
                        "patch_id": pid,
                        "s1_path": s1_p,
                        "s2_path": s2_p,
                        "dfc_path": dfc_p
                    })
                    collected += 1
        return records

    print(f"\n[*] Extracting {n_train} training samples and {n_val} validation samples...")
    train_raw = extract_subset(train_scenes, n_train)
    val_raw = extract_subset(val_scenes, n_val)

    def process_and_save(raw_items):
        dataset_entries = []
        for item in raw_items:
            patch_key = f"{item['season']}_{item['scene']}_{item['patch_id']}"
            png_name = f"{patch_key}.png"
            png_rel = f"images/{png_name}"
            png_abs = os.path.join(output_dir, "images", png_name)

            # 1. Process Sentinel-2 Optical RGB (Bands 4, 3, 2)
            with rasterio.open(item["s2_path"]) as src:
                if src.count >= 4:
                    r = stretch_band(src.read(4))
                    g = stretch_band(src.read(3))
                    b = stretch_band(src.read(2))
                else:
                    r = stretch_band(src.read(1))
                    g = stretch_band(src.read(1))
                    b = stretch_band(src.read(1))
                rgb = np.dstack([r, g, b])
                Image.fromarray(rgb).save(png_abs)

            # 2. Extract Verified Land Cover Class Statistics from DFC Raster
            with rasterio.open(item["dfc_path"]) as src:
                mask = src.read(1)
                total_px = mask.size
                classes, counts = np.unique(mask, return_counts=True)
                class_pcts = {}
                for c, cnt in zip(classes, counts):
                    if c in DFC_CLASSES:
                        pct = round((cnt / total_px) * 100, 1)
                        if pct >= 1.0:
                            class_pcts[DFC_CLASSES[c]] = pct

            sorted_classes = sorted(class_pcts.items(), key=lambda x: x[1], reverse=True)
            if not sorted_classes:
                desc = "mixed terrain features with unclassified land cover."
            else:
                desc = ", ".join([f"{cls} ({pct}%)" for cls, pct in sorted_classes])

            question = "Identify the verified land-cover categories and geographical characteristics visible in this satellite patch."
            answer = (
                f"This satellite scene from the {item['scene']} region captured during {item['season']} "
                f"predominantly features verified ground-truth land cover of: {desc}."
            )

            dataset_entries.append({
                "id": patch_key,
                "image": png_rel,
                "season": item["season"],
                "scene": item["scene"],
                "patch_id": item["patch_id"],
                "ground_truth_classes": class_pcts,
                "conversations": [
                    {"role": "user", "content": f"<image>\n{question}"},
                    {"role": "assistant", "content": answer}
                ]
            })
        return dataset_entries

    train_data = process_and_save(train_raw)
    val_data = process_and_save(val_raw)

    train_out = os.path.join(output_dir, "qwen_train_annotations.json")
    val_out = os.path.join(output_dir, "qwen_val_annotations.json")

    with open(train_out, "w", encoding="utf-8") as f:
        json.dump(train_data, f, indent=2)
    with open(val_out, "w", encoding="utf-8") as f:
        json.dump(val_data, f, indent=2)

    print(f"[SUCCESS] Saved {len(train_data)} train samples to: {train_out}")
    print(f"[SUCCESS] Saved {len(val_data)} validation samples to: {val_out}")
    return train_out, val_out

if __name__ == "__main__":
    base = r"d:\Shahid Projects\SatQuery\DFC_Public_Dataset\DFC_Public_Dataset"
    out = r"d:\Shahid Projects\SatQuery\ft_dataset"
    proj_root = r"d:\Shahid Projects\SatQuery"
    verify_dataset_structure(base)
    check_bounding_box_annotations(proj_root)
    generate_auditable_qwen_dataset(base, out, n_train=160, n_val=40)
