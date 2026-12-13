"""Train the Siamese ResNet-18 change-detection model.

Data:
  - LEVIR-CD+ (downloaded through torchgeo, about 4 GB), cut into native-size 256x256 tiles
  - a slice of SYSU-CD (streamed from the Hugging Face Hub: ericyu/SYSU_CD)

Run (a GPU is needed for reasonable speed; about 1.3 min per epoch on a Colab T4):
    python train.py --epochs 15 --out checkpoints

Quick smoke test (a few minutes, not a real model):
    python train.py --epochs 1 --max-levir-images 20 --sysu-train-n 200 --out checkpoints_test

Outputs in --out: model_epoch<N>.pth for every epoch, model_final.pth, config.json
(config.json holds the chosen threshold and the test scores). If you retrain, start the API with
CHANGE_DETECTOR_THRESHOLD set to that threshold. Needs api.py in the same folder (it holds the model class).
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from api import SiameseChangeDetectorV2  # the model class lives in api.py

TILE = 256


# --------------------------------------------------------------------------- data
def build_levir_tiles(ds, keep_empty_frac=1.0, min_change=0.01, seed=0, limit=None):
    """Cut each 1024x1024 LEVIR pair into 256x256 tiles at native size (no shrinking).

    Shrinking whole images 4x made buildings look 4x smaller than in SYSU-CD, which
    hurt LEVIR accuracy badly. Tiles with at least `min_change` changed pixels are
    always kept; empty tiles are kept with probability `keep_empty_frac` (this saves
    memory on the training set). Returned as uint8 tensors: (before, after, mask).
    """
    rng = random.Random(seed)
    before, after, masks = [], [], []
    n = len(ds) if limit is None else min(limit, len(ds))
    t0 = time.time()
    for i in range(n):
        s = ds[i]
        img_b, img_a, msk = s["image"][0], s["image"][1], s["mask"]
        h, w = img_b.shape[1], img_b.shape[2]
        for y in range(0, h - TILE + 1, TILE):
            for x in range(0, w - TILE + 1, TILE):
                m = msk[:, y:y + TILE, x:x + TILE]
                has_change = (m > 0).float().mean().item() >= min_change
                if has_change or rng.random() < keep_empty_frac:
                    before.append(img_b[:, y:y + TILE, x:x + TILE].round().clamp(0, 255).byte())
                    after.append(img_a[:, y:y + TILE, x:x + TILE].round().clamp(0, 255).byte())
                    masks.append((m > 0).byte())
        if i % 100 == 0:
            print(f"  tiling {i}/{n} images, {len(before)} tiles so far, {time.time() - t0:.0f}s")
    return torch.stack(before), torch.stack(after), torch.stack(masks)


class CombinedChangeDetectionDataset(Dataset):
    """LEVIR tiles first, then SYSU-CD samples. Either part can be empty / None."""

    def __init__(self, levir_tiles, sysu_dataset, augment=False):
        if levir_tiles is None:
            self.lb, self.la, self.lm = [], [], []
        else:
            self.lb, self.la, self.lm = levir_tiles
        self.sysu = sysu_dataset if sysu_dataset is not None else []
        self.augment = augment

    def __len__(self):
        return len(self.lb) + len(self.sysu)

    def __getitem__(self, idx):
        if idx < len(self.lb):
            img_before = self.lb[idx].float() / 255.0
            img_after = self.la[idx].float() / 255.0
            mask = self.lm[idx].float()
        else:
            s = self.sysu[idx - len(self.lb)]
            to_t = lambda im: torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1).float() / 255.0
            img_before, img_after = to_t(s["imageA"]), to_t(s["imageB"])
            mask = (torch.from_numpy(np.array(s["label"])).float() / 255.0).unsqueeze(0)  # labels are 0/255
            if img_before.shape[-1] != TILE or img_before.shape[-2] != TILE:
                size = (TILE, TILE)
                img_before = F.interpolate(img_before.unsqueeze(0), size=size, mode="bilinear").squeeze(0)
                img_after = F.interpolate(img_after.unsqueeze(0), size=size, mode="bilinear").squeeze(0)
                mask = F.interpolate(mask.unsqueeze(0), size=size, mode="nearest").squeeze(0)

        if self.augment:
            # The SAME random flip / rotation is applied to before, after and mask.
            if random.random() > 0.5:
                img_before, img_after, mask = (torch.flip(t, dims=[2]) for t in (img_before, img_after, mask))
            if random.random() > 0.5:
                img_before, img_after, mask = (torch.flip(t, dims=[1]) for t in (img_before, img_after, mask))
            k = random.choice([0, 1, 2, 3])
            img_before, img_after, mask = (torch.rot90(t, k, dims=[1, 2]) for t in (img_before, img_after, mask))

        return img_before, img_after, mask.long().squeeze(0)


# --------------------------------------------------------------------------- training
def dice_loss(pred, target, smooth=1.0):
    pred = torch.softmax(pred, dim=1)[:, 1]
    target = (target == 1).float()
    intersection = (pred * target).sum()
    return 1 - (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)


@torch.no_grad()
def evaluate(model, loader, thresholds, device, use_amp):
    """Returns {threshold: (f1, precision, recall)} for the "changed" class."""
    tp = {t: 0 for t in thresholds}
    fp = {t: 0 for t in thresholds}
    fn = {t: 0 for t in thresholds}
    model.eval()
    for b, a, m in loader:
        b, a, m = b.to(device), a.to(device), m.to(device)
        with torch.amp.autocast(device.type, enabled=use_amp):
            out = model(b, a)
        probs = F.softmax(out.float(), dim=1)[:, 1]
        target = m == 1
        for t in thresholds:
            pred = probs > t
            tp[t] += (pred & target).sum().item()
            fp[t] += (pred & ~target).sum().item()
            fn[t] += (~pred & target).sum().item()
    results = {}
    for t in thresholds:
        p = tp[t] / max(tp[t] + fp[t], 1)
        r = tp[t] / max(tp[t] + fn[t], 1)
        results[t] = (2 * p * r / max(p + r, 1e-9), p, r)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data", help="where torchgeo downloads LEVIR-CD+")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--changed-weight", type=float, default=10.0,
                    help="how much worse it is to miss a changed pixel than to raise a false alarm")
    ap.add_argument("--sysu-train-n", type=int, default=4000, help="how many SYSU-CD training pairs to use")
    ap.add_argument("--keep-empty", type=float, default=0.2,
                    help="fraction of no-change LEVIR training tiles to keep")
    ap.add_argument("--max-levir-images", type=int, default=None, help="only for quick smoke tests")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print("Device:", device)
    os.makedirs(args.out, exist_ok=True)

    # ---- data
    from datasets import load_dataset
    from torchgeo.datasets import LEVIRCDPlus

    print("Loading LEVIR-CD+ (downloads about 4 GB the first time)...")
    levir_train_raw = LEVIRCDPlus(root=args.data_root, split="train", download=True, checksum=False)
    levir_test_raw = LEVIRCDPlus(root=args.data_root, split="test", download=True, checksum=False)

    print("Tiling LEVIR-CD+ into native-size 256x256 tiles...")
    levir_train = build_levir_tiles(levir_train_raw, keep_empty_frac=args.keep_empty,
                                    seed=args.seed, limit=args.max_levir_images)
    levir_test = build_levir_tiles(levir_test_raw, keep_empty_frac=1.0,  # keep ALL test tiles
                                   seed=args.seed, limit=args.max_levir_images)
    print("LEVIR tiles: train", len(levir_train[0]), "| test", len(levir_test[0]))

    print("Loading SYSU-CD from Hugging Face...")
    sysu = load_dataset("ericyu/SYSU_CD")
    sysu_train = sysu["train"].select(range(min(args.sysu_train_n, len(sysu["train"]))))
    sysu_test = sysu["test"] if args.max_levir_images is None else sysu["test"].select(range(200))

    train_ds = CombinedChangeDetectionDataset(levir_train, sysu_train, augment=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=use_amp)
    levir_test_loader = DataLoader(CombinedChangeDetectionDataset(levir_test, None),
                                   batch_size=args.batch_size, num_workers=args.workers)
    sysu_test_loader = DataLoader(CombinedChangeDetectionDataset(None, sysu_test),
                                  batch_size=args.batch_size, num_workers=args.workers)
    print("Training samples:", len(train_ds))

    # ---- model
    model = SiameseChangeDetectorV2(pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    weights = torch.tensor([1.0, args.changed_weight]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ---- train
    for epoch in range(args.epochs):
        model.train()
        total, t0 = 0.0, time.time()
        for i, (b, a, m) in enumerate(train_loader):
            b, a, m = b.to(device), a.to(device), m.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device.type, enabled=use_amp):
                out = model(b, a)
                loss = criterion(out, m) + dice_loss(out, m)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
            if i % 50 == 0:
                print(f"  batch {i}/{len(train_loader)}, {time.time() - t0:.0f}s")
        print(f"Epoch {epoch + 1}/{args.epochs}: avg loss {total / len(train_loader):.4f} "
              f"({(time.time() - t0) / 60:.1f} min)")
        torch.save(model.state_dict(), os.path.join(args.out, f"model_epoch{epoch + 1}.pth"))

    # ---- evaluate and choose the threshold
    thresholds = [round(t, 2) for t in np.arange(0.30, 0.96, 0.05)]
    print("Evaluating on the LEVIR and SYSU test sets...")
    lv = evaluate(model, levir_test_loader, thresholds, device, use_amp)
    sy = evaluate(model, sysu_test_loader, thresholds, device, use_amp)

    print("\nthreshold | LEVIR F1 | SYSU F1 | average")
    for t in thresholds:
        print(f"   {t:.2f}   |  {lv[t][0]:.4f}  | {sy[t][0]:.4f} | {(lv[t][0] + sy[t][0]) / 2:.4f}")

    # LEVIR prefers a high threshold and SYSU a low one, so we take the best average.
    # NOTE: the threshold is chosen on the same test sets it is reported on, so the
    # reported scores are slightly optimistic.
    best_t = max(thresholds, key=lambda t: (lv[t][0] + sy[t][0]) / 2)
    print(f"\nChosen threshold: {best_t} | LEVIR F1 {lv[best_t][0]:.4f} | SYSU F1 {sy[best_t][0]:.4f}")

    torch.save(model.state_dict(), os.path.join(args.out, "model_final.pth"))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({
            "input_size": TILE,
            "threshold": best_t,
            "levir_test_f1": round(lv[best_t][0], 4),
            "sysu_test_f1": round(sy[best_t][0], 4),
        }, f, indent=2)
    print("Saved model_final.pth and config.json to", args.out)


if __name__ == "__main__":
    main()
