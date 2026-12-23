"""
Siamese ResNet-18 bi-temporal optical change detection service.
Matches the architecture and inference conventions of SatQuery-change-detection.
"""
import base64
import io
import logging
import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from PIL import Image
from scipy import ndimage

from backend.config import settings

logger = logging.getLogger(__name__)

MODEL_NAME = "Siamese ResNet-18 with skip-connection decoder"
TILE_SIZE = 256
TILE_STRIDE = 128


class SiameseChangeDetectorV2(nn.Module):
    """Shared ResNet-18 encoder with multi-scale absolute feature differencing and skip decoder."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        resnet = tv_models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(256 + 256, 128, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose2d(128 + 128, 64, kernel_size=2, stride=2)
        self.up4 = nn.ConvTranspose2d(64 + 64, 32, kernel_size=2, stride=2)
        self.final = nn.ConvTranspose2d(32, 2, kernel_size=2, stride=2)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x0 = self.stem(x)
        x1 = self.layer1(x0)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return x1, x2, x3, x4

    def forward(self, img_before: torch.Tensor, img_after: torch.Tensor) -> torch.Tensor:
        b1, b2, b3, b4 = self.encode(img_before)
        a1, a2, a3, a4 = self.encode(img_after)
        d4 = torch.abs(b4 - a4)
        d3 = torch.abs(b3 - a3)
        d2 = torch.abs(b2 - a2)
        d1 = torch.abs(b1 - a1)
        x = self.up1(d4)
        x = self.up2(torch.cat([x, d3], dim=1))
        x = self.up3(torch.cat([x, d2], dim=1))
        x = self.up4(torch.cat([x, d1], dim=1))
        return self.final(x)


def _read_image_array(contents: bytes, ext: str) -> Tuple[np.ndarray, bool]:
    """Decode uploaded image bytes into float32 [3, H, W] and an 8-bit indicator."""
    if ext in (".tif", ".tiff"):
        from rasterio.io import MemoryFile

        with MemoryFile(contents) as memfile:
            with memfile.open() as src:
                arr = src.read().astype(np.float32)
                is_8bit = src.dtypes[0] == "uint8"
        bands = arr.shape[0]
        if bands == 1:
            arr = np.repeat(arr, 3, axis=0)
        elif bands >= 3:
            arr = arr[:3]
        else:
            raise ValueError(f"A GeoTIFF needs 1 or at least 3 bands, but this one has {bands}.")
        return arr, is_8bit

    img = Image.open(io.BytesIO(contents))
    img.load()
    arr = np.array(img.convert("RGB")).astype(np.float32).transpose(2, 0, 1)
    return arr, True


def _load_image_pair(
    before_bytes: bytes,
    before_ext: str,
    after_bytes: bytes,
    after_ext: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load Before/After tensors normalized consistently to [0, 1]."""
    b, b8 = _read_image_array(before_bytes, before_ext)
    a, a8 = _read_image_array(after_bytes, after_ext)
    if b.shape != a.shape:
        raise ValueError(f"Images must be the same size and aligned, got {b.shape} vs {a.shape}.")

    if b8 and a8:
        b, a = b / 255.0, a / 255.0
    else:
        b, a = np.nan_to_num(b), np.nan_to_num(a)
        both = np.concatenate([b.ravel()[::50], a.ravel()[::50]])
        lo, hi = np.percentile(both, (2, 98))
        scale = max(float(hi - lo), 1e-6)
        b = np.clip((b - lo) / scale, 0.0, 1.0)
        a = np.clip((a - lo) / scale, 0.0, 1.0)

    return torch.from_numpy(b).float(), torch.from_numpy(a).float()


def _tile_origins(size: int, tile: int = TILE_SIZE, stride: int = TILE_STRIDE) -> list[int]:
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile + 1, stride))
    if starts[-1] + tile < size:
        starts.append(size - tile)
    return starts


@torch.no_grad()
def _predict_probs(
    model: nn.Module,
    img_b: torch.Tensor,
    img_a: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
) -> np.ndarray:
    _, h, w = img_b.shape
    pad_h, pad_w = max(TILE_SIZE - h, 0), max(TILE_SIZE - w, 0)
    if pad_h or pad_w:
        img_b = F.pad(img_b.unsqueeze(0), (0, pad_w, 0, pad_h), mode="replicate")[0]
        img_a = F.pad(img_a.unsqueeze(0), (0, pad_w, 0, pad_h), mode="replicate")[0]

    hp, wp = int(img_b.shape[1]), int(img_b.shape[2])
    coords = [(y, x) for y in _tile_origins(hp) for x in _tile_origins(wp)]
    prob_sum = np.zeros((hp, wp), dtype=np.float32)
    count = np.zeros((hp, wp), dtype=np.float32)

    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        tb = torch.stack([img_b[:, y:y + TILE_SIZE, x:x + TILE_SIZE] for y, x in chunk]).to(device)
        ta = torch.stack([img_a[:, y:y + TILE_SIZE, x:x + TILE_SIZE] for y, x in chunk]).to(device)
        probs = F.softmax(model(tb, ta), dim=1)[:, 1].cpu().numpy()
        for (y, x), p in zip(chunk, probs):
            prob_sum[y:y + TILE_SIZE, x:x + TILE_SIZE] += p
            count[y:y + TILE_SIZE, x:x + TILE_SIZE] += 1

    return (prob_sum / count)[:h, :w]


def _describe_change(mask: np.ndarray) -> Tuple[str, int]:
    if mask.sum() == 0:
        return "No significant change detected between the two images.", 0
    percent = float(mask.sum()) / float(mask.size) * 100.0
    labeled, n = ndimage.label(mask)
    sizes = ndimage.sum(mask, labeled, range(1, n + 1))
    biggest = int(np.argmax(sizes)) + 1
    cy, cx = ndimage.center_of_mass(mask, labeled, biggest)
    h, w = mask.shape
    place = ("north" if cy < h / 2 else "south") + "-" + ("west" if cx < w / 2 else "east")
    size_word = "a small area" if percent < 2 else "a moderate area" if percent < 10 else "a large area"
    return (
        f"Change detected in {size_word} ({percent:.1f}% of the image), mainly in the {place} part. "
        f"{n} separate change region(s) found."
    ), int(n)


def _encode_overlay_png(after_chw: np.ndarray, mask: np.ndarray) -> str:
    """Blend changed pixels in semi-transparent red over the after image and encode as PNG base64."""
    step = max(1, max(mask.shape) // 1500)
    rgb = np.clip(after_chw[:, ::step, ::step].transpose(1, 2, 0), 0.0, 1.0)
    m = mask[::step, ::step] == 1
    if m.any():
        red = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        rgb[m] = 0.55 * rgb[m] + 0.45 * red
    buf = io.BytesIO()
    Image.fromarray((rgb * 255).astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_mask_png(mask: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray((mask * 255).astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class ChangeDetectionService:
    """Manages loading and inference for SiameseResNet18 change detection weights."""

    def __init__(self, device: torch.device):
        self.device = device
        self.model: Optional[SiameseChangeDetectorV2] = None
        self.is_loaded: bool = False
        self.is_finetuned: bool = False
        self.model_identifier: str = MODEL_NAME
        self.weights_path: Optional[str] = None
        self.initialization_error: Optional[str] = (
            f"Change detection weights not found. Place 'change_detector.pth' at "
            f"'{settings.CHANGE_DETECTOR_WEIGHTS}' to enable change detection inference."
        )

    def _resolve_weights_path(self) -> Optional[str]:
        candidates = [
            settings.CHANGE_DETECTOR_WEIGHTS,
            "change_detector.pth",
            os.path.join("backend", "routes", "SatQuery-change-detection", "change_detector.pth"),
        ]
        for path in candidates:
            if path and os.path.isfile(path):
                return path
        return None

    def load_model(self) -> bool:
        if self.is_loaded and self.model is not None:
            return True

        resolved = self._resolve_weights_path()
        if not resolved:
            self.is_loaded = False
            self.is_finetuned = False
            self.initialization_error = (
                f"Change detection weights not found. Place 'change_detector.pth' at "
                f"'{settings.CHANGE_DETECTOR_WEIGHTS}' to enable change detection inference."
            )
            logger.info("ChangeDetectionService skipped load: no change_detector.pth weights found.")
            return False

        try:
            model = SiameseChangeDetectorV2(pretrained=False).to(self.device)
            try:
                state_dict = torch.load(resolved, map_location=self.device, weights_only=True)
            except TypeError:
                state_dict = torch.load(resolved, map_location=self.device)
            model.load_state_dict(state_dict)
            model.eval()
            self.model = model
            self.weights_path = resolved
            self.is_loaded = True
            self.is_finetuned = True
            self.initialization_error = None
            logger.info(f"Loaded change detection weights from '{resolved}' on {self.device}.")
            return True
        except Exception as exc:
            err_msg = f"Failed to load change detection weights from '{resolved}': {exc}"
            logger.error(err_msg, exc_info=True)
            self.model = None
            self.is_loaded = False
            self.is_finetuned = False
            self.initialization_error = err_msg
            return False

    def detect_pair(
        self,
        before_bytes: bytes,
        before_ext: str,
        after_bytes: bytes,
        after_ext: str,
        threshold: Optional[float] = None,
        include_mask: bool = False,
    ) -> dict:
        if not self.is_loaded or self.model is None:
            raise RuntimeError(self.initialization_error or "Change detection model is not loaded.")

        thr = threshold if threshold is not None else settings.CHANGE_DETECTOR_THRESHOLD
        img_b, img_a = _load_image_pair(before_bytes, before_ext, after_bytes, after_ext)
        probs = _predict_probs(self.model, img_b, img_a, self.device)
        mask = (probs > thr).astype(np.uint8)
        changed = probs[mask == 1]
        confidence = round(float(changed.mean()) if changed.size else 0.0, 3)
        description, num_regions = _describe_change(mask)
        overlay_b64 = _encode_overlay_png(img_a.numpy(), mask)
        mask_b64 = _encode_mask_png(mask) if include_mask else None

        return {
            "description": description,
            "confidence": confidence,
            "num_regions": num_regions,
            "percent_changed": round(float(mask.sum()) / float(mask.size) * 100.0, 2),
            "overlay_png_base64": overlay_b64,
            "mask_png_base64": mask_b64,
            "threshold": thr,
            "image_size": [int(mask.shape[0]), int(mask.shape[1])],
            "weights": os.path.basename(self.weights_path or settings.CHANGE_DETECTOR_WEIGHTS),
        }
