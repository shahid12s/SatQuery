"""Change-detection backend in ONE file: model + inference + FastAPI endpoints.

To run it you need only this file and the trained weights (change_detector.pth):

    pip install fastapi "uvicorn[standard]" python-multipart torch torchvision numpy scipy matplotlib pillow rasterio
    CHANGE_DETECTOR_WEIGHTS=change_detector.pth uvicorn api:app --host 0.0.0.0 --port 8000

(rasterio is only needed for .tif / .tiff uploads. On Windows Command Prompt, run
 `set CHANGE_DETECTOR_WEIGHTS=change_detector.pth` first. Use --port 8001 if another API already uses 8000.)

Open http://localhost:8000/docs to try the endpoints in the browser.

Settings (environment variables, all optional):
    CHANGE_DETECTOR_WEIGHTS    path to the trained weights                 (default: change_detector.pth)
    CHANGE_DETECTOR_THRESHOLD  default certainty cut-off, between 0 and 1  (default: 0.7)
    MAX_UPLOAD_MB              largest accepted image file in MB           (default: 25)
    CORS_ORIGINS               comma-separated allowed web origins         (default: local React/Vite ports)

train.py imports the model class from this file, so there is only one definition of it.
"""
import base64
import io
import logging
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")  # draw without a screen
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel
from scipy import ndimage
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger("change_detection_api")

# --------------------------------------------------------------------------- settings
VERSION = "1.0.0"
SERVICE_NAME = "SatQuery Change Detection API"
MODEL_NAME = "Siamese ResNet-18 with skip-connection decoder"
WEIGHTS = os.getenv("CHANGE_DETECTOR_WEIGHTS", "change_detector.pth")
DEFAULT_THRESHOLD = float(os.getenv("CHANGE_DETECTOR_THRESHOLD", "0.7"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
ALLOWED_EXT = {"png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"}
TILE = 256  # the model was trained on 256x256 tiles
TILE_STRIDE = 128  # windows overlap by half
DEFAULT_CORS = (
    "http://localhost:3000,http://localhost:5173,"
    "http://127.0.0.1:3000,http://127.0.0.1:5173"
)
ERROR_TITLES = {
    400: "Bad request",
    404: "Not found",
    405: "Method not allowed",
    413: "Payload too large",
    422: "Validation error",
    500: "Internal server error",
    503: "Service unavailable",
}


# --------------------------------------------------------------------------- model
class SiameseChangeDetectorV2(nn.Module):
    """Two copies of one ResNet-18 (shared weights) look at the before and after image.
    Their feature maps are subtracted at four detail levels, and a small decoder with
    skip connections turns the differences into a per-pixel "changed / unchanged" map."""

    def __init__(self, pretrained=False):
        super().__init__()
        # pretrained=True starts from ImageNet weights (used for training). When serving, our own
        # trained weights are loaded afterwards, so False is fine.
        resnet = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = (
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
        )
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(256 + 256, 128, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose2d(128 + 128, 64, kernel_size=2, stride=2)
        self.up4 = nn.ConvTranspose2d(64 + 64, 32, kernel_size=2, stride=2)
        self.final = nn.ConvTranspose2d(32, 2, kernel_size=2, stride=2)

    def encode(self, x):
        x0 = self.stem(x)
        x1 = self.layer1(x0)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return x1, x2, x3, x4

    def forward(self, img_before, img_after):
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


def load_model(checkpoint_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SiameseChangeDetectorV2().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model, device


# --------------------------------------------------------------------------- reading images
def read_image(path):
    """Returns (float array [3, H, W], is_8bit). The image is NOT resized."""
    ext = path.lower().rsplit(".", 1)[-1]
    if ext in ("tif", "tiff"):
        import rasterio  # only needed for GeoTIFF files

        with rasterio.open(path) as src:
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
    arr = np.array(Image.open(path).convert("RGB")).astype(np.float32).transpose(2, 0, 1)
    return arr, True


def load_pair(before_path, after_path):
    """Loads both images and scales them to 0-1 in the same way."""
    b, b8 = read_image(before_path)
    a, a8 = read_image(after_path)
    if b.shape != a.shape:
        raise ValueError(f"Images must be the same size and aligned, got {b.shape} vs {a.shape}")
    if b8 and a8:
        b, a = b / 255.0, a / 255.0
    else:
        # 16-bit / float images: stretch with limits computed from BOTH images together, so a real
        # brightness difference between the two dates is not erased.
        b, a = np.nan_to_num(b), np.nan_to_num(a)
        both = np.concatenate([b.ravel()[::50], a.ravel()[::50]])
        lo, hi = np.percentile(both, (2, 98))
        scale = max(hi - lo, 1e-6)
        b = np.clip((b - lo) / scale, 0, 1)
        a = np.clip((a - lo) / scale, 0, 1)
    return torch.from_numpy(b).float(), torch.from_numpy(a).float()


# --------------------------------------------------------------------------- prediction
def tile_origins(size, tile=TILE, stride=TILE_STRIDE):
    """Start positions of the sliding windows along one axis, so that the WHOLE length is covered
    (the last window is moved back so that it ends exactly at the edge)."""
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile + 1, stride))
    if starts[-1] + tile < size:
        starts.append(size - tile)
    return starts


@torch.no_grad()
def predict_probs(model, img_b, img_a, device, batch=8):
    """Slides a 256x256 window over the image and averages the overlapping predictions.
    Returns a [H, W] array with the model's certainty (0-1) that each pixel changed."""
    _, H, W = img_b.shape
    pad_h, pad_w = max(TILE - H, 0), max(TILE - W, 0)  # only images smaller than one tile are padded
    if pad_h or pad_w:
        def pad(x):
            return F.pad(x.unsqueeze(0), (0, pad_w, 0, pad_h), mode="replicate")[0]

        img_b, img_a = pad(img_b), pad(img_a)
    Hp, Wp = int(img_b.shape[1]), int(img_b.shape[2])

    coords = [(y, x) for y in tile_origins(Hp) for x in tile_origins(Wp)]
    prob_sum = np.zeros((Hp, Wp), dtype=np.float32)
    count = np.zeros((Hp, Wp), dtype=np.float32)

    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        tb = torch.stack([img_b[:, y:y + TILE, x:x + TILE] for y, x in chunk]).to(device)
        ta = torch.stack([img_a[:, y:y + TILE, x:x + TILE] for y, x in chunk]).to(device)
        probs = F.softmax(model(tb, ta), dim=1)[:, 1].cpu().numpy()
        for (y, x), p in zip(chunk, probs):
            prob_sum[y:y + TILE, x:x + TILE] += p
            count[y:y + TILE, x:x + TILE] += 1
    return (prob_sum / count)[:H, :W]


# --------------------------------------------------------------------------- results
def get_confidence(probs, mask):
    """Average certainty over the pixels flagged as changed (0.0 if nothing is flagged)."""
    changed = probs[mask == 1]
    return float(changed.mean()) if changed.size else 0.0


def describe_change(mask):
    """Plain-English summary made by rules (no language model)."""
    if mask.sum() == 0:
        return "No significant change detected between the two images.", 0
    percent = mask.sum() / mask.size * 100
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


def create_overlay(after_np, mask, save_path):
    """Saves the after image with the changed pixels drawn in semi-transparent red."""
    step = max(1, max(mask.shape) // 1500)  # keeps huge images small enough to display
    a, m = after_np[::step, ::step], mask[::step, ::step]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(a)
    overlay = np.zeros((*m.shape, 4))
    overlay[m == 1] = [1, 0, 0, 0.45]
    ax.imshow(overlay)
    ax.set_title("Detected changes (red)")
    ax.axis("off")
    plt.savefig(save_path, bbox_inches="tight", dpi=130)
    plt.close(fig)


def detect(model, device, before_path, after_path, threshold, overlay_path):
    img_b, img_a = load_pair(before_path, after_path)
    probs = predict_probs(model, img_b, img_a, device)
    mask = (probs > threshold).astype(np.uint8)
    description, n_regions = describe_change(mask)
    create_overlay(img_a.permute(1, 2, 0).numpy(), mask, overlay_path)
    return {
        "description": description,
        "confidence": round(get_confidence(probs, mask), 3),
        "num_regions": n_regions,
        "percent_changed": round(float(mask.sum() / mask.size * 100), 2),
        "mask": mask,
    }


# --------------------------------------------------------------------------- server state
state = {}  # model, device and any start-up error
lock = threading.Lock()  # one prediction at a time (protects GPU memory and matplotlib)


def device_name():
    return str(state.get("device", "cuda" if torch.cuda.is_available() else "cpu"))


@asynccontextmanager
async def lifespan(app):
    # The model is loaded ONCE when the server starts, not on every request.
    state["init_error"] = None
    try:
        state["model"], state["device"] = load_model(WEIGHTS)
    except Exception as e:  # keep the server up so /health can report the problem
        log.exception("Could not load the change detection weights")
        state["init_error"] = f"{type(e).__name__} while loading the model weights"
    yield
    state.clear()


app = FastAPI(
    title=SERVICE_NAME,
    version=VERSION,
    description="Compares two aligned optical satellite images and returns what changed and where.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", DEFAULT_CORS).split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- one error format
@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": ERROR_TITLES.get(exc.status_code, "Error"), "detail": exc.detail},
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={"success": False, "error": ERROR_TITLES[422], "detail": jsonable_encoder(exc.errors())},
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request, exc):
    log.exception("Unhandled error")
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": ERROR_TITLES[500],
            "detail": "Unexpected error while processing the request.",
        },
    )


# --------------------------------------------------------------------------- response models
class Trace(BaseModel):
    task: str
    model: str
    weights: str
    threshold: float
    tile_size: int
    tile_stride: int
    device: str
    image_size: List[int]  # [height, width] in pixels
    seconds: float  # time spent on the prediction itself


class ChangeResult(BaseModel):
    success: bool = True
    description: str
    confidence: float
    num_regions: int
    percent_changed: float
    overlay_png_base64: str  # PNG: the after image with changes drawn in red
    mask_png_base64: Optional[str] = None  # PNG: 255 = changed (only if include_mask=true)
    trace: Trace
    processing_time_seconds: float  # the whole request, including file handling


# --------------------------------------------------------------------------- helpers
def save_upload(upload: UploadFile, folder: str, stem: str) -> str:
    """Saves an uploaded image to disk (the reader needs the file extension), with checks."""
    ext = (upload.filename or "").rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(
            400, f"'{stem}': unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXT))}."
        )
    path = os.path.join(folder, f"{stem}.{ext}")
    limit = MAX_UPLOAD_MB * 1024 * 1024
    size = 0
    with open(path, "wb") as out:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"'{stem}' is larger than {MAX_UPLOAD_MB} MB.")
            out.write(chunk)
    if size == 0:
        raise HTTPException(400, f"'{stem}' is an empty file.")
    return path


def png_base64(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------- endpoints
@app.get("/")
def root():
    return {"status": "ok", "service": SERVICE_NAME, "version": VERSION}


@app.get("/health")
def health():
    loaded = "model" in state
    return {
        "status": "healthy" if loaded else "unhealthy",
        "api": "healthy",
        "device": device_name(),
        "change_detection": {
            "status": "ready" if loaded else "unavailable",
            "details": (
                "Siamese ResNet-18 change detector active"
                if loaded
                else (state.get("init_error") or "Model not loaded")
            ),
            "default_threshold": DEFAULT_THRESHOLD,
        },
    }


@app.get("/api/v1/models/status")
def models_status():
    return {
        "success": True,
        "models": {
            "change_detection": {
                "model_identifier": MODEL_NAME,
                "loaded": "model" in state,
                "training_status": "TRAINED",
                "is_finetuned": True,
                "device": device_name(),
                "supported_operations": ["change_detection"],
                "notes": (
                    "ImageNet-pretrained ResNet-18 backbone fine-tuned with a new decoder on LEVIR-CD+ "
                    "(native 256x256 tiles) and 4000 SYSU-CD pairs. Optical imagery only."
                ),
                "initialization_error": state.get("init_error"),
            }
        },
    }


@app.get("/api/v1/capabilities")
def capabilities():
    return {
        "success": True,
        "supported_modalities": [
            "Optical satellite imagery (RGB PNG, JPEG, WEBP, BMP)",
            "Optical GeoTIFF (first 3 bands used, 16-bit and float rescaled by 2%-98% stretching)",
        ],
        "supported_operations": ["bi_temporal_change_detection"],
        "model_architectures": {
            "change_detection": MODEL_NAME,
            "inference": f"Overlapping {TILE}x{TILE} sliding window (stride {TILE_STRIDE}), predictions averaged",
        },
        "default_threshold": DEFAULT_THRESHOLD,
        "output_convention": "pixel grid of the input image; no georeferencing in the output",
        "limitations": [
            "Optical images only. SAR (radar) images are not supported.",
            "The two images must be the same size and aligned.",
            "Built for urban change (buildings, roads). Floods, forests and farmland are untested.",
            "Trained at roughly 0.5 m per pixel; much coarser or finer imagery is less accurate.",
            "Concurrent requests are queued through an inference lock to protect memory.",
        ],
    }


@app.post("/api/v1/change-detection", response_model=ChangeResult)
def change_detection(
    before: UploadFile = File(..., description="The earlier image (png, jpg, webp, bmp or tif)"),
    after: UploadFile = File(..., description="The later image of the SAME area, same size"),
    threshold: Optional[float] = Form(
        None, description="Certainty cut-off between 0 and 1. Leave empty to use the tuned default"
    ),
    include_mask: bool = Form(False, description="Also return the raw change mask as a PNG"),
):
    if "model" not in state:
        raise HTTPException(503, "The change detection model is not loaded.")
    if threshold is not None and not (0.0 <= threshold <= 1.0):
        raise HTTPException(400, "'threshold' must be between 0.0 and 1.0.")
    thr = threshold if threshold is not None else DEFAULT_THRESHOLD

    request_start = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        before_path = save_upload(before, tmp, "before")
        after_path = save_upload(after, tmp, "after")
        overlay_path = os.path.join(tmp, "overlay.png")

        t0 = time.time()
        try:
            with lock:
                result = detect(state["model"], state["device"], before_path, after_path, thr, overlay_path)
        except ValueError as e:  # for example: the two images are not the same size
            raise HTTPException(400, str(e))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise HTTPException(503, "The GPU ran out of memory. Try a smaller image or retry.")
        except OSError:  # unreadable or corrupted image file
            raise HTTPException(400, "Could not read the image files. They may be corrupted.")
        seconds = round(time.time() - t0, 4)

        with open(overlay_path, "rb") as f:
            overlay_b64 = base64.b64encode(f.read()).decode()

    mask = result["mask"]
    return {
        "success": True,
        "description": result["description"],
        "confidence": result["confidence"],
        "num_regions": result["num_regions"],
        "percent_changed": result["percent_changed"],
        "overlay_png_base64": overlay_b64,
        "mask_png_base64": png_base64((mask * 255).astype(np.uint8)) if include_mask else None,
        "trace": {
            "task": "change_detection",
            "model": MODEL_NAME,
            "weights": os.path.basename(WEIGHTS),
            "threshold": thr,
            "tile_size": TILE,
            "tile_stride": TILE_STRIDE,
            "device": device_name(),
            "image_size": [int(mask.shape[0]), int(mask.shape[1])],
            "seconds": seconds,
        },
        "processing_time_seconds": round(time.time() - request_start, 4),
    }
