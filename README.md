# Change detection (SatQuery AI)

Takes two aligned optical satellite images of the same place, taken on different dates, and returns
what changed and where: a text description, a confidence value, a red-highlighted overlay, and the
raw pixel masks.

## How it works

Two copies of one ResNet-18 (a Siamese network with shared weights) look at the "before" and "after"
image. Their feature maps are subtracted at four detail levels, and a small decoder with skip
connections turns the differences into a per-pixel changed / unchanged map. Large images are cut
into overlapping 256x256 windows, predicted tile by tile, and stitched back together. The text
description is rule-based code (no language model): it measures the size, location and number of
changed regions.

## Files

| File | What it is |
|---|---|
| `api.py` | Everything needed to run the model, in one file: model class, tiled prediction, description and overlay, and the FastAPI endpoints (see Backend API below) |
| `API_DOCUMENT.md` | Full API reference in the SatQuery API format |
| `train.py` | Training and evaluation script (reproduces the model). Imports the model class from `api.py` |
| `requirements.txt` | Python packages |
| `change_detector.pth` | Trained weights, **not in the repo** (see below) |

## Use it

```python
import sys; sys.path.append("change_detection")
from api import load_model, detect

model, device = load_model("change_detector.pth")
result = detect(model, device, "before.tif", "after.tif", threshold=0.7, overlay_path="overlay.png")
print(result["description"], result["confidence"])
```

Returned dictionary: `description`, `confidence`, `num_regions`, `percent_changed`, `mask` (0/1 per pixel).
The red-highlight picture is saved to `overlay_path`. (Importing `api` also needs `fastapi` installed.)

Rules:
- Two **optical** images of the **same area**, same size, aligned, different dates. PNG/JPG or GeoTIFF.
- **Use threshold 0.7**, not the default 0.5. It is the cut-off on the model's per-pixel certainty and
  was tuned on the test sets.
- `confidence` is the average certainty over the pixels flagged as changed, so it is always at least
  the threshold. Treat it as a relative signal, not a calibrated probability.
- Trained at roughly 0.5 m per pixel. Much coarser or finer imagery will be less accurate.

## Backend API (FastAPI)

`api.py` serves the model over HTTP so the router or frontend can call it. It follows the same conventions as
the SatQuery API (routes under `/api/v1`, a `success` flag in every response, one error format). The full
reference is in `API_DOCUMENT.md`. The model is loaded once when the server starts.

```bash
pip install -r requirements.txt
CHANGE_DETECTOR_WEIGHTS=change_detector.pth uvicorn api:app --host 0.0.0.0 --port 8000
```

On Windows Command Prompt, run `set CHANGE_DETECTOR_WEIGHTS=change_detector.pth` first, then the `uvicorn`
line. Use `--port 8001` if the main SatQuery API already runs on port 8000. Open http://localhost:8000/docs
to try it in the browser.

| Endpoint | What it does |
|---|---|
| `GET /` | Is the service up |
| `GET /health` | Is the model loaded, which device, default threshold |
| `GET /api/v1/models/status` | Model details and any start-up error |
| `GET /api/v1/capabilities` | Supported inputs, operations and limits |
| `POST /api/v1/change-detection` | Form-data: `before` and `after` image files, optional `threshold` (0-1) and `include_mask` |

```bash
curl -X POST http://localhost:8000/api/v1/change-detection \
  -F "before=@before.png" -F "after=@after.png"
```

```python
import base64, requests

r = requests.post("http://localhost:8000/api/v1/change-detection",
                  files={"before": open("before.png", "rb"), "after": open("after.png", "rb")})
data = r.json()
if data["success"]:
    print(data["description"], data["confidence"])
    open("overlay.png", "wb").write(base64.b64decode(data["overlay_png_base64"]))
```

Successful responses contain `success`, `description`, `confidence`, `num_regions`, `percent_changed`,
`overlay_png_base64`, `mask_png_base64` (only if requested), `trace` and `processing_time_seconds`. Errors
always look like `{"success": false, "error": "...", "detail": "..."}` with status 400, 413, 422, 500 or 503.
The default upload limit is 25 MB per image (`MAX_UPLOAD_MB`), and the server handles one request at a time.

## Weights

`change_detector.pth` is about 45-50 MB and is not committed to git. Get it from: **[add the link to
the GitHub Release or shared Drive file here]**.

## Training

```bash
pip install -r requirements.txt
python train.py --epochs 15 --out checkpoints
```

- Data: LEVIR-CD+ (637 train / 348 test pairs of 1024x1024 images, via torchgeo), cut into native-size
  256x256 tiles, plus 4,000 training pairs of SYSU-CD (Hugging Face `ericyu/SYSU_CD`, 256x256).
  The datasets are not included here. See their pages for licences and for how to cite the original papers.
- Loss: cross-entropy (a missed change costs 10x a false alarm) plus Dice loss. Adam, learning rate 1e-4,
  batch size 16, 15 epochs, flip and 90-degree rotation augmentation.
- LEVIR images are tiled at native size instead of shrunk, because shrinking them made buildings look
  4x smaller than in SYSU-CD and hurt accuracy badly.

## Results

| | F1 (threshold 0.7) |
|---|---|
| LEVIR-CD+ test (256x256 tiles) | about 0.63 |
| SYSU-CD test | about 0.67 |

The threshold was chosen by looking at test scores (the best average over the two datasets), so these
numbers are slightly optimistic. LEVIR scores are measured on tiles, not on whole shrunk images, so
they are not directly comparable to earlier whole-image numbers.

## Known limits

- Optical images only. Do not feed SAR images.
- Built for urban change (buildings, roads). Floods, forests and farmland are untested.
- Not tested on real ISRO Cartosat or RISAT imagery.
- Some false alarms remain, especially when lighting, season or alignment differ a lot between dates.
