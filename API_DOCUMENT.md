# SatQuery Change Detection API Documentation (v1.0.0)

> **Audience:** Frontend Developers, Client Integrators, and Geospatial Analysts  
> **API Version:** `1.0.0`  
> **Protocol:** RESTful HTTP / JSON / `multipart/form-data`  
> **Status:** Backend implemented; model trained and evaluated; integration testing pending  

---

## Table of Contents
1. [General Overview](#1-general-overview)
2. [Base URLs & Environment Setup](#2-base-urls--environment-setup)
3. [Authentication & Security](#3-authentication--security)
4. [CORS Configuration](#4-cors-configuration)
5. [Upload Size Limits & Supported Formats](#5-upload-size-limits--supported-formats)
6. [Output Conventions](#6-output-conventions)
7. [Error Handling & Response Standard](#7-error-handling--response-standard)
8. [Interactive Documentation (Swagger UI)](#8-interactive-documentation-swagger-ui)
9. [Implemented Endpoints](#9-implemented-endpoints)
   - [GET / (Root Service Check)](#endpoint-1-get--root-service-check)
   - [GET /health (System Health)](#endpoint-2-get-health-system-health)
   - [GET /api/v1/models/status (Model Status)](#endpoint-3-get-apiv1modelsstatus-model-status)
   - [GET /api/v1/capabilities (Capabilities)](#endpoint-4-get-apiv1capabilities-capabilities)
   - [POST /api/v1/change-detection (Bi-temporal Change Detection)](#endpoint-5-post-apiv1change-detection-bi-temporal-change-detection)
10. [Hardware, Modality & Performance Considerations](#10-hardware-modality--performance-considerations)
11. [Client State Management & Error Guidance](#11-client-state-management--error-guidance)

---

## 1. General Overview

The Change Detection service compares two aligned optical satellite images of the same place, taken on
different dates, and reports what changed and where. It follows the same conventions as the SatQuery API
(routes under `/api/v1`, a `success` flag in every response, one error format), so a frontend can treat both
services alike.

- **Model:** a Siamese ResNet-18 with a skip-connection decoder. Two copies of one ImageNet-pretrained
  ResNet-18 (shared weights) look at the before and after image. Their feature maps are subtracted at four
  detail levels, and the decoder turns the differences into a per-pixel changed / unchanged map.
- **Training data:** LEVIR-CD+ (cut into native-size 256x256 tiles) plus 4,000 pairs of SYSU-CD.
- **Accuracy:** F1 of about 0.63 on LEVIR-CD+ and about 0.67 on SYSU-CD at the default threshold of 0.7. The
  threshold was chosen by looking at test scores, so these figures are slightly optimistic.
- **Tiled inference:** images of any size are cut into overlapping 256x256 windows, predicted window by
  window, and stitched back together.
- **Outputs:** a plain-English description, a confidence value, a red-highlighted overlay image, an optional raw
  mask, and an execution trace.

---

## 2. Base URLs & Environment Setup

| Environment | Base URL | Notes |
| :--- | :--- | :--- |
| **Local Development** | `http://localhost:8000` | Use `--port 8001` if the main SatQuery API already runs on port `8000` |
| **Local Docker / Container** | `http://0.0.0.0:8000` | Accessible within the container network or a bridged host |
| **Cloud / Deployed** | `https://api.satquery.yourdomain.com` | Placeholder. Production reverse proxy (e.g. Nginx, Cloudflare) |

Status checks exist at `/` and `/health`. All other endpoints are prefixed with `/api/v1`.

**Start the server**

```bash
pip install -r requirements.txt
CHANGE_DETECTOR_WEIGHTS=change_detector.pth uvicorn api:app --host 0.0.0.0 --port 8000
```

On Windows Command Prompt, run `set CHANGE_DETECTOR_WEIGHTS=change_detector.pth` first, then the `uvicorn` line.
The model is loaded once at start-up.

**Settings** (environment variables, all optional)

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `CHANGE_DETECTOR_WEIGHTS` | `change_detector.pth` | Path to the trained weights |
| `CHANGE_DETECTOR_THRESHOLD` | `0.7` | Default certainty cut-off, used when a request sends no `threshold` |
| `MAX_UPLOAD_MB` | `25` | Largest accepted image file in MB |
| `CORS_ORIGINS` | the four local React / Vite origins | Comma-separated list of allowed web origins |

---

## 3. Authentication & Security

- **Current Authentication:** None required (open API for frontend prototyping and integration).
- **Environment Protection:** Filesystem paths and private environment variables are never exposed in
  responses. A failure to load the weights is reported as a short generic message and written to the server log.
- **Inference Lock:** Requests are processed one at a time through a thread-safe lock, so concurrent requests
  wait in a queue. This protects GPU memory. If the GPU still runs out of memory, the API returns `503`.
- **Temporary Files:** Uploaded images are stored in a temporary folder and deleted after each request.

---

## 4. CORS Configuration

CORS is configured with the `CORS_ORIGINS` environment variable.

Default permitted development origins:
- `http://localhost:3000` (React Create-React-App default)
- `http://localhost:5173` (Vite / React default)
- `http://127.0.0.1:3000`
- `http://127.0.0.1:5173`

For a frontend on a different port or host (e.g. `http://localhost:8080`), set the variable before starting the server:
```bash
CORS_ORIGINS="http://localhost:8080,http://localhost:5173" uvicorn api:app --port 8000
```

---

## 5. Upload Size Limits & Supported Formats

- **Maximum Upload File Size:** **25 MB per image** (configurable via `MAX_UPLOAD_MB`). Larger files return
  HTTP `413 Payload Too Large`. Large GeoTIFFs may need a higher limit.
- **Supported File Formats:**
  - Standard Web Images: `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`
  - Satellite Rasters: `.tif`, `.tiff` (optical)
- **Image requirements:**
  - Both images must have the **same width and height** and cover the **same area** (aligned).
  - Optical imagery only. SAR (Sentinel-1 radar) images are **not supported** by this service.
  - Any image size works. Very large images take longer because more windows are predicted.
  - The model was trained on imagery at roughly 0.5 m per pixel. Much coarser or finer images are less accurate.
- **Automatic Preprocessing:**
  - Standard images are scaled from 0-255 to 0-1.
  - GeoTIFF files: the first three bands are used, and a single-band image is repeated to three bands. 16-bit and
    float images are rescaled using the 2%-98% percentile range computed from **both images together**, so a real
    brightness difference between the two dates is kept.
  - Georeferencing in a GeoTIFF is ignored.

---

## 6. Output Conventions

- **Pixel grid:** results are in the pixel grid of the uploaded images. Origin `(0, 0)` is the top-left corner.
  The output has no map coordinates.
- **`percent_changed`:** the share of pixels flagged as changed, in percent.
- **`overlay_png_base64`:** a PNG of the **after** image with changed pixels in semi-transparent red and the
  title "Detected changes (red)". Images with a side longer than about 1500 px are shrunk for the overlay.
- **`mask_png_base64`** (only when `include_mask=true`): a single-channel PNG at the full input size.
  `255` = changed, `0` = unchanged.
- **`confidence`:** the average model certainty over the pixels flagged as changed. It is always at least the
  threshold when something is flagged, and `0.0` when nothing is. Treat it as a relative signal, not a
  calibrated probability.
- **`description`:** plain-English text made by rules (not a language model): size of the change, the part of
  the image where the largest region sits (north / south, west / east), and the number of regions.

> [!TIP]
> To show the overlay in a web page: `<img src="data:image/png;base64,{overlay_png_base64}" alt="Detected changes" />`

---

## 7. Error Handling & Response Standard

All errors conform to the same JSON schema as the SatQuery API:

```json
{
  "success": false,
  "error": "Short description of the error",
  "detail": "Detailed explanation or validation error array"
}
```

### Standard HTTP Status Codes

| Code | Meaning | Typical Trigger |
| :--- | :--- | :--- |
| `200 OK` | Request Succeeded | Normal successful inference or status check |
| `400 Bad Request` | Client Error | Invalid `threshold`, unsupported file type, empty file, images of different sizes, corrupted image |
| `413 Payload Too Large` | Size Limit Exceeded | An uploaded file is larger than `MAX_UPLOAD_MB` |
| `422 Unprocessable Content` | Validation Error | Missing `before` or `after` form field, or a `threshold` that is not a number |
| `500 Internal Server Error` | Unexpected Error | Failure inside the model or server that was not anticipated |
| `503 Service Unavailable` | Resource Exhaustion | Model not loaded or GPU CUDA Out-Of-Memory (OOM) |

---

## 8. Interactive Documentation (Swagger UI)

FastAPI generates interactive OpenAPI documentation:
- **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
  *(Allows uploading two images, adjusting the threshold, and viewing the response in the browser)*
- **ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **Raw OpenAPI Schema:** [http://localhost:8000/openapi.json](http://localhost:8000/openapi.json)

---

## 9. Implemented Endpoints

---

### Endpoint 1: `GET /` (Root Service Check)

- **HTTP Method:** `GET`
- **URL Path:** `/`
- **Purpose:** Quick liveness probe to verify that the server is online.
- **Request Format:** None (no body or query parameters).
- **Service Used:** Core API framework.
- **Partial Results:** No.

#### Example Request
```bash
curl -X GET http://localhost:8000/
```

#### Example Response (HTTP 200)
```json
{
  "status": "ok",
  "service": "SatQuery Change Detection API",
  "version": "1.0.0"
}
```

---

### Endpoint 2: `GET /health` (System Health)

- **HTTP Method:** `GET`
- **URL Path:** `/health`
- **Purpose:** Health check verifying the API is running and the change detection model is loaded.
- **Request Format:** None.
- **Service Used:** Change detection model (`api.py`).
- **Partial Results:** No.

#### Example Request
```bash
curl -X GET http://localhost:8000/health
```

#### Example Response (HTTP 200 - Illustrative)
```json
{
  "status": "healthy",
  "api": "healthy",
  "device": "cuda",
  "change_detection": {
    "status": "ready",
    "details": "Siamese ResNet-18 change detector active",
    "default_threshold": 0.7
  }
}
```

If the weights failed to load, `status` is `"unhealthy"`, `change_detection.status` is `"unavailable"`, and
`details` holds a short reason. The server keeps running in that case, and the change detection endpoint
returns `503`.

---

### Endpoint 3: `GET /api/v1/models/status` (Model Status)

- **HTTP Method:** `GET`
- **URL Path:** `/api/v1/models/status`
- **Purpose:** Tells the frontend whether the model is loaded, how it was trained, which operations it supports, and any initialization error.
- **Request Format:** None.
- **Service Used:** Change detection model.
- **Partial Results:** No.

#### Example Request
```bash
curl -X GET http://localhost:8000/api/v1/models/status
```

#### Example Response (HTTP 200 - Illustrative)
```json
{
  "success": true,
  "models": {
    "change_detection": {
      "model_identifier": "Siamese ResNet-18 with skip-connection decoder",
      "loaded": true,
      "training_status": "TRAINED",
      "is_finetuned": true,
      "device": "cuda",
      "supported_operations": ["change_detection"],
      "notes": "ImageNet-pretrained ResNet-18 backbone fine-tuned with a new decoder on LEVIR-CD+ (native 256x256 tiles) and 4000 SYSU-CD pairs. Optical imagery only.",
      "initialization_error": null
    }
  }
}
```

---

### Endpoint 4: `GET /api/v1/capabilities` (Capabilities)

- **HTTP Method:** `GET`
- **URL Path:** `/api/v1/capabilities`
- **Purpose:** Advertises supported image types, operations, the output convention, and the limitations of the service.
- **Request Format:** None.
- **Service Used:** Core backend capabilities catalog.
- **Partial Results:** No.

#### Example Request
```bash
curl -X GET http://localhost:8000/api/v1/capabilities
```

#### Example Response (HTTP 200)
```json
{
  "success": true,
  "supported_modalities": [
    "Optical satellite imagery (RGB PNG, JPEG, WEBP, BMP)",
    "Optical GeoTIFF (first 3 bands used, 16-bit and float rescaled by 2%-98% stretching)"
  ],
  "supported_operations": ["bi_temporal_change_detection"],
  "model_architectures": {
    "change_detection": "Siamese ResNet-18 with skip-connection decoder",
    "inference": "Overlapping 256x256 sliding window (stride 128), predictions averaged"
  },
  "default_threshold": 0.7,
  "output_convention": "pixel grid of the input image; no georeferencing in the output",
  "limitations": [
    "Optical images only. SAR (radar) images are not supported.",
    "The two images must be the same size and aligned.",
    "Built for urban change (buildings, roads). Floods, forests and farmland are untested.",
    "Trained at roughly 0.5 m per pixel; much coarser or finer imagery is less accurate.",
    "Concurrent requests are queued through an inference lock to protect memory."
  ]
}
```

---

### Endpoint 5: `POST /api/v1/change-detection` (Bi-temporal Change Detection)

- **HTTP Method:** `POST`
- **URL Path:** `/api/v1/change-detection`
- **Purpose:** Compares an earlier image and a later image of the same area and returns what changed and where.
- **Request Format:** `multipart/form-data`
- **Service Used:** Siamese ResNet-18 change detector (`api.py`).
- **Partial Results:** No.

#### Request Parameters (Form Data)

| Field | Type | Required | Validation Rules | Description |
| :--- | :--- | :--- | :--- | :--- |
| `before` | `File (Binary)` | **Yes** | Allowed: `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`. Max 25MB. | The earlier image. |
| `after` | `File (Binary)` | **Yes** | Same formats and limit. Must have the same width and height as `before`. | The later image of the same area. |
| `threshold` | `Float` | No | Range: `[0.0, 1.0]`. Default: `0.7` (`CHANGE_DETECTOR_THRESHOLD`). | Certainty cut-off. A pixel counts as changed when the model's certainty is above it. Use `0.7` unless you are experimenting. |
| `include_mask` | `Boolean` | No | `true` or `false`. Default: `false`. | If `true`, the response includes the raw change mask as a PNG. |

#### Example cURL Request
```bash
curl -X POST http://localhost:8000/api/v1/change-detection \
  -F "before=@before.png;type=image/png" \
  -F "after=@after.png;type=image/png" \
  -F "threshold=0.7" \
  -F "include_mask=true"
```

#### Example Response (HTTP 200 - Illustrative)
```json
{
  "success": true,
  "description": "Change detected in a large area (12.7% of the image), mainly in the south-east part. 260 separate change region(s) found.",
  "confidence": 0.949,
  "num_regions": 260,
  "percent_changed": 12.7,
  "overlay_png_base64": "iVBORw0KGgoAAAANSUhEUgAA...",
  "mask_png_base64": "iVBORw0KGgoAAAANSUhEUgAA...",
  "trace": {
    "task": "change_detection",
    "model": "Siamese ResNet-18 with skip-connection decoder",
    "weights": "change_detector.pth",
    "threshold": 0.7,
    "tile_size": 256,
    "tile_stride": 128,
    "device": "cuda",
    "image_size": [1024, 1024],
    "seconds": 2.4103
  },
  "processing_time_seconds": 2.6871
}
```

| Field | Type | Description |
| :--- | :--- | :--- |
| `success` | boolean | Always `true` in a successful response |
| `description` | string | Rule-based plain-English summary of the change |
| `confidence` | number (0 to 1) | Average certainty over the flagged pixels (see [Output Conventions](#6-output-conventions)) |
| `num_regions` | integer | Number of separate connected changed regions, including very small ones |
| `percent_changed` | number | Share of pixels flagged as changed, in percent |
| `overlay_png_base64` | string | Base64 PNG: the after image with changes in red |
| `mask_png_base64` | string or null | Base64 PNG mask, only when `include_mask=true`, otherwise `null` |
| `trace` | object | What ran and with which settings, for the execution trace |
| `processing_time_seconds` | number | Total request time, including file handling |

**`trace` object**

| Field | Type | Description |
| :--- | :--- | :--- |
| `task` | string | Always `"change_detection"` |
| `model` | string | Model name |
| `weights` | string | Weights file used |
| `threshold` | number | Threshold applied to this request |
| `tile_size` | integer | Window size in pixels (`256`) |
| `tile_stride` | integer | Step between windows in pixels (`128`) |
| `device` | string | `"cuda"` or `"cpu"` |
| `image_size` | `[integer, integer]` | `[height, width]` of the input images in pixels |
| `seconds` | number | Time spent on the prediction itself |

#### Handling Results with No Change
When nothing is flagged, the response is still successful:
```json
{
  "success": true,
  "description": "No significant change detected between the two images.",
  "confidence": 0.0,
  "num_regions": 0,
  "percent_changed": 0.0,
  "overlay_png_base64": "iVBORw0KGgoAAAANSUhEUgAA...",
  "mask_png_base64": null,
  "trace": {
    "task": "change_detection",
    "model": "Siamese ResNet-18 with skip-connection decoder",
    "weights": "change_detector.pth",
    "threshold": 0.7,
    "tile_size": 256,
    "tile_stride": 128,
    "device": "cuda",
    "image_size": [512, 512],
    "seconds": 0.5120
  },
  "processing_time_seconds": 0.6034
}
```

#### Possible Error Responses

Example (HTTP 400):
```json
{
  "success": false,
  "error": "Bad request",
  "detail": "Images must be the same size and aligned, got (3, 1024, 1024) vs (3, 512, 512)"
}
```

- **400 Bad Request:** `'threshold' must be between 0.0 and 1.0.`, unsupported file type, empty file
  (`'before' is an empty file.`), images of different sizes, or unreadable images
  (`Could not read the image files. They may be corrupted.`).
- **413 Payload Too Large:** a file exceeds the size limit (`'before' is larger than 25 MB.`).
- **422 Unprocessable Content:** `before` or `after` is missing, or `threshold` is not a number. `detail` is the
  validation error array.
- **500 Internal Server Error:** an unexpected failure (`Unexpected error while processing the request.`).
- **503 Service Unavailable:** the model is not loaded, or the GPU ran out of memory
  (`The GPU ran out of memory. Try a smaller image or retry.`).

---

## 10. Hardware, Modality & Performance Considerations

1. **Hardware:**
   - **GPU (CUDA):** recommended. The model is small (ResNet-18, about 45-50 MB of weights), so a modest GPU such
     as a Colab T4 is enough.
   - **CPU Fallback:** the model also runs on CPU, only slower. Time grows with image size, because a large image is
     cut into many overlapping windows. CPU speed has not been benchmarked yet, so test with your real images.
   - **Out-of-Memory Protection:** if CUDA memory runs out, the backend clears the GPU cache and returns a clean
     `503 Service Unavailable`.
2. **Optical vs. SAR:**
   - **Optical images (RGB):** supported.
   - **GeoTIFF:** the first three bands are used as RGB, and a single-band image is repeated to three bands. Band
     choice for multi-spectral data (such as Sentinel-2 bands 4, 3, 2) is not automatic. Send an RGB composite or
     reorder the bands first.
   - **SAR (Sentinel-1):** not supported. The model has never seen radar imagery.
3. **Resolution:** training data was at roughly 0.5 m per pixel. Imagery at a very different resolution will be
   less accurate.
4. **Requests are queued:** requests run one at a time, so the second of two simultaneous requests waits for the
   first.

---

## 11. Client State Management & Error Guidance

### Recommended Frontend State Machine:
1. **Idle:** two images selected (before and after, same area and size).
2. **Uploading & Inferring:** disable the submit button, render an animated spinner or progress indicator.
3. **Success:** show the overlay image, the description, the confidence, and `percent_changed`.
4. **Error:** display the message from the response `error` and `detail` fields. If the status is `503`, offer a
   "Retry" button.

### Minimal React / JavaScript example
```js
const form = new FormData();
form.append("before", beforeFile);   // File objects from <input type="file">
form.append("after", afterFile);

const res = await fetch(`${API_URL}/api/v1/change-detection`, { method: "POST", body: form });
const data = await res.json();
if (!data.success) throw new Error(`${data.error}: ${data.detail}`);

const overlaySrc = `data:image/png;base64,${data.overlay_png_base64}`;
// data.description, data.confidence, data.percent_changed, data.trace
```

### Notes for the router / gateway
`description`, `confidence`, `overlay_png_base64` and `trace` map onto the project's required outputs (text
answer, confidence, visual evidence, execution trace). The gateway can copy `trace` into its own execution log
and add the task it detected and the endpoint it called.
