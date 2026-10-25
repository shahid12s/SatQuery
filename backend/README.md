# SatQuery Backend Service

Production-ready FastAPI backend for **SatQuery**, a multimodal satellite Earth observation and natural-language question answering platform.

---

## 🛰️ Architecture Overview

The backend integrates two specialized vision-language models with geospatial raster processing:

1. **Qwen3-VL-4B-Instruct (PEFT-LoRA)**:
   - Evaluates natural-language queries against satellite imagery.
   - Fine-tuned with LoRA (Rank 16, Alpha 32) on authentic Sentinel-2 optical imagery with verified IEEE GRSS DFC 2020 ground-truth land-cover distributions.
   - Employs strict token-level causal loss masking (`-100` on prompt & visual tokens).

2. **Grounding DINO Tiny (Certified Zero-Shot)**:
   - Localizes discrete structural objects and natural features based on text prompts.
   - Status: **PRETRAINED ZERO-SHOT**. An audit of the DFC 2020 / SEN12MS dataset confirmed that it provides pixel-level semantic rasters rather than bounding boxes. Per project safety policy, synthetic dummy coordinates were rejected to prevent detector corruption.

3. **Geospatial Raster Preprocessing**:
   - Implements 2%–98% cumulative contrast stretching across multi-spectral (Sentinel-2 B4, B3, B2) and synthetic aperture radar (Sentinel-1 SAR VV/VH) rasters.
   - Analyzes verified DFC land-cover rasters into certified class percentages (classes 1–10: Forest, Shrubland, Savanna, Grassland, Wetlands, Croplands, Urban, Snow/Ice, Barren Land, Water Bodies).

---

## 📁 Directory Structure

```
backend/
├── main.py                     # FastAPI application setup, middleware, and lifecycle
├── core/
│   ├── __init__.py
│   └── config.py               # Pydantic Settings configuration from .env
├── api/
│   ├── __init__.py
│   ├── router.py               # Root API router
│   └── v1/
│       ├── __init__.py
│       ├── router.py           # V1 endpoint aggregator
│       └── endpoints/
│           ├── __init__.py
│           ├── health.py       # /, /health, /api/v1/models/status, /api/v1/capabilities
│           ├── analyze.py      # POST /api/v1/analyze (Qwen VQA)
│           ├── detect.py       # POST /api/v1/detect (Grounding DINO)
│           ├── analyze_and_detect.py # POST /api/v1/analyze-and-detect (Combined)
│           └── land_cover.py   # POST /api/v1/land-cover (DFC Raster Statistics)
├── schemas/
│   ├── __init__.py
│   ├── common.py               # BoundingBox, DetectionItem, ErrorResponse
│   ├── health.py               # HealthResponse, ModelInfo, CapabilitiesResponse
│   ├── analyze.py              # AnalyzeResponse
│   ├── detect.py               # DetectResponse
│   ├── analyze_and_detect.py   # AnalyzeAndDetectResponse
│   └── land_cover.py           # LandCoverResponse
├── services/
│   ├── __init__.py
│   ├── model_manager.py        # Singleton orchestrator with thread-safe inference lock
│   ├── qwen_service.py         # Qwen3-VL base model + LoRA adapter loader & VQA
│   ├── dino_service.py         # Grounding DINO loader & object localization
│   └── landcover_service.py    # GeoTIFF raster ground-truth calculator
├── utils/
│   ├── __init__.py
│   ├── exceptions.py           # Custom HTTP exceptions and handlers
│   └── image_utils.py          # Format validation, PIL loader, 2%-98% contrast stretch
├── tests/
│   ├── __init__.py
│   ├── conftest.py             # Pytest fixtures and sub-millisecond model mocks
│   ├── test_health.py          # Tests for health and status endpoints
│   ├── test_analyze.py         # Tests for Qwen VQA endpoint
│   ├── test_detect.py          # Tests for Grounding DINO detection endpoint
│   ├── test_analyze_and_detect.py # Tests for combined endpoint
│   ├── test_land_cover.py      # Tests for GeoTIFF raster statistics
│   ├── test_validation_and_errors.py # Tests for error responses and OOM handling
│   └── test_real_models_integration.py # Real weights integration test
├── pytest.ini                  # Pytest configuration
├── requirements.txt            # Python dependencies
├── .env.example                # Configurable environment template
└── README.md                   # Backend documentation
```

---

## ⚙️ Installation & Setup

### 1. Prerequisites
- Python 3.10 or 3.11
- CUDA GPU with >=12 GB VRAM strongly recommended for full model inference; CPU execution supported for testing and lightweight endpoints.

### 2. Create Virtual Environment
```bash
# From workspace root
python -m venv .venv

# Activate on Windows PowerShell:
.venv\Scripts\Activate.ps1

# Activate on Linux/macOS:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r backend/requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp backend/.env.example .env
```
Adjust the settings if your model checkpoints or frontend origins differ:
```ini
CORS_ORIGINS="http://localhost:3000,http://localhost:5173"
QWEN_ADAPTER_PATH="outputs/qwen_lora_adapter"
DEVICE="auto"
LOAD_MODELS_ON_STARTUP=false
```

---

## 🚀 Running the Server

Start the FastAPI application using `uvicorn`:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Once running:
- **Interactive Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc Interactive Docs**: [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **Root Service Check**: [http://localhost:8000/](http://localhost:8000/)
- **Health Check**: [http://localhost:8000/health](http://localhost:8000/health)

---

## 🧪 Testing

### Running Unit Tests (Mocked Models — 0.6s)
Fast unit tests mock expensive model weights so tests run offline in seconds:
```bash
pytest -c backend/pytest.ini backend/tests/ -v -k "not integration"
```

### Running Real-Model Integration Test
To verify inference against actual saved checkpoints and an authentic satellite image from `ft_dataset/images`:
```bash
pytest -c backend/pytest.ini backend/tests/test_real_models_integration.py -v
```
*(Automatically skips if CUDA GPU or required weights are not detected).*

---

## 📘 API & Frontend Integration Documentation

- **Complete API Reference**: See [`API_DOCUMENTATION.md`](../API_DOCUMENTATION.md) for full endpoint specifications, request/response schemas, error status codes, and coordinate conventions.
- **Frontend Integration Guide**: See [`FRONTEND_INTEGRATION.md`](../FRONTEND_INTEGRATION.md) for copy-paste JavaScript/React examples using `fetch()`, `FormData`, and HTML5 Canvas bounding-box drawing.
