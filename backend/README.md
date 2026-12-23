# SatQuery Backend

Minimal FastAPI backend for **SatQuery AI**, providing multimodal satellite image analysis using pretrained **Qwen3-VL-4B-Instruct** (with optional LoRA adapter) and **Grounding DINO Tiny**, plus Sentinel-1 SAR / Sentinel-2 GeoTIFF preprocessing and DFC land-cover raster statistics.

## Structure

```text
backend/
├── main.py              # FastAPI app, middleware, exception handlers, and router registration
├── routes/
│   ├── grounding.py     # Frontend-compatible Grounding DINO and combined analysis routes
│   └── sar_optical.py   # SAR / optical GeoTIFF preprocessing and Grounding DINO route
├── models.py            # QwenService, GroundingDinoService, LandCoverService, ModelManager
├── image_utils.py       # Upload validation, 2%-98% SAR/Optical GeoTIFF stretching, DFC stats
├── schemas.py           # Pydantic request/response schemas
├── config.py            # Pydantic Settings loaded from .env
├── requirements.txt     # Python dependencies
├── pytest.ini           # Pytest configuration
├── .env.example         # Environment variable template
└── tests/
    └── test_api.py      # Unit tests + 1 optional GPU integration test
```

## Running the Server

```powershell
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

- Swagger UI: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

## Image Analysis Routes

- `POST /api/v1/analyze` handles natural-language image questions with Qwen3-VL.
- `POST /api/v1/detect` handles the frontend's text-prompted object grounding workflow.
- `POST /api/v1/analyze-and-detect` combines Qwen3-VL answers and Grounding DINO detections.
- `POST /api/v1/sar-optical/detect` accepts Sentinel-1 / Sentinel-2 GeoTIFFs, preprocesses their bands, and passes the resulting RGB image to Grounding DINO. The frontend-compatible `/detect` route also accepts GeoTIFF uploads.
- `POST /api/v1/land-cover` computes statistics from classification-mask GeoTIFFs.

## Running Tests

```powershell
pytest -c backend/pytest.ini backend/tests/ -v -k "not integration"
```
