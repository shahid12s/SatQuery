# SatQuery AI — Frontend

Modern React + Vite + Tailwind CSS frontend for **SatQuery AI**, a multimodal satellite Earth observation platform supporting Sentinel-1 SAR, Sentinel-2 Optical, zero-shot Grounding DINO object bounding boxes, DFC/SEN12MS land-cover statistics, and temporal Change Detection workflows.

---

## Tech Stack

- **React 19** + **Vite 6**
- **Tailwind CSS v4** (`@tailwindcss/vite`)
- **React Router v7**
- **Lucide React** icons

---

## Pages Implemented

1. **Login (`/login`)**: Frontend-only development authentication flow with email/password validation, show/hide toggle, remember-me option, and forgot-password notice. Ready for future FastAPI + MySQL auth.
2. **Signup (`/signup`)**: Registration UI with full name, email, password strength indicator, confirm password validation, and zero browser password persistence.
3. **Dashboard (`/dashboard`)**: Welcome overview, New Analysis actions (SAR, Optical, SAR + Optical, Change Detection), live/demo model availability cards, and supported imagery reference. Zero analysis history is displayed.
4. **Image Upload (`/upload`)**: Drag-and-drop and Browse Files interface across four modes (`Optical`, `SAR`, `SAR + Optical` future-integration layout, and `Change Detection` Before/After uploaders) with 25 MB validation matching the backend limit.
5. **AI Analysis Workspace (`/workspace`)**: Interactive satellite chatbot with suggested questions, scaled Grounding DINO bounding-box overlay (`[x_min, y_min, x_max, y_max]`, top-left origin), land-cover percentage bars, and a Before/After comparison slider for the Change Detection Workspace.
6. **Agentic Router (`/router`)**: 5-stage visual routing pipeline, interactive demonstration scenario inspector, four core model/service cards, and the independent **Change Detection Agent** card.
7. **Settings (`/settings`)**: Toggle between Demo UI Mode and Live FastAPI Backend, configure `VITE_API_BASE_URL`, adjust Grounding DINO confidence threshold, test `/health`, and clear active session memory.

---

## Running Locally

```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173).

To create a production build:

```bash
npm run build
```

---

## Connecting to the Existing FastAPI Backend

1. Start the FastAPI server from the repository root:
   ```bash
   uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```
2. In `frontend/.env`, set:
   ```ini
   VITE_API_BASE_URL=http://localhost:8000
   VITE_DEMO_MODE=false
   ```
   *(Or toggle **Demo Mode** off from the top navbar or Settings page.)*

### Compatible Backend Endpoints

- `GET /health` & `GET /api/v1/health`
- `GET /api/v1/models/status`
- `GET /api/v1/capabilities`
- `POST /api/v1/analyze` (`multipart/form-data`: `image`, `question`)
- `POST /api/v1/detect` (`multipart/form-data`: `image`, `text_prompt`, `confidence_threshold`)
- `POST /api/v1/analyze-and-detect` (`multipart/form-data`: `image`, `question`, `text_prompt`, `confidence_threshold`)
- `POST /api/v1/land-cover` (`multipart/form-data`: `image`)

---

## Privacy & Ephemeral Session Policy

- No Analysis History page or recent activity list.
- No `localStorage` or `sessionStorage` persistence for images, conversations, or credentials.
- Active images and chat messages live solely in React memory (`AnalysisContext`) and are cleared on **End Session** or **Logout**.
