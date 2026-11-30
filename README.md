# PancreaAI — Pancreatic Tumour Detection & Clinical Decision Support

PancreaAI is a split **Flask REST Backend + Thin Flask UI Frontend** web platform for pancreatic CT scan screening, tumour localisation and segmentation, explainable feature analysis, clinical RAG + LLM guidance, nearby specialist hospital discovery, and downloadable PDF reporting.

> **Medical Disclaimer:** PancreaAI is a research and educational decision-support tool. It is **not** a certified medical device, medical diagnosis, or treatment prescription. Always review findings with a qualified radiologist or clinician.

---

## Architecture

```text
pancreaAI/
├── backend/                        # Standalone Flask ML + Clinical REST API (port 5000)
│   ├── app.py                      # API routes, CORS, upload validation, startup model/RAG init
│   ├── clinical_service.py         # Risk assessment, RAG retrieval, LLM guidance & hospital search
│   ├── models/                     # ResNet-18 classifier, Swin localizer, nnU-Net segmenter
│   ├── preprocessing/              # DICOM (.dcm), NIfTI (.nii/.nii.gz), PNG/JPG preprocessing
│   ├── inference/predict_pipeline.py # Ensemble inference + startup HF Hub weight downloader
│   ├── recommendation/             # OpenStreetMap Overpass + Nominatim & PancreaAI hospital ranking
│   ├── rag/                        # Local clinical guidance corpus + optional SentenceTransformer/FAISS
│   ├── llm/                        # Optional Gemini structured guidance + offline-safe fallback
│   ├── utils/                      # Risk/confidence engines, XAI summaries, ReportLab PDF builder
│   ├── database/                   # Supabase / PostgreSQL connection pool + in-memory fallback
│   ├── generate_explanation_pdf.py # Architecture explanation PDF generator (/api/report/explanation)
│   ├── generate_steps_pdf.py       # Upload pipeline steps PDF generator (/api/report/steps)
│   ├── datasets/                   # thresholds.json + training metrics (.pth weights hosted externally)
│   ├── scripts/                    # Offline calibration & training scripts
│   ├── tests/                      # Unit tests (test_clinical_support.py) & smoke helper
│   ├── requirements.txt
│   └── .env.example
│
├── frontend/                       # Thin Flask UI server (port 5001) — zero ML/DB/RAG imports
│   ├── app.py                      # UI page routes + same-origin HTTP/PDF proxy routes
│   ├── api_client.py               # Single BackendAPIClient configured via API_BASE_URL
│   ├── templates/                  # base.html, index.html, upload.html, history.html, dashboard.html, error.html
│   ├── requirements.txt
│   └── .env.example
│
├── .gitignore
└── .dockerignore
```

---

## Model Weights (External Hosting)

Trained PyTorch checkpoints exceed GitHub's 100 MB file limit (`resnet18_classifier.pth` ~123.6 MB, `swin_localizer.pth` ~105.9 MB, `nnunet_segmenter.pth` ~31.0 MB) and are excluded from Git tracking via `.gitignore`.

On startup, `initialize_models()` in `backend/inference/predict_pipeline.py` checks `backend/datasets/trained_models/`. If any weight file is missing locally and `AUTO_DOWNLOAD_MODELS=true`, it automatically downloads them once at startup using either:
- **Hugging Face Hub repo:** set `HF_MODEL_REPO_ID=<username>/<repo>` (plus `HF_MODEL_REVISION=main` and optional `HF_TOKEN` for private repos), or
- **Direct per-file URLs:** `CNN_MODEL_URL`, `SWIN_MODEL_URL`, `NNUNET_MODEL_URL`.

---

## Local Setup & Running Both Services

### 1. Start the Backend (`http://127.0.0.1:5000`)

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # On Windows PowerShell: Copy-Item .env.example .env
```

Edit `backend/.env`:
- Set a strong `SECRET_KEY` (required when `FLASK_DEBUG=0`).
- Set `CORS_ALLOWED_ORIGINS=http://localhost:5001,http://127.0.0.1:5001`.
- Set `HF_MODEL_REPO_ID` (or place the three `.pth` files into `backend/datasets/trained_models/`).
- Optionally configure `SUPABASE_URL`, `SUPABASE_KEY`, `DATABASE_URL` (leave empty to use the built-in in-memory fallback) and `GEMINI_API_KEY` (leave empty to use the offline educational fallback).

Run the backend:
```bash
python app.py
```

### 2. Start the Frontend (`http://127.0.0.1:5001`)

Open a second terminal:
```bash
cd frontend
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # On Windows PowerShell: Copy-Item .env.example .env
```

Edit `frontend/.env`:
- `API_BASE_URL=http://127.0.0.1:5000`
- `PORT=5001`
- Set a strong `SECRET_KEY` (required when `FLASK_DEBUG=0`).

Run the frontend:
```bash
python app.py
```

Open **http://127.0.0.1:5001** in your browser.

---

## Running Backend Tests

```bash
cd backend
pytest -v tests/test_clinical_support.py
```

---

## Backend REST API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service readiness, loaded models & RAG document count |
| `POST` | `/api/predict` | Validated CT scan upload -> prediction, confidence, visuals, clinical guidance & DB save |
| `POST` | `/api/analysis` | Asynchronous analysis job submission (`GET /api/analysis/<job_id>` to poll) |
| `GET` / `POST` | `/api/hospitals` | Location-based specialist hospital discovery & ranking |
| `POST` | `/api/location` | City geocoding / GPS reverse geocoding |
| `GET` | `/api/history` | List analysed scans |
| `GET` | `/api/scan/<id>` | Fetch single scan record |
| `GET` | `/api/stats` | Aggregate analytics for the Doctor Dashboard |
| `GET` | `/api/report/<id>` | Download multi-page PDF report for a scan |
| `GET` | `/api/report/explanation` | Download plain-English architecture PDF |
| `GET` | `/api/report/steps` | Download upload workflow steps PDF |

All frontend `/api/*` and PDF downloads proxy server-side via `frontend/api_client.py` so the browser only communicates with the frontend origin.

---

## Deployment Notes (Render / Railway / Hugging Face Spaces)

1. **Upload weights:** Upload `resnet18_classifier.pth`, `swin_localizer.pth`, and `nnunet_segmenter.pth` to a Hugging Face Hub repository.
2. **Deploy Backend (`backend/`):**
   - Start command (Linux):
     ```bash
     gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
     ```
     *(Use `--workers 1` so PyTorch weights are loaded once in memory rather than duplicated per worker.)*
   - Environment variables: `SECRET_KEY`, `FLASK_DEBUG=0`, `HF_MODEL_REPO_ID`, `CORS_ALLOWED_ORIGINS=<your-frontend-url>`, plus optional `SUPABASE_*`, `DATABASE_URL`, `GEMINI_API_KEY`, `HF_TOKEN`.
3. **Deploy Frontend (`frontend/`):**
   - Start command (Linux):
     ```bash
     gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --threads 4 --timeout 120
     ```
   - Environment variables: `SECRET_KEY`, `FLASK_DEBUG=0`, `API_BASE_URL=<your-backend-url>`.
