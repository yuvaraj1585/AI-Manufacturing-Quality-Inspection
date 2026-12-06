# AI Manufacturing Quality Inspection Platform

**Version:** `0.3.0`  
**Stack:** React · Vite · FastAPI · Python · SQLite · PyTorch · Ultralytics YOLO

An end-to-end **multi-product computer vision quality inspection platform** for manufacturing. Each manufactured product maintains its own independent defect categories, datasets (uploaded image batches or pre-split filesystem datasets), annotations, trained YOLO classification models, evaluation reports, and live inspection history.

---

## 1. Project Objectives

1. Support **multi-product quality inspection** from one unified platform without mixing categories, datasets, models, or history across products.
2. Enforce **leakage-safe dataset management** (grouped by `sample_id` and SHA-256 hash) so photos of the same physical part never leak across train/validation/test splits.
3. Provide **whole-image AI classification** (`GOOD` / `DEFECTIVE` or product-specific classes) using Ultralytics YOLO classification (`yolov8*-cls`, `yolo26n-cls`) with reproducible training runs, validation/test evaluation tracking, model activation, and rollback.
4. Keep raw datasets and trained model weights **immutable and safely separated** from source code.

---

## 2. Main Features

| Area | Status | Details |
|---|---|---|
| **Multi-product management** | Implemented | Create/edit/delete products (SKU, description, photo upload/URL), independent per-product defect categories, protected default `OK (Good)` category, product detail overview. |
| **Dataset management** | Implemented | Uploaded image batches + read-only filesystem dataset registration/sync (`<split>/<class>/<image>`), split & class breakdown, consistency checks, validation reports, YOLO ZIP export. |
| **Image upload & gallery** | Implemented | Single/batch JPG/JPEG/PNG/WEBP uploads with PIL decode verification, SHA-256 duplicate flagging, `sample_id` grouping, filterable/sortable paginated gallery, safe filesystem thumbnails, OK/NG & bounding-box annotation editor. |
| **Model training & registry** | Implemented | Background YOLO classification training (`yolov8n-cls`, `yolov8s-cls`, `yolov8m-cls`, `yolov8l-cls`, `yolov8x-cls`, `yolo26n-cls`), live epoch progress, loss/accuracy charts, model registration, activation, deactivation, rollback, side-by-side comparison. |
| **Model evaluation & analytics** | Implemented | Reads training curves (`results.csv`) and independent test reports (`evaluation_results.json`), displays confusion matrices, precision/recall/F1, and on-demand test-split evaluation. |
| **Live image inspection & history** | Implemented | Upload an image to classify via the product's active registered model, view confidence & class probabilities, persist record & image, filter/search/sort/paginate history. |
| **Object-detection inference & live camera** | Not implemented | Bounding-box annotation and YOLO dataset export exist for preparing detection datasets, but live inference currently runs **whole-image classification**, and live camera streaming is not yet implemented. |

---

## 3. Technology Stack

- **Frontend:** React 18, Vite 5, custom SVG charts & responsive CSS (`light` / `dark` themes)
- **Backend:** FastAPI, Uvicorn, Pydantic v2, Python 3.11+
- **Database:** SQLite (`PRAGMA foreign_keys = ON`, additive versioned migrations)
- **Computer Vision & ML:** PyTorch, Torchvision, Ultralytics YOLO (`*-cls`), Pillow, OpenCV, scikit-learn, pandas, matplotlib
- **Testing:** `pytest` + `httpx` (backend), Node built-in test runner `node --test` (frontend)

---

## 4. System Architecture

```text
+---------------------------+        HTTP / JSON / Multipart        +-------------------------------+
|  React + Vite Frontend    |  <--------------------------------->  |       FastAPI Backend         |
|  (http://localhost:5173)  |     Vite /api proxy in local dev      |   (http://127.0.0.1:8000)     |
+---------------------------+                                       +---------------+---------------+
                                                                                    |
                    +-------------------------------+-------------------------------+
                    |                               |                               |
                    v                               v                               v
       +-------------------------+     +-------------------------+     +-------------------------+
       |   SQLite Database       |     |   Dataset Storage       |     |  YOLO Training & Cache  |
       |   data/inspection.db    |     |   datasets/raw/         |     |  trained_models/        |
       |   (products, datasets,  |     |   datasets/processed/   |     |  inspection_results/    |
       |    images, annotations, |     |   dataset/<slug>/       |     |  (Ultralytics PyTorch   |
       |    jobs, models, logs)  |     |   (read-only splits)    |     |   CPU / CUDA inference) |
       +-------------------------+     +-------------------------+     +-------------------------+
```

### Backend & Frontend Layout

```text
backend/
  main.py                  FastAPI app factory, lifespan startup, CORS, request logging
  config.py                Environment-backed settings (.env / defaults)
  errors.py / error_handlers.py   Unified JSON error responses
  schemas*.py              Pydantic request/response validation models
  database/                SQLite schema, additive migrations (v6), SQL query modules
  routes/                  REST API endpoints (health, products, datasets, images,
                           annotations, stats, training, models, inspections)
  services/                Business logic (filesystem dataset sync, image validation,
                           leakage-safe splits, YOLO training, evaluation, prediction)
  training/                YOLO classification trainer, dataset inspection & evaluation scripts
  camera/ detection/ evaluation/   Reserved modules for future stages
frontend/
  src/api.js               Fetch API client + error wrapper
  src/App.jsx              App shell, sidebar navigation, theme toggle, notifications
  src/components/          Reusable UI (StatCard, ConfirmModal, LineChart, ConfusionMatrixTable)
  src/pages/               Dashboard, Products, Datasets, Upload, Gallery, Models, Inspect, Stats
  tests/                   Frontend unit tests
tests/                     Backend pytest suite
scripts/                   Utility CLIs (dataset prep, evaluation, smoke tests)
```

---

## 5. Database Overview

The SQLite database is created automatically on first startup at `data/inspection.db` (configurable via `DATABASE_PATH`). Schema upgrades run automatically via additive migrations (`SCHEMA_VERSION = 6`) without overwriting user records.

Core tables:
- `products` & `defect_categories` — product metadata (name, slug, SKU, image URL) and per-product defect classes plus a protected `OK (Good)` class (`is_ok = 1`).
- `datasets` & `dataset_images` — uploaded dataset batches (`source_type='uploaded'`) and registered pre-split filesystem datasets (`source_type='filesystem'`, `is_read_only=1`).
- `image_annotation_sets` & `image_annotations` — image-level `OK`/`NG` labels and normalized bounding boxes.
- `training_jobs` — persistent training status, epoch progress, losses, accuracy, and stage logs (reconciles interrupted jobs after restarts).
- `trained_models` — registered `.pt` model checkpoints per product with active/inactive flags and metrics.
- `inspection_records` — saved live inspection images, predictions (`OK`/`NG`), predicted class, confidence, class probabilities, and timestamps.

---

## 6. Multi-Product & YOLO Classification Workflow

1. **Product Setup (`Products`):** Create a product (e.g., *Tyre*, *Brake Disc*, *Steel Pipe*). It automatically receives `OK (Good)`. Add product-specific defect categories.
2. **Dataset Preparation (`Datasets` / `Upload images` / `Image gallery`):**
   - **Option A — Web Upload:** Create an uploaded dataset, upload JPG/JPEG/PNG/WEBP images (assigning a shared `Sample ID` to multiple photos of the same physical part), label them `OK`/`NG` in **Image gallery**, and validate/export.
   - **Option B — Filesystem Classification Dataset:** Place an already-split classification folder at `dataset/<product_slug>/` with `train/<class>/`, `val/<class>/`, and optional `test/<class>/`. It is automatically discovered on startup or via **Scan filesystem datasets** without copying or altering original files.
3. **Model Training (`Models`):** Select a dataset and architecture (`yolov8n-cls`, `yolov8s-cls`, etc.), validate class & split readiness, configure epochs/image size/batch size/device, and monitor live epoch progress, loss curves, and validation accuracy.
4. **Activation & Evaluation (`Models` / `Statistics`):** Compare trained models, inspect validation vs. independent test metrics and confusion matrices, and activate a model (or roll back to an earlier version). Only one model is active per product at a time.
5. **Live Image Inspection (`Inspect`):** Upload a single part image; the backend dynamically loads the product's active `.pt` model, classifies the image into `OK — GOOD` or `NG — DEFECTIVE`, returns confidence and per-class probabilities, and logs the record to **Inspection history**.

> **Important scope note:** Live inspection performs **whole-image classification** (predicting classes such as `good` or `defective`). Trained bounding-box defect localization during live inference is not yet implemented.

---

## 7. Tyre Benchmark Results (Reference Dataset)

The project was validated on a tyre surface inspection dataset (`dataset/tyre`, 1,698 images: 1,188 train / 340 val / 170 test across `good` and `defective`) using `yolov8s-cls`. Results from the independent held-out test split:

| Metric | Value |
|---|---|
| Independent test images | **170** (`defective`: 87, `good`: 83) |
| Validation accuracy (during training) | **96.5%** |
| Independent test accuracy | **94.12%** |
| Macro F1-score | **0.9410** |
| Defective class recall | **97.70%** (85 / 87) |
| Good class recall | **90.36%** (75 / 83) |

*Note: These metrics reflect the existing offline tyre test dataset evaluation and are not a guarantee of performance on unseen production environments, lighting setups, or other product lines.*

---

## 8. Datasets & Model Weights (Not Stored on GitHub)

Raw datasets (`dataset/`, `datasets/raw/`), SQLite databases (`data/*.db`), and `.pt` model weights (`trained_models/`, `*.pt`) are **excluded from Git** to keep the repository lightweight and clean.

When cloning fresh:
- **Base YOLO weights:** Ultralytics automatically downloads pretrained classification backbones (such as `yolov8n-cls.pt` or `yolov8s-cls.pt`) when you start your first training job.
- **Sample synthetic images:** Run `python scripts/create_test_images.py` to generate synthetic sample images in `scripts/sample_images/` for testing uploads.
- **Preparing an external classification dataset:** Organize images into `<source>/good/` and `<source>/defective/` and run:
  ```bash
  python scripts/prepare_tyre_dataset.py --source "/path/to/raw_dataset" --target "dataset/tyre"
  ```

---

## 9. Installation & Setup

### Prerequisites
- **Python 3.11+** (3.11 or 3.12 recommended; 3.13 supported)
- **Node.js 18+** and `npm`
- *(Optional)* NVIDIA GPU with recent CUDA drivers for GPU-accelerated training/inference

### Step 1: Clone and configure environment files
```bash
git clone <your-repo-url>
cd AI-Manufacturing-Quality-Inspection
```
*(Optional)* Copy `.env.example` to `.env` (and `frontend/.env.example` to `frontend/.env` if deploying frontend and backend on separate origins).

### Step 2: Create Python virtual environment & install backend dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Option A: Standard CPU / default PyTorch install
pip install -r requirements.txt

# Option B: NVIDIA CUDA GPU install (recommended for training)
pip install -r requirements-gpu.txt
```

**Linux / macOS (bash/zsh):**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Option A: Standard CPU / default PyTorch install
pip install -r requirements.txt

# Option B (Linux with NVIDIA CUDA GPU):
pip install -r requirements-gpu.txt
```

> **Note on PyTorch GPU builds:** `requirements-gpu.txt` uses PyTorch's `cu128` index. If your CUDA driver requires `cu124` or `cu121`, install `torch` and `torchvision` from [pytorch.org](https://pytorch.org/get-started/locally/) first, then run `pip install -r requirements.txt`.

### Step 3: Install frontend dependencies
```bash
cd frontend
npm install
cd ..
```

---

## 10. Running the Application

### Quick Launch (Windows)
Double-click or run:
```bat
run.bat
```
Stop both servers with `stop.bat` (or press a key in the launcher window).

### Manual Startup (Windows / Linux / macOS)

**Terminal 1 — Backend (from repository root, with `.venv` active):**
```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — Frontend:**
```bash
cd frontend
npm run dev
```

### Application URLs
| Service | URL |
|---|---|
| Web UI | http://localhost:5173 |
| Backend API Base | http://127.0.0.1:8000 |
| Swagger API Docs | http://127.0.0.1:8000/docs |
| ReDoc API Docs | http://127.0.0.1:8000/redoc |
| Health Check | http://127.0.0.1:8000/api/health |

---

## 11. Testing & Building

**Backend tests (all API, DB, training & evaluation unit/integration tests):**
```bash
python -m pytest -q
```

**Service-layer smoke test (framework-free):**
```bash
python scripts/smoke_test_services.py
```

**Frontend unit tests:**
```bash
npm --prefix frontend test
```

**Frontend production build:**
```bash
npm --prefix frontend run build
```

---

## 12. API Error Format

All error responses use a consistent JSON envelope:
```json
{
  "error": {
    "code": "not_found",
    "message": "Product 99 was not found.",
    "details": null
  }
}
```
Full interactive schemas are available at http://127.0.0.1:8000/docs.

---

## 13. Troubleshooting

- **"Backend offline" banner in UI:** Ensure Uvicorn is running on `127.0.0.1:8000`. In development, Vite proxies `/api` requests from `localhost:5173` to `127.0.0.1:8000` (see `frontend/vite.config.js`).
- **Training fails on `cuda:0`:** Select `cpu` or `Auto` in the **Models** page device dropdown if no compatible NVIDIA GPU / CUDA PyTorch wheel is installed.
- **"No active model is configured for this product":** Train a model or register an existing `.pt` checkpoint in **Models**, then click **Activate**.
- **Ultralytics settings permission issues in restricted environments:** Set `YOLO_CONFIG_DIR` to a writable directory before starting Uvicorn.

---

## 14. Current Limitations & Roadmap

### Current Limitations
- Live inference uses **image-level classification**; bounding-box defect detection inference is not yet implemented.
- Live industrial camera / RTSP stream ingestion (`backend/camera/`) is not yet implemented.
- Single-node SQLite database without multi-user authentication (intended for local/plant-workstation deployment or behind an authenticated reverse proxy).

### Roadmap
- YOLO object-detection training & bounding-box defect localization during live inspection (`backend/detection/`).
- Real-time camera / RTSP feed inspection (`backend/camera/`).
- Batch inspection and CSV/PDF quality report export.
- Multi-user authentication and role-based access control.
