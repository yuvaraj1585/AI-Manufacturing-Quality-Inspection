# AI-Based Manufacturing Quality Inspection Platform

**Objective (unchanged):** develop an AI-based vision inspection system capable of identifying and detecting
manufacturing defects in automotive oil filter components using image processing and deep learning. The system
classifies components as OK (Good) or NG (Defective) and provides defect type and localization where applicable.

The platform is built to support more than one product; the oil filter is the first (seeded) product.

## Status: stages 1-3 (structure, backend, image upload and dataset management)

| Area | State |
|---|---|
| Project structure, FastAPI backend, SQLite, logging, error handling | Done |
| Products, datasets, image upload, gallery, statistics | Done |
| Train/val/test split **planning** (leakage-safe, nothing copied yet) | Done |
| Image annotation, YOLO training, defect detection, live camera | **Not built** |

## Setup (Windows, PowerShell, from the project folder)

```powershell
.venv\Scripts\Activate.ps1
pip install fastapi "uvicorn[standard]" python-multipart pytest httpx
cd frontend
npm install
cd ..
```
Pillow is already installed (Ultralytics and Matplotlib depend on it). PyTorch, Ultralytics and OpenCV are not touched.

## Run

Backend (project root, venv active):
```powershell
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```
Frontend (second terminal):
```powershell
cd frontend
npm run dev
```

| What | URL |
|---|---|
| Web app | http://localhost:5173 |
| Swagger API docs | http://127.0.0.1:8000/docs |
| Health check | http://127.0.0.1:8000/api/health |
| API information | http://127.0.0.1:8000/api/info |

The database (`data/inspection.db`) is created automatically on first start and seeded once with the oil-filter
product and its categories: OK (Good), Surface Scratches, Dent/Deformation, Missing Rubber Seal, Printing Defect,
Ink Leakage, Crimping Defect. No datasets, images, training or inspection records are ever fabricated.

## Try uploading images

1. In the web app: **Datasets** -> create a dataset -> **Upload** -> drop JPG/PNG/WEBP files -> **Upload**.
   Then open **Image gallery** and **Statistics**.
2. No images handy? `python scripts/create_test_images.py` writes clearly synthetic placeholders to `scripts/sample_images/`.
3. Or use the API (Windows 10/11 ships `curl.exe`):
```powershell
curl.exe -X POST http://127.0.0.1:8000/api/datasets -H "Content-Type: application/json" -d "{\"product_id\":1,\"name\":\"Batch 1\"}"
curl.exe -X POST http://127.0.0.1:8000/api/datasets/1/images -F "file=@C:\path\to\part.jpg"
curl.exe -X POST http://127.0.0.1:8000/api/datasets/1/images/batch -F "files=@a.jpg" -F "files=@b.png" -F "sample_id=SN-0001"
```

## Tests

```powershell
python -m pytest                          # API + database tests (needs fastapi, httpx, pytest)
python scripts/smoke_test_services.py     # same flows at the service layer; needs only Pillow
```

## Layout

```
backend/
  main.py            app factory, CORS, request logging       config.py   settings from env / .env
  errors.py          error types                              error_handlers.py  JSON error shape
  schemas.py         Pydantic validation                      logging_config.py  JSON-line logs
  database/          schema, seed, SQL per table (no routes)
  services/          business rules: products, datasets, images, validation, storage, stats, splits
  routes/            thin REST layer (health, products, datasets, images, stats)
  camera/ training/ detection/ evaluation/   reserved for later stages
frontend/            React + Vite dashboard
datasets/raw/p<product>/d<dataset>/<uuid>.<ext>    originals, never modified
datasets/annotated/  datasets/processed/           reserved / generated previews
data/inspection.db   SQLite database       logs/app.log   structured logs
```

## Behaviour worth knowing

* **Uploads** are validated by content (not just extension), fully decoded to catch truncation, limited by
  `MAX_UPLOAD_MB`, saved under a generated UUID name using exclusive-create mode, so nothing is ever overwritten.
  The original name is kept as metadata. Identical content in the same dataset is stored but flagged.
* **Deleting**: a product with datasets/images/models/records cannot be deleted. A dataset containing images needs
  `?force=true`. Deleting an image removes its record and file together (rolled back if the file cannot be removed).
  `GET /api/datasets/{id}/consistency` reports records without files and files without records.
* **Leakage-safe splitting**: `GET /api/datasets/{id}/split-preview` groups images by `sample_id` and by identical content,
  then assigns whole groups to train/val/test. Give photos of one physical part the same Sample ID.
* **Label status** (Unlabelled / Labelled / Needs review) can be set by hand for now; annotation will drive it later.

## Error format

All errors: `{"error": {"code": "...", "message": "...", "details": ...}}`.
