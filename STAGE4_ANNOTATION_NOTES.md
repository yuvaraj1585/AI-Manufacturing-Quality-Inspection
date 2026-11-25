# Stage 4 — Manual Image Annotation

## What was added

- Manual OK / NG classification for uploaded images.
- Draw multiple defect bounding boxes in the image gallery detail view.
- Assign a defect category to each newly drawn box.
- Remove boxes before saving and reopen saved boxes for editing.
- Persist image-level classification and boxes in SQLite.
- Validate box coordinates, image/product category ownership, and OK/NG consistency on the backend.
- Automatically set the existing image `label_status` to `labelled` after a successful annotation save.

## Database changes

Database schema version is now 2. On application startup, the existing database initializer creates the new annotation tables if they do not already exist. Existing product, dataset, image, and category records are not rewritten.

New tables:
- `image_annotation_sets`: one OK/NG classification per image.
- `image_annotations`: one normalized bounding box per defect, linked to a defect category.

Bounding box coordinates are normalized from 0 to 1 relative to the original image dimensions.

## API

- `GET /api/images/{image_id}/annotations`
- `PUT /api/images/{image_id}/annotations`

The PUT body has `result` (`OK` or `NG`) and `annotations` (an array of category and normalized box coordinates). NG requires at least one box; OK requires no boxes.

## Verification

- Backend test suite: 52 tests passed, including 6 new annotation tests.
- Frontend JSX/JavaScript syntax parsing: passed.
- Full Vite production build was not verified in the Linux review environment because the uploaded Windows `node_modules` did not contain Linux-specific optional Rollup binaries. Run `npm install` and `npm run build` in the frontend folder on Windows to verify the production bundle.

## Run locally

Use the existing project virtual environment and frontend dependencies. Start the backend as usual from the project root:

```powershell
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the frontend URL shown by Vite, go to **Image gallery**, and open an uploaded image to annotate it.
