"""End-to-end verification of a real exported YOLO dataset (Stage 5 Step 5).

Run from the project root:
    python scripts/verify_yolo_export.py [dataset_id]

Does not modify existing database records, annotations, or raw images.
Extracts the exported ZIP to a temporary directory and validates structure,
empty split directories, image/label matching, OK/NG labels, data.yaml,
split leakage, exportability vs. training readiness, and optional Ultralytics
compatibility.
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend.config import get_settings  # noqa: E402
from backend.database import annotations as annotation_repo  # noqa: E402
from backend.database import images as image_repo  # noqa: E402
from backend.database.connection import connect  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.services import split_service  # noqa: E402


def _parse_simple_data_yaml(text: str) -> dict:
    """Parse data.yaml without requiring PyYAML."""
    result: dict = {"names": {}}
    in_names = False
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue
        if line == "names:":
            in_names = True
            continue
        if in_names and line.startswith("  "):
            k, _, v = line.strip().partition(":")
            val = v.strip()
            if val.startswith('"') and val.endswith('"'):
                val = json.loads(val)
            result["names"][int(k.strip())] = val
            continue
        in_names = False
        if ":" in line:
            k, _, v = line.partition(":")
            result[k.strip()] = v.strip()
    if "nc" in result:
        result["nc"] = int(result["nc"])
    return result


def assess_training_readiness(splits: dict[str, int]) -> tuple[bool, list[str]]:
    """Distinguish technical exportability from YOLO training readiness."""
    reasons: list[str] = []
    for split_name in split_service.SPLITS:
        if splits.get(split_name, 0) == 0:
            reasons.append(f"'{split_name}' split is empty (0 images).")
    return len(reasons) == 0, reasons


def main() -> int:
    settings = get_settings()
    if not settings.database_path.is_file():
        print(f"Database not found at {settings.database_path}")
        return 1

    requested_id = int(sys.argv[1]) if len(sys.argv) > 1 else None
    failures: list[str] = []
    warnings: list[str] = []

    with TestClient(create_app(settings)) as client:
        datasets = client.get("/api/datasets").json()
        if not datasets:
            print("BLOCKER: No datasets exist in the database.")
            return 1

        target_ds = None
        validation_report = None
        candidates = [d for d in datasets if requested_id is None or d["id"] == requested_id]
        if not candidates:
            print(f"BLOCKER: Dataset {requested_id} not found.")
            return 1

        for ds in candidates:
            rep = client.post(f"/api/datasets/{ds['id']}/validate").json()
            print(f"Dataset {ds['id']} ({ds['name']}): status={rep['status']}, images={rep['summary']['total_images']}")
            if rep["ready_for_export"]:
                target_ds = ds
                validation_report = rep
                break
            for err in rep["errors"][:5]:
                print(f"  - [{err['code']}] {err['message']}")

        if not target_ds:
            print("\nBLOCKER: No dataset is currently eligible for YOLO export.")
            return 1

        ds_id = target_ds["id"]
        print(f"\n1. Validation: {validation_report['status']} (ready_for_export={validation_report['ready_for_export']})")
        print(f"   Summary: {validation_report['summary']}")
        for w in validation_report["warnings"]:
            warnings.append(f"Validation warning [{w['code']}]: {w['message']}")

        exp_res = client.post(f"/api/datasets/{ds_id}/export")
        if exp_res.status_code != 200:
            print(f"FAIL: Export API returned HTTP {exp_res.status_code}: {exp_res.text}")
            return 1
        export_meta = exp_res.json()
        print(f"2. Export API: HTTP 200 | {export_meta['zip_filename']} ({export_meta['zip_size_bytes']} bytes)")
        print(f"   Splits: {export_meta['splits']} | Classes: {export_meta['num_classes']}")

        dl_res = client.get(export_meta["download_url"])
        if dl_res.status_code != 200 or dl_res.headers.get("content-type") != "application/zip":
            failures.append(f"Download API failed: HTTP {dl_res.status_code}")
        elif len(dl_res.content) != export_meta["zip_size_bytes"]:
            failures.append(f"Downloaded size {len(dl_res.content)} != reported {export_meta['zip_size_bytes']}")
        else:
            print("3. Download API: HTTP 200 (ZIP size matches).")

        with tempfile.TemporaryDirectory(prefix="verify_yolo_") as tmp:
            tmp_path = Path(tmp)
            with zipfile.ZipFile(io.BytesIO(dl_res.content)) as zf:
                zf.extractall(tmp_path)
                zip_names = set(zf.namelist())

            root = tmp_path / "yolo_dataset"
            if not root.is_dir():
                failures.append("Missing yolo_dataset/ root directory.")
            for split in split_service.SPLITS:
                img_dir = root / "images" / split
                lbl_dir = root / "labels" / split
                if not img_dir.is_dir():
                    failures.append(f"Missing directory: images/{split}")
                if not lbl_dir.is_dir():
                    failures.append(f"Missing directory: labels/{split}")
            if not (root / "data.yaml").is_file():
                failures.append("Missing file: data.yaml")

            unexpected = [n for n in zip_names if not n.startswith("yolo_dataset/") or n.endswith(".db") or ".env" in n]
            if unexpected:
                failures.append(f"Unexpected ZIP entries: {unexpected[:5]}")
            print("4. Folder structure & ZIP hygiene checked.")

            conn = connect(settings.database_path)
            try:
                db_images = {Path(i["stored_filename"]).stem: i for i in image_repo.for_dataset(conn, ds_id)}
                ann_by_img = {s["image_id"]: s for s in annotation_repo.get_for_dataset(conn, ds_id)}
                cats = [c for c in client.get(f"/api/products/{target_ds['product_id']}/categories").json() if not c["is_ok"]]
            finally:
                conn.close()

            seen_stems: set[str] = set()
            split_of_img: dict[int, str] = {}
            empty_splits: list[str] = []

            for split in split_service.SPLITS:
                img_dir = root / "images" / split
                lbl_dir = root / "labels" / split
                imgs = sorted(img_dir.iterdir()) if img_dir.is_dir() else []
                lbls = sorted(lbl_dir.iterdir()) if lbl_dir.is_dir() else []

                if len(imgs) == 0:
                    empty_splits.append(split)
                if len(imgs) != export_meta["splits"][split]:
                    failures.append(f"{split}: image count {len(imgs)} != exported {export_meta['splits'][split]}")
                if len(lbls) != len(imgs):
                    failures.append(f"{split}: label count {len(lbls)} != image count {len(imgs)}")
                if {p.stem for p in imgs} != {p.stem for p in lbls}:
                    failures.append(f"{split}: image and label basenames do not match")

                for img_path in imgs:
                    if img_path.stem in seen_stems:
                        failures.append(f"Duplicate image across splits: {img_path.stem}")
                        continue
                    seen_stems.add(img_path.stem)
                    try:
                        with Image.open(img_path) as im:
                            im.verify()
                    except Exception as exc:
                        failures.append(f"Unreadable image {img_path.name}: {exc}")

                    db_img = db_images.get(img_path.stem)
                    if not db_img:
                        failures.append(f"Exported image {img_path.name} not found in database")
                        continue
                    split_of_img[db_img["id"]] = split
                    ann_set = ann_by_img.get(db_img["id"])
                    lbl_path = lbl_dir / f"{img_path.stem}.txt"
                    lbl_text = lbl_path.read_text(encoding="utf-8") if lbl_path.is_file() else ""
                    if ann_set["result"] == "OK":
                        if lbl_text != "":
                            failures.append(f"OK image {db_img['id']} has non-empty label")
                    else:
                        lines = lbl_text.splitlines()
                        if len(lines) != len(ann_set["annotations"]) or not lines:
                            failures.append(f"NG image {db_img['id']} label line count mismatch")
                        for line in lines:
                            parts = line.split()
                            if len(parts) != 5:
                                failures.append(f"Invalid YOLO label line in {lbl_path.name}: {line!r}")
                                continue
                            cls_id = int(parts[0])
                            if not (0 <= cls_id < len(cats)):
                                failures.append(f"Invalid class_id {cls_id} in {lbl_path.name}")
                            cx, cy, w, h = (float(v) for v in parts[1:])
                            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                                failures.append(f"Out-of-bounds YOLO box in {lbl_path.name}: {line!r}")

            print(f"5. Image/label consistency checked (empty splits: {empty_splits or 'none'}).")

            if (root / "data.yaml").is_file():
                parsed_yaml = _parse_simple_data_yaml((root / "data.yaml").read_text(encoding="utf-8"))
                if parsed_yaml.get("nc") != len(cats):
                    failures.append(f"data.yaml nc={parsed_yaml.get('nc')} != {len(cats)}")
                if list(parsed_yaml["names"].keys()) != list(range(len(cats))):
                    failures.append("data.yaml class IDs are not sequential from 0")
                if list(parsed_yaml["names"].values()) != [c["name"] for c in cats]:
                    failures.append("data.yaml class names do not match product defect categories")
                print("6. data.yaml and dynamic category mapping checked.")

            groups = split_service.build_groups([img for img in db_images.values() if img["id"] in split_of_img])
            leaking = sum(1 for g in groups if len({split_of_img[i] for i in g}) > 1)
            if leaking > 0:
                failures.append(f"Split leakage detected in {leaking} group(s)")
            print(f"7. Split leakage checked: {leaking}/{len(groups)} leaking groups.")

            try:
                from ultralytics.data.utils import check_det_dataset  # type: ignore

                info = check_det_dataset(str(root / "data.yaml"))
                print(f"8. Ultralytics compatibility: PASSED (nc={info.get('nc')}).")
            except ImportError:
                print("8. Ultralytics compatibility: NOT INSTALLED (optional: pip install ultralytics).")

        training_ready, training_reasons = assess_training_readiness(export_meta["splits"])
        print("\n--- Summary ---")
        print(f"Export structure status : {'PASS' if not failures else 'FAIL'}")
        print(f"Training readiness      : {'TRAINING_READY' if training_ready else 'NOT_TRAINING_READY'}")
        for reason in training_reasons:
            print(f"  - {reason}")
        for w in warnings:
            print(f"  ! {w}")
        if failures:
            print("\nFailures:")
            for f in failures:
                print(f"  x {f}")
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
