"""Register the trained Tyre YOLOv8n classification model in data/inspection.db.

Usage (from project root):
    python scripts/register_tyre_model.py
    python scripts/register_tyre_model.py --activate
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import Settings
from backend.database.connection import connect
from backend.database.schema import initialize_database
from backend.services import model_service, product_service

DEFAULT_RUN_DIR = PROJECT_ROOT / "trained_models" / "tyre" / "run_20261128_093837"
DEFAULT_WEIGHTS = DEFAULT_RUN_DIR / "train" / "weights" / "best.pt"
DEFAULT_RESULTS_CSV = DEFAULT_RUN_DIR / "train" / "results.csv"


def _load_metrics(results_csv: Path) -> dict | None:
    if not results_csv.is_file():
        return None
    with results_csv.open(encoding="utf-8") as handle:
        rows = [dict(r) for r in csv.DictReader(handle)]
    if not rows:
        return None
    best_top1 = None
    best_val_loss = None
    for row in rows:
        clean = {k.strip(): v.strip() for k, v in row.items()}
        try:
            top1 = float(clean.get("metrics/accuracy_top1", ""))
            if best_top1 is None or top1 > best_top1:
                best_top1 = top1
        except ValueError:
            pass
        try:
            vloss = float(clean.get("val/loss", ""))
            if best_val_loss is None or vloss < best_val_loss:
                best_val_loss = vloss
        except ValueError:
            pass

    last = {k.strip(): v.strip() for k, v in rows[-1].items()}
    metrics: dict = {"epochs_completed": len(rows)}
    if best_top1 is not None:
        metrics["metrics_accuracy_top1"] = best_top1
    if best_val_loss is not None:
        metrics["best_val_loss"] = best_val_loss
    if "metrics/accuracy_top1" in last:
        try:
            metrics["last_accuracy_top1"] = float(last["metrics/accuracy_top1"])
        except ValueError:
            pass
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Register the Tyre YOLOv8n classification model.")
    parser.add_argument("--product-id", type=int, default=2)
    parser.add_argument("--name", default="tyre-yolov8n-cls")
    parser.add_argument("--version", default="1")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--activate", action="store_true", help="Activate immediately after registration")
    args = parser.parse_args()

    settings = Settings.from_env(PROJECT_ROOT)
    conn = connect(settings.database_path)
    try:
        initialize_database(conn)
        product = product_service.get_product(conn, args.product_id)
        print(f"Target product: id={product['id']} name={product['name']!r} slug={product['slug']!r}")

        existing = [
            m
            for m in model_service.list_models(conn, args.product_id, settings=settings)
            if m["name"] == args.name and m["version"] == args.version
        ]
        if existing:
            model = existing[0]
            print(f"Model already registered: id={model['id']} is_active={model['is_active']}")
        else:
            metrics = _load_metrics(DEFAULT_RESULTS_CSV)
            model = model_service.register_model(
                conn,
                product_id=args.product_id,
                name=args.name,
                file_path=args.weights,
                version=args.version,
                metrics=metrics,
                settings=settings,
            )
            print("Registered model (inactive):")
            print(json.dumps(model, indent=2))

        if args.activate:
            activated = model_service.activate_model(conn, args.product_id, model["id"], settings=settings)
            print("Activated model:")
            print(json.dumps(activated, indent=2))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
