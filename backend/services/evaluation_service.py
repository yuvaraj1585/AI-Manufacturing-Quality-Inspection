"""Model evaluation & training artifact reader/runner service.

Reads real training history (``train/results.csv``, ``training_result.json``, ``training_config.json``)
and independent test evaluation reports (``evaluation/evaluation_results.json``) from disk without
hardcoding any metrics. Also supports running independent test evaluation on demand.
"""
from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any

from backend.config import PROJECT_ROOT, Settings
from backend.database import products as product_repo
from backend.database import trained_models as model_repo
from backend.errors import NotFoundError, ValidationFailed
from backend.services import filesystem_dataset_service as fs_service


def _project_root(settings: Settings | None) -> Path:
    return settings.project_root if settings else PROJECT_ROOT


def resolve_run_dir(weights_path_str: str | None, settings: Settings | None = None) -> Path | None:
    """Derive the training run directory from ``.../train/weights/best.pt``."""
    if not weights_path_str:
        return None
    root = _project_root(settings)
    p = Path(weights_path_str)
    resolved = p if p.is_absolute() else (root / p).resolve()
    if resolved.name in ("best.pt", "last.pt") and resolved.parent.name == "weights" and resolved.parent.parent.name == "train":
        return resolved.parent.parent.parent
    if (resolved.parent.parent / "training_result.json").is_file() or (resolved.parent.parent / "evaluation").is_dir():
        return resolved.parent.parent
    return None


def _safe_float(val: Any) -> float | None:
    try:
        f = float(val)
        return f
    except (TypeError, ValueError):
        return None


def load_training_curves(run_dir: Path | None) -> list[dict[str, Any]]:
    """Parse ``train/results.csv`` into epoch-by-epoch metrics for loss & accuracy charts."""
    if not run_dir:
        return []
    csv_path = run_dir / "train" / "results.csv"
    if not csv_path.is_file():
        return []
    points: list[dict[str, Any]] = []
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                clean = {k.strip(): v.strip() for k, v in row.items() if k}
                ep = _safe_float(clean.get("epoch"))
                if ep is None:
                    continue
                points.append({
                    "epoch": int(round(ep)),
                    "elapsed_seconds": _safe_float(clean.get("time")),
                    "train_loss": _safe_float(clean.get("train/loss") or clean.get("train/cls_loss")),
                    "val_loss": _safe_float(clean.get("val/loss") or clean.get("val/cls_loss")),
                    "accuracy_top1": _safe_float(clean.get("metrics/accuracy_top1") or clean.get("metrics/accuracy_top1(B)")),
                    "accuracy_top5": _safe_float(clean.get("metrics/accuracy_top5") or clean.get("metrics/accuracy_top5(B)")),
                    "lr": _safe_float(clean.get("lr/pg0")),
                })
    except OSError:
        return []
    return points


def _read_json_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _extract_validation_summary(model_row: dict, run_dir: Path | None) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    if model_row.get("metrics_json"):
        try:
            parsed = json.loads(model_row["metrics_json"])
            if isinstance(parsed, dict):
                metrics.update(parsed)
        except (json.JSONDecodeError, TypeError):
            pass

    tr = _read_json_file(run_dir / "training_result.json") if run_dir else None
    cfg = _read_json_file(run_dir / "training_config.json") if run_dir else None
    if tr and isinstance(tr.get("metrics"), dict):
        for k, v in tr["metrics"].items():
            metrics.setdefault(k, v)

    val_acc = None
    for key in ("metrics/accuracy_top1", "metrics/accuracy_top1(B)", "metrics_accuracy_top1", "top1_accuracy", "top1"):
        v = _safe_float(metrics.get(key))
        if v is not None:
            val_acc = v
            break

    return {
        "architecture": (cfg or {}).get("model_name"),
        "image_size": (cfg or {}).get("image_size"),
        "batch_size": (cfg or {}).get("batch_size"),
        "epochs_configured": (cfg or {}).get("epochs"),
        "epochs_completed": metrics.get("epochs_completed"),
        "val_accuracy": val_acc,
        "val_top5_accuracy": _safe_float(metrics.get("metrics/accuracy_top5") or metrics.get("metrics_accuracy_top5")),
        "train_loss": _safe_float(metrics.get("train_loss")),
        "val_loss": _safe_float(metrics.get("val_loss") or metrics.get("best_val_loss")),
        "duration_seconds": (tr or {}).get("duration_seconds"),
        "class_names": (tr or {}).get("class_names"),
    }


def load_model_evaluation(model_row: dict, settings: Settings | None = None) -> dict[str, Any]:
    """Load validation summary, independent test evaluation report, curves, and artifact links."""
    run_dir = resolve_run_dir(model_row.get("file_path"), settings)
    val_summary = _extract_validation_summary(model_row, run_dir)
    curves = load_training_curves(run_dir)
    eval_data = _read_json_file(run_dir / "evaluation" / "evaluation_results.json") if run_dir else None

    artifacts: dict[str, str] = {}
    if run_dir:
        model_id = model_row["id"]
        candidate_files = {
            "test_confusion_matrix": run_dir / "evaluation" / "confusion_matrix.png",
            "misclassified_contact_sheet": run_dir / "evaluation" / "misclassified_contact_sheet.png",
            "training_results_plot": run_dir / "train" / "results.png",
            "val_confusion_matrix": run_dir / "train" / "confusion_matrix.png",
            "val_confusion_matrix_normalized": run_dir / "train" / "confusion_matrix_normalized.png",
        }
        for key, fpath in candidate_files.items():
            if fpath.is_file():
                artifacts[key] = f"/api/models/{model_id}/artifacts/{key}"

    test_summary = None
    if eval_data:
        report = eval_data.get("classification_report") or {}
        macro = report.get("macro avg") or {}
        weighted = report.get("weighted avg") or {}
        per_class = {}
        for cls_name in eval_data.get("class_names") or []:
            if isinstance(report.get(cls_name), dict):
                per_class[cls_name] = {
                    "precision": _safe_float(report[cls_name].get("precision")),
                    "recall": _safe_float(report[cls_name].get("recall")),
                    "f1_score": _safe_float(report[cls_name].get("f1-score")),
                    "support": int(report[cls_name].get("support", 0)),
                }

        test_summary = {
            "test_accuracy": _safe_float(eval_data.get("test_accuracy")),
            "total_images_evaluated": int(eval_data.get("total_images_evaluated", 0)),
            "class_names": eval_data.get("class_names") or [],
            "class_counts": eval_data.get("class_counts") or {},
            "macro_precision": _safe_float(macro.get("precision")),
            "macro_recall": _safe_float(macro.get("recall")),
            "macro_f1": _safe_float(eval_data.get("macro_f1") or macro.get("f1-score")),
            "weighted_f1": _safe_float(weighted.get("f1-score")),
            "per_class": per_class,
            "confusion_matrix": eval_data.get("confusion_matrix"),
            "false_positives": eval_data.get("false_positives_good_predicted_defective"),
            "false_negatives": eval_data.get("false_negatives_defective_predicted_good"),
            "false_positive_files": eval_data.get("false_positive_files") or [],
            "false_negative_files": eval_data.get("false_negative_files") or [],
        }

    return {
        "model_id": model_row["id"],
        "product_id": model_row["product_id"],
        "name": model_row["name"],
        "version": model_row["version"],
        "is_active": bool(model_row["is_active"]),
        "created_at": model_row["created_at"],
        "run_dir": str(run_dir) if run_dir else None,
        "validation": val_summary,
        "test_evaluation": test_summary,
        "has_test_evaluation": test_summary is not None,
        "training_curves": curves,
        "artifacts": artifacts,
    }


def resolve_model_artifact(conn: sqlite3.Connection, model_id: int, artifact_key: str, settings: Settings) -> Path:
    row = model_repo.get(conn, model_id)
    if not row:
        raise NotFoundError(f"Model {model_id} was not found.")
    run_dir = resolve_run_dir(row.get("file_path"), settings)
    if not run_dir:
        raise NotFoundError("Training run directory was not found for this model.")

    mapping = {
        "test_confusion_matrix": run_dir / "evaluation" / "confusion_matrix.png",
        "misclassified_contact_sheet": run_dir / "evaluation" / "misclassified_contact_sheet.png",
        "training_results_plot": run_dir / "train" / "results.png",
        "val_confusion_matrix": run_dir / "train" / "confusion_matrix.png",
        "val_confusion_matrix_normalized": run_dir / "train" / "confusion_matrix_normalized.png",
    }
    target = mapping.get(artifact_key)
    if not target or not target.is_file():
        raise NotFoundError(f"Artifact '{artifact_key}' was not found for model {model_id}.")
    return target


def get_product_evaluation_summaries(
    conn: sqlite3.Connection,
    settings: Settings,
    product_id: int | None = None,
) -> list[dict[str, Any]]:
    """Return validation & test evaluation summaries for registered models (active first)."""
    if product_id is not None:
        rows = model_repo.list_for_product(conn, product_id)
    else:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT tm.*, p.name AS product_name FROM trained_models tm "
                "JOIN products p ON p.id = tm.product_id "
                "ORDER BY tm.is_active DESC, tm.created_at DESC, tm.id DESC"
            ).fetchall()
        ]
    results: list[dict[str, Any]] = []
    for row in rows:
        summary = load_model_evaluation(row, settings)
        if "product_name" in row:
            summary["product_name"] = row["product_name"]
        else:
            p = product_repo.get(conn, row["product_id"])
            summary["product_name"] = p["name"] if p else None
        # Keep response compact by omitting full curve array in stats list
        summary.pop("training_curves", None)
        results.append(summary)
    return results


def evaluate_model_on_test_split(
    conn: sqlite3.Connection,
    settings: Settings,
    model_id: int,
) -> dict[str, Any]:
    """Run independent test-split evaluation for a registered model and save evaluation_results.json."""
    from backend.services import prediction_service
    from backend.training.train_classifier import IMAGE_EXTENSIONS

    row = model_repo.get(conn, model_id)
    if not row:
        raise NotFoundError(f"Model {model_id} was not found.")
    product = product_repo.get(conn, row["product_id"])
    if not product:
        raise NotFoundError(f"Product {row['product_id']} was not found.")

    ds_row = conn.execute(
        "SELECT * FROM datasets WHERE product_id = ? AND source_type = 'filesystem' AND source_path IS NOT NULL ORDER BY id LIMIT 1",
        (row["product_id"],),
    ).fetchone()
    if not ds_row:
        raise ValidationFailed("No filesystem dataset with a test split is registered for this product.")

    ds_dir = fs_service.resolve_dataset_path(ds_row["source_path"], settings)
    test_dir = ds_dir / "test"
    if not test_dir.is_dir():
        raise ValidationFailed(f"Test split directory not found at '{test_dir}'.")

    class_names = sorted(d.name for d in test_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
    if len(class_names) < 2:
        raise ValidationFailed("Test split must contain at least 2 class subdirectories.")

    image_entries: list[tuple[Path, str]] = []
    for cls_name in class_names:
        for p in sorted((test_dir / cls_name).iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                image_entries.append((p, cls_name))
    if not image_entries:
        raise ValidationFailed("Test split contains 0 images.")

    weights_path = prediction_service._resolve_model_file(row["file_path"], _project_root(settings))
    actuals: list[str] = []
    preds: list[str] = []
    pred_rows: list[dict[str, Any]] = []
    for img_path, actual in image_entries:
        out = prediction_service.predict_on_file(weights_path, img_path)
        predicted = out["predicted_class"]
        actuals.append(actual)
        preds.append(predicted)
        pred_rows.append({
            "filename": img_path.name,
            "actual_class": actual,
            "predicted_class": predicted,
            "confidence": out["confidence"],
            "correct": actual == predicted,
        })

    # Compute accuracy, confusion matrix & per-class P/R/F1 without hardcoding dependencies
    matrix = [[0 for _ in class_names] for _ in class_names]
    idx_map = {c: i for i, c in enumerate(class_names)}
    for a, pr in zip(actuals, preds):
        if a in idx_map and pr in idx_map:
            matrix[idx_map[a]][idx_map[pr]] += 1

    total = len(actuals)
    correct = sum(1 for a, pr in zip(actuals, preds) if a == pr)
    acc = correct / total if total else 0.0

    report: dict[str, Any] = {}
    p_sum = r_sum = f_sum = w_p = w_r = w_f = 0.0
    for i, cls in enumerate(class_names):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(len(class_names)) if r != i)
        fn = sum(matrix[i][c] for c in range(len(class_names)) if c != i)
        support = sum(matrix[i])
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        report[cls] = {"precision": prec, "recall": rec, "f1-score": f1, "support": float(support)}
        p_sum += prec
        r_sum += rec
        f_sum += f1
        w_p += prec * support
        w_r += rec * support
        w_f += f1 * support

    n_cls = len(class_names)
    macro_f1 = f_sum / n_cls if n_cls else 0.0
    report["accuracy"] = acc
    report["macro avg"] = {
        "precision": p_sum / n_cls,
        "recall": r_sum / n_cls,
        "f1-score": macro_f1,
        "support": float(total),
    }
    report["weighted avg"] = {
        "precision": w_p / total if total else 0.0,
        "recall": w_r / total if total else 0.0,
        "f1-score": w_f / total if total else 0.0,
        "support": float(total),
    }

    run_dir = resolve_run_dir(row["file_path"], settings)
    if not run_dir:
        run_dir = settings.trained_models_dir / product["slug"] / f"eval_model_{model_id}"
    eval_dir = run_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    fp_files = [r["filename"] for r in pred_rows if r["actual_class"] == "good" and r["predicted_class"] == "defective"]
    fn_files = [r["filename"] for r in pred_rows if r["actual_class"] == "defective" and r["predicted_class"] == "good"]

    payload = {
        "model_path": str(weights_path),
        "test_dataset": str(test_dir),
        "total_images_evaluated": total,
        "class_names": class_names,
        "class_counts": {c: actuals.count(c) for c in class_names},
        "test_accuracy": acc,
        "test_accuracy_percentage": round(acc * 100, 4),
        "confusion_matrix": {
            "orientation": "Rows = actual classes; columns = predicted classes",
            "labels": class_names,
            "values": matrix,
        },
        "classification_report": report,
        "macro_f1": macro_f1,
        "false_positives_good_predicted_defective": len(fp_files),
        "false_negatives_defective_predicted_good": len(fn_files),
        "false_positive_files": fp_files,
        "false_negative_files": fn_files,
    }
    (eval_dir / "evaluation_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return load_model_evaluation(row, settings)
