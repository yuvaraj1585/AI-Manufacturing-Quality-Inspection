"""YOLO classification training pipeline.

This module wraps Ultralytics' YOLO classification training so that:
 - The dataset is validated before any GPU work starts.
 - Training runs in-process (call from a background thread / process).
 - All artifacts (weights, metrics, plots) are saved under a
   product-specific, timestamped run directory inside `trained_models/`.
 - Each run is self-contained; previous runs are never overwritten.

Usage (standalone test, from project root):
    python -m backend.training.train_classifier --product tyre --epochs 5 --dry-run
"""
from __future__ import annotations

import csv as csv_mod
import json
import logging
import os
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

from backend.config import PROJECT_ROOT, Settings

logger = logging.getLogger("app.training")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SUPPORTED_MODELS = (
    "yolov8n-cls",
    "yolov8s-cls",
    "yolov8m-cls",
    "yolov8l-cls",
    "yolov8x-cls",
    "yolo26n-cls",
)
DEFAULT_MODEL = "yolov8n-cls"
DEFAULT_IMAGE_SIZE = 224
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 16
DEFAULT_PATIENCE = 10


@dataclass
class TrainingConfig:
    """All knobs for a single training run."""

    product_slug: str
    dataset_dir: str
    model_name: str = DEFAULT_MODEL
    image_size: int = DEFAULT_IMAGE_SIZE
    epochs: int = DEFAULT_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE
    patience: int = DEFAULT_PATIENCE
    device: str = ""  # "" → auto; "cpu", "0", "cuda:0"
    workers: int = 4
    optimizer: str = "auto"
    lr0: float = 0.01
    seed: int = 42
    pretrained: bool = True
    resume: bool = False
    extra_args: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> list[str]:
        """Return a list of configuration errors (empty = OK)."""
        errors: list[str] = []
        if not self.product_slug or not self.product_slug.strip():
            errors.append("product_slug is required.")
        if self.model_name not in SUPPORTED_MODELS:
            errors.append(
                f"Unsupported model '{self.model_name}'. "
                f"Choose from: {', '.join(SUPPORTED_MODELS)}"
            )
        if self.image_size < 32 or self.image_size > 1280:
            errors.append(f"image_size must be 32–1280, got {self.image_size}.")
        if self.epochs < 1:
            errors.append(f"epochs must be ≥ 1, got {self.epochs}.")
        if self.batch_size < 1:
            errors.append(f"batch_size must be ≥ 1, got {self.batch_size}.")
        if self.patience < 0:
            errors.append(f"patience must be ≥ 0, got {self.patience}.")
        return errors

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Dataset validation
# ---------------------------------------------------------------------------

REQUIRED_SPLITS = ("train", "val")
OPTIONAL_SPLITS = ("test",)
REQUIRED_CLASSES = ("good", "defective")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class DatasetCheck:
    valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    class_names: list[str] = field(default_factory=list)
    split_counts: dict[str, dict[str, int]] = field(default_factory=dict)


def validate_dataset(
    dataset_dir: str | Path,
    required_classes: Sequence[str] | None = None,
) -> DatasetCheck:
    """Verify the classification dataset directory structure before training."""
    root = Path(dataset_dir)
    check = DatasetCheck()

    if not root.exists() or not root.is_dir():
        check.valid = False
        check.errors.append(f"Dataset directory not found: {root}")
        return check

    # Required splits
    for split in REQUIRED_SPLITS:
        split_dir = root / split
        if not split_dir.is_dir():
            check.valid = False
            check.errors.append(f"Required split directory missing: {split}/")

    # Optional splits
    for split in OPTIONAL_SPLITS:
        if not (root / split).is_dir():
            check.warnings.append(f"Optional split directory missing: {split}/")

    if not check.valid:
        return check

    # Discover classes from train/
    train_dir = root / "train"
    class_dirs = sorted(
        d.name for d in train_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )
    if not class_dirs:
        check.valid = False
        check.errors.append("No class subdirectories found under train/.")
        return check

    check.class_names = class_dirs

    # Validate class directories: generic multi-class (>= 2) unless explicit required_classes given
    if required_classes:
        for cls in required_classes:
            if cls not in class_dirs:
                check.valid = False
                check.errors.append(f"Required class directory missing: train/{cls}/")
    elif len(class_dirs) < 2:
        check.valid = False
        if class_dirs[0].lower() == "good":
            check.errors.append(
                "At least 2 class directories are required under train/ "
                "(found only 'good'; missing another class such as 'defective')."
            )
        else:
            check.errors.append(
                f"At least 2 class directories are required under train/ (found only '{class_dirs[0]}')."
            )

    # Count images per split/class
    for split in (*REQUIRED_SPLITS, *OPTIONAL_SPLITS):
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        split_counts: dict[str, int] = {}
        for cls_name in class_dirs:
            cls_dir = split_dir / cls_name
            if not cls_dir.is_dir():
                if split in REQUIRED_SPLITS:
                    check.valid = False
                    check.errors.append(f"Class directory missing in required split {split}/: {cls_name}/")
                else:
                    check.warnings.append(f"Class directory missing in {split}/: {cls_name}/")
                split_counts[cls_name] = 0
                continue
            count = sum(
                1 for f in cls_dir.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            )
            split_counts[cls_name] = count
            if count == 0 and split in REQUIRED_SPLITS:
                check.valid = False
                check.errors.append(f"Class '{cls_name}' has 0 images in required split '{split}/'.")

        check.split_counts[split] = split_counts

        total = sum(split_counts.values())
        if total == 0 and split in REQUIRED_SPLITS:
            check.valid = False
            check.errors.append(f"Split '{split}' has 0 images.")

    # Class imbalance warning
    train_counts = check.split_counts.get("train", {})
    if train_counts:
        min_count = min(train_counts.values())
        max_count = max(train_counts.values())
        if max_count > 0 and min_count / max_count < 0.5:
            check.warnings.append(
                f"Significant class imbalance in training set: "
                f"min={min_count}, max={max_count} (ratio {min_count/max_count:.2f})."
            )

    return check


# ---------------------------------------------------------------------------
# Run directory management
# ---------------------------------------------------------------------------

def _make_run_dir(trained_models_dir: Path, product_slug: str) -> Path:
    """Create a timestamped, non-colliding run directory.

    Layout: trained_models/<product_slug>/run_<timestamp>[_N]/
    """
    product_dir = trained_models_dir / product_slug
    product_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base = product_dir / f"run_{stamp}"
    run_dir = base
    idx = 1
    while run_dir.exists():
        run_dir = Path(f"{base}_{idx}")
        idx += 1
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


# ---------------------------------------------------------------------------
# Training result
# ---------------------------------------------------------------------------

TrainingStatus = Literal["pending", "running", "completed", "failed", "cancelled"]


@dataclass
class TrainingResult:
    status: TrainingStatus = "pending"
    run_dir: str = ""
    best_model_path: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    class_names: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    error_message: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    started_at: str = ""
    finished_at: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Core training function
# ---------------------------------------------------------------------------

def resolve_training_device(requested_device: str = "") -> tuple[str, str]:
    """Detect PyTorch CUDA/CPU availability and return (resolved_device, summary_note)."""
    req = (requested_device or "").strip()
    try:
        import torch
    except ImportError:
        if req and req.lower() not in {"auto", "cpu"}:
            raise ValueError("PyTorch is not installed; cannot use GPU device.")
        return "cpu", "PyTorch not imported during device probe; defaulting to cpu"

    cuda_ok = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    gpu_count = torch.cuda.device_count() if cuda_ok else 0

    if not req or req.lower() == "auto":
        if cuda_ok:
            try:
                _ = torch.zeros(1, device="cuda:0")
                name = torch.cuda.get_device_name(0)
                return "0", f"PyTorch {torch.__version__} · CUDA auto-selected (GPU 0: {name})"
            except Exception as exc:
                return "cpu", f"PyTorch {torch.__version__} · CUDA probe failed ({exc}); falling back to CPU"
        return "cpu", f"PyTorch {torch.__version__} · CUDA not available; using CPU"

    if req.lower() == "cpu":
        return "cpu", f"PyTorch {torch.__version__} · Using CPU (explicitly selected)"

    # Parse CUDA index ("0", "cuda", "cuda:0")
    idx = 0
    if req.lower() == "cuda":
        idx = 0
    elif req.lower().startswith("cuda:"):
        raw_idx = req.split(":", 1)[1]
        if not raw_idx.isdigit():
            raise ValueError(f"Invalid CUDA device specification '{requested_device}'.")
        idx = int(raw_idx)
    elif req.isdigit():
        idx = int(req)
    else:
        raise ValueError(
            f"Unsupported device '{requested_device}'. Use '', 'auto', 'cpu', '0', or 'cuda:0'."
        )

    if not cuda_ok or idx >= gpu_count:
        raise ValueError(
            f"Requested CUDA device '{requested_device}' is not available "
            f"(CUDA available={cuda_ok}, device_count={gpu_count}). Use 'cpu' or 'auto'."
        )
    try:
        _ = torch.zeros(1, device=f"cuda:{idx}")
        name = torch.cuda.get_device_name(idx)
    except Exception as exc:
        raise ValueError(f"CUDA device '{requested_device}' failed initialization: {exc}") from None

    return str(idx), f"PyTorch {torch.__version__} · Using CUDA GPU {idx} ({name})"


def _read_latest_csv_metrics(results_csv: Path) -> dict[str, float]:
    """Read normalized metrics from the last row of Ultralytics results.csv."""
    parsed: dict[str, float] = {}
    if not results_csv.is_file():
        return parsed
    try:
        with results_csv.open(encoding="utf-8") as handle:
            rows = [dict(r) for r in csv_mod.DictReader(handle)]
        if not rows:
            return parsed
        sanitized = {k.strip(): v.strip() for k, v in rows[-1].items() if k}
        key_map = {
            "metrics/accuracy_top1": "val_accuracy",
            "metrics/accuracy_top1(B)": "val_accuracy",
            "train/loss": "train_loss",
            "train/cls_loss": "train_loss",
            "val/loss": "val_loss",
            "val/cls_loss": "val_loss",
        }
        for src, dst in key_map.items():
            if src in sanitized and dst not in parsed:
                try:
                    parsed[dst] = float(sanitized[src])
                except (TypeError, ValueError):
                    pass
    except OSError:
        pass
    return parsed


def run_training(
    config: TrainingConfig,
    settings: Settings | None = None,
    progress_callback=None,
    event_callback=None,
) -> TrainingResult:
    """Execute a full YOLO classification training run.

    Args:
        config: Training hyper-parameters and paths.
        settings: Application settings (for trained_models_dir). Falls back to env.
        progress_callback: Optional callable(message: str) for live status updates.
        event_callback: Optional callable(dict) for structured stage/epoch/metric updates.

    Returns:
        TrainingResult with paths to artifacts and final metrics.
    """
    settings = settings or Settings.from_env()
    result = TrainingResult(config=config.to_dict())

    def _progress(msg: str) -> None:
        logger.info(msg)
        if progress_callback:
            progress_callback(msg)

    def _emit(**fields: Any) -> None:
        if event_callback:
            try:
                event_callback(fields)
            except Exception:
                logger.debug("event_callback failed", exc_info=True)

    # 1. Validate config
    _emit(current_stage="validating", total_epochs=config.epochs)
    config_errors = config.validate()
    if config_errors:
        result.status = "failed"
        result.error_message = "Invalid training configuration: " + "; ".join(config_errors)
        _progress(f"[ERROR] {result.error_message}")
        _emit(current_stage="failed", error_message=result.error_message)
        return result

    # 2. Validate dataset
    _progress("[1/5] Validating dataset structure...")
    ds_check = validate_dataset(config.dataset_dir)
    if not ds_check.valid:
        result.status = "failed"
        result.error_message = "Dataset validation failed: " + "; ".join(ds_check.errors)
        _progress(f"[ERROR] {result.error_message}")
        _emit(current_stage="failed", error_message=result.error_message)
        return result

    for w in ds_check.warnings:
        _progress(f"  [WARN] {w}")

    result.class_names = ds_check.class_names

    _progress(f"  Classes: {ds_check.class_names}")
    for split, counts in ds_check.split_counts.items():
        total = sum(counts.values())
        detail = ", ".join(f"{k}={v}" for k, v in counts.items())
        _progress(f"  {split}: {total} images ({detail})")

    # Resolve CPU / CUDA device explicitly
    try:
        resolved_device, device_note = resolve_training_device(config.device)
        _progress(f"  Device: {device_note}")
    except ValueError as exc:
        result.status = "failed"
        result.error_message = str(exc)
        _progress(f"[ERROR] {result.error_message}")
        _emit(current_stage="failed", error_message=result.error_message)
        return result

    # 3. Import Ultralytics (late import — only needed at training time)
    _emit(current_stage="starting")
    _progress("[2/5] Loading YOLO model...")
    try:
        try:
            import matplotlib
            matplotlib.use("Agg")
        except Exception:
            pass
        from ultralytics import YOLO
    except ImportError:
        result.status = "failed"
        result.error_message = (
            "Ultralytics is not installed. "
            "Install it with: pip install ultralytics"
        )
        _progress(f"[ERROR] {result.error_message}")
        _emit(current_stage="failed", error_message=result.error_message)
        return result

    # 4. Prepare run directory
    run_dir = _make_run_dir(settings.trained_models_dir, config.product_slug)
    result.run_dir = str(run_dir)
    _progress(f"  Run directory: {run_dir}")

    # On Windows, PyTorch DataLoader multiprocessing inside a background thread can deadlock.
    effective_workers = config.workers
    if os.name == "nt" and threading.current_thread() is not threading.main_thread() and effective_workers > 0:
        effective_workers = 0
        _progress("  Using DataLoader workers=0 in Windows background thread to prevent spawn deadlock.")

    # Save effective config for reproducibility
    effective_cfg = {**config.to_dict(), "resolved_device": resolved_device, "effective_workers": effective_workers}
    config_path = run_dir / "training_config.json"
    config_path.write_text(json.dumps(effective_cfg, indent=2), encoding="utf-8")

    # 5. Run training
    _progress(f"[3/5] Starting training: {config.model_name}, "
              f"epochs={config.epochs}, imgsz={config.image_size}, "
              f"batch={config.batch_size}, device={resolved_device}, workers={effective_workers}...")
    _emit(current_stage="starting", run_dir=str(run_dir), current_epoch=0, total_epochs=config.epochs, progress_pct=0.0)

    result.status = "running"
    result.started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    train_output_dir = run_dir / "train"

    try:
        # Build model
        model_spec = f"{config.model_name}.pt" if config.pretrained else config.model_name.replace("-cls", "-cls.yaml")
        model = YOLO(model_spec)

        if hasattr(model, "add_callback"):
            last_batch_report = [0.0]

            def _on_pretrain_routine_end(trainer) -> None:
                total_epochs = int(getattr(trainer, "epochs", config.epochs) or config.epochs)
                _emit(current_stage="training", current_epoch=0, total_epochs=total_epochs, progress_pct=0.0)
                _progress(f"  Dataloader initialized; training Epoch 1/{total_epochs}...")

            def _on_train_epoch_start(trainer) -> None:
                epoch_num = int(getattr(trainer, "epoch", 0)) + 1
                total_epochs = int(getattr(trainer, "epochs", config.epochs) or config.epochs)
                _emit(current_stage="training", current_epoch=epoch_num - 1, total_epochs=total_epochs)
                _progress(f"  Running Epoch {epoch_num}/{total_epochs}...")

            def _on_train_batch_end(trainer) -> None:
                now_mono = time.monotonic()
                batch_idx = getattr(trainer, "batch_i", None)
                if batch_idx is None:
                    return
                train_loader = getattr(trainer, "train_loader", None)
                total_batches = len(train_loader) if train_loader is not None else 0
                is_first = int(batch_idx) == 0
                if not is_first and (now_mono - last_batch_report[0]) < 5.0:
                    return
                last_batch_report[0] = now_mono
                epoch_num = int(getattr(trainer, "epoch", 0)) + 1
                total_epochs = int(getattr(trainer, "epochs", config.epochs) or config.epochs)
                msg = f"  Epoch {epoch_num}/{total_epochs}"
                if total_batches > 0:
                    msg += f" · batch {int(batch_idx) + 1}/{total_batches}"
                loss_val = getattr(trainer, "loss", None)
                if loss_val is not None:
                    try:
                        msg += f" · loss={float(loss_val):.4f}"
                    except (TypeError, ValueError):
                        pass
                _progress(msg)

            def _on_fit_epoch_end(trainer) -> None:
                try:
                    epoch_num = int(getattr(trainer, "epoch", 0)) + 1
                    total_epochs = max(1, int(getattr(trainer, "epochs", config.epochs) or config.epochs))
                    pct = round(min(100.0, max(0.0, (epoch_num / total_epochs) * 100.0)), 1)
                    metrics = getattr(trainer, "metrics", None) or {}
                    csv_metrics = _read_latest_csv_metrics(train_output_dir / "results.csv")

                    train_loss = csv_metrics.get("train_loss")
                    if train_loss is None:
                        loss_val = getattr(trainer, "loss", None)
                        if loss_val is not None:
                            try:
                                train_loss = float(loss_val)
                            except (TypeError, ValueError):
                                pass

                    val_loss = csv_metrics.get("val_loss")
                    if val_loss is None:
                        for vkey in ("val/loss", "val/cls_loss"):
                            if vkey in metrics:
                                try:
                                    val_loss = float(metrics[vkey])
                                    break
                                except (TypeError, ValueError):
                                    pass

                    val_acc = csv_metrics.get("val_accuracy")
                    if val_acc is None:
                        for akey in ("metrics/accuracy_top1", "metrics/accuracy_top1(B)"):
                            if akey in metrics:
                                try:
                                    val_acc = float(metrics[akey])
                                    break
                                except (TypeError, ValueError):
                                    pass

                    parts = [f"Epoch {epoch_num}/{total_epochs} ({pct:.0f}%)"]
                    if train_loss is not None:
                        parts.append(f"train_loss={train_loss:.4f}")
                    if val_loss is not None:
                        parts.append(f"val_loss={val_loss:.4f}")
                    if val_acc is not None:
                        parts.append(f"val_acc={val_acc * 100:.1f}%")

                    _emit(
                        current_stage="training",
                        current_epoch=epoch_num,
                        total_epochs=total_epochs,
                        progress_pct=pct,
                        train_loss=train_loss,
                        val_loss=val_loss,
                        val_accuracy=val_acc,
                    )
                    _progress("  " + " · ".join(parts))
                except Exception:
                    logger.debug("epoch callback failed", exc_info=True)

            def _on_train_end(_trainer) -> None:
                _emit(current_stage="validating_model")
                _progress("[4/5] Training loop finished; collecting artifacts...")

            for cb_name, cb_fn in (
                ("on_pretrain_routine_end", _on_pretrain_routine_end),
                ("on_train_epoch_start", _on_train_epoch_start),
                ("on_train_batch_end", _on_train_batch_end),
                ("on_fit_epoch_end", _on_fit_epoch_end),
                ("on_train_end", _on_train_end),
            ):
                try:
                    model.add_callback(cb_name, cb_fn)
                except Exception:
                    pass

        # Prepare training kwargs
        train_kwargs: dict[str, Any] = {
            "data": str(Path(config.dataset_dir).resolve()),
            "epochs": config.epochs,
            "imgsz": config.image_size,
            "batch": config.batch_size,
            "patience": config.patience,
            "device": resolved_device,
            "workers": effective_workers,
            "optimizer": config.optimizer,
            "lr0": config.lr0,
            "seed": config.seed,
            "project": str(run_dir),
            "name": "train",
            "exist_ok": True,
            "pretrained": config.pretrained,
            "verbose": True,
        }
        if resolved_device == "cpu":
            train_kwargs["amp"] = False

        # Merge any extra args
        train_kwargs.update(config.extra_args)

        # Remove None values so Ultralytics falls back to its own defaults
        train_kwargs = {k: v for k, v in train_kwargs.items() if v is not None}

        results = model.train(**train_kwargs)

    except Exception as exc:
        result.status = "failed"
        result.duration_seconds = round(time.monotonic() - t0, 2)
        result.finished_at = datetime.now(timezone.utc).isoformat()
        raw_err = f"{exc.__class__.__name__}: {exc}"
        if "out of memory" in raw_err.lower():
            result.error_message = (
                f"{raw_err}. Try lowering batch_size (e.g. 4 or 8), lowering image_size, or using device='cpu'."
            )
        else:
            result.error_message = raw_err
        _progress(f"[ERROR] Training failed: {result.error_message}")
        _emit(current_stage="failed", error_message=result.error_message, duration_seconds=result.duration_seconds)

        # Save partial result
        result_path = run_dir / "training_result.json"
        result_path.write_text(json.dumps(result.to_dict(), indent=2, default=str), encoding="utf-8")
        return result

    result.duration_seconds = round(time.monotonic() - t0, 2)
    result.finished_at = datetime.now(timezone.utc).isoformat()

    # 6. Collect & verify artifacts
    _emit(current_stage="validating_model")
    _progress("[4/5] Validating trained weights and extracting metrics...")

    # Locate best weights and ensure non-empty
    best_pt = train_output_dir / "weights" / "best.pt"
    last_pt = train_output_dir / "weights" / "last.pt"

    if best_pt.is_file() and best_pt.stat().st_size > 0:
        result.best_model_path = str(best_pt)
        _progress(f"  Best weights verified: {best_pt} ({best_pt.stat().st_size:,} bytes)")
    elif last_pt.is_file() and last_pt.stat().st_size > 0:
        result.best_model_path = str(last_pt)
        _progress(f"  Best weights not found; using last.pt: {last_pt} ({last_pt.stat().st_size:,} bytes)")
    else:
        result.status = "failed"
        result.error_message = "Training completed but no valid non-empty weight files were produced."
        _progress(f"[ERROR] {result.error_message}")
        _emit(current_stage="failed", error_message=result.error_message, duration_seconds=result.duration_seconds)
        result_path = run_dir / "training_result.json"
        result_path.write_text(json.dumps(result.to_dict(), indent=2, default=str), encoding="utf-8")
        return result

    # Extract metrics from results
    try:
        if hasattr(results, "results_dict"):
            result.metrics = {k: float(v) if hasattr(v, "__float__") else v
                              for k, v in results.results_dict.items()}
        elif hasattr(results, "top1") and hasattr(results, "top5"):
            result.metrics = {
                "top1_accuracy": float(results.top1),
                "top5_accuracy": float(results.top5),
            }

        # Also try reading results.csv for epoch-level metrics
        results_csv = train_output_dir / "results.csv"
        if results_csv.exists():
            with results_csv.open(encoding="utf-8") as f:
                reader = csv_mod.DictReader(f)
                rows = [dict(r) for r in reader]
            if rows:
                last_row = rows[-1]
                result.metrics["epochs_completed"] = len(rows)
                # Sanitize keys (Ultralytics adds spaces)
                sanitized = {k.strip(): v.strip() for k, v in last_row.items() if k}
                key_map = {
                    "metrics/accuracy_top1": "metrics_accuracy_top1",
                    "metrics/accuracy_top1(B)": "metrics_accuracy_top1",
                    "metrics/accuracy_top5": "metrics_accuracy_top5",
                    "metrics/accuracy_top5(B)": "metrics_accuracy_top5",
                    "train/loss": "train_loss",
                    "train/cls_loss": "train_loss",
                    "val/loss": "val_loss",
                    "val/cls_loss": "val_loss",
                }
                for src_key, dst_key in key_map.items():
                    if src_key in sanitized and dst_key not in result.metrics:
                        try:
                            result.metrics[dst_key] = float(sanitized[src_key])
                        except (ValueError, TypeError):
                            pass
    except Exception as exc:
        _progress(f"  [WARN] Could not parse detailed metrics: {exc}")

    result.status = "completed"
    final_val_acc = None
    for akey in ("metrics/accuracy_top1", "metrics/accuracy_top1(B)", "metrics_accuracy_top1", "top1_accuracy"):
        if isinstance(result.metrics.get(akey), (int, float)):
            final_val_acc = float(result.metrics[akey])
            break
    _emit(
        current_stage="completed",
        current_epoch=result.metrics.get("epochs_completed") or config.epochs,
        total_epochs=config.epochs,
        progress_pct=100.0,
        train_loss=result.metrics.get("train_loss"),
        val_loss=result.metrics.get("val_loss"),
        val_accuracy=final_val_acc,
        duration_seconds=result.duration_seconds,
    )
    _progress(f"[5/5] Training completed in {result.duration_seconds:.1f}s")
    if result.metrics:
        _progress(f"  Metrics: {json.dumps(result.metrics, indent=2)}")

    # Save result
    result_path = run_dir / "training_result.json"
    result_path.write_text(json.dumps(result.to_dict(), indent=2, default=str), encoding="utf-8")
    _progress(f"  Results saved to: {result_path}")

    return result


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Train a YOLO classification model.")
    parser.add_argument("--product", required=True, help="Product slug, e.g. 'tyre'")
    parser.add_argument("--dataset-dir", default=None, help="Dataset root (default: dataset/<product>)")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=SUPPORTED_MODELS, help="Model architecture")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE, help="Image size")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Training epochs")
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE, help="Early-stopping patience")
    parser.add_argument("--device", default="", help="Device: '', 'cpu', '0', 'cuda:0'")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--dry-run", action="store_true", help="Validate only, do not train")
    args = parser.parse_args()

    dataset_dir = args.dataset_dir or str(PROJECT_ROOT / "dataset" / args.product)

    config = TrainingConfig(
        product_slug=args.product,
        dataset_dir=dataset_dir,
        model_name=args.model,
        image_size=args.imgsz,
        epochs=args.epochs,
        batch_size=args.batch,
        patience=args.patience,
        device=args.device,
        lr0=args.lr0,
        seed=args.seed,
    )

    def cli_progress(msg: str) -> None:
        print(msg, flush=True)

    if args.dry_run:
        cli_progress("=== DRY RUN: validating config and dataset only ===")
        errors = config.validate()
        if errors:
            for e in errors:
                cli_progress(f"  [ERROR] {e}")
            return 1
        check = validate_dataset(dataset_dir)
        cli_progress(f"  Dataset valid: {check.valid}")
        cli_progress(f"  Classes: {check.class_names}")
        for split, counts in check.split_counts.items():
            cli_progress(f"  {split}: {dict(counts)}")
        for e in check.errors:
            cli_progress(f"  [ERROR] {e}")
        for w in check.warnings:
            cli_progress(f"  [WARN] {w}")
        return 0 if check.valid else 1

    result = run_training(config, progress_callback=cli_progress)
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
