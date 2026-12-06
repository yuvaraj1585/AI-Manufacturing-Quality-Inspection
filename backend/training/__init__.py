"""Model training package for AI quality inspection."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.training.train_classifier import (
        TrainingConfig,
        TrainingResult,
        run_training,
        validate_dataset,
    )

__all__ = [
    "TrainingConfig",
    "TrainingResult",
    "run_training",
    "validate_dataset",
]


def __getattr__(name: str):
    """Safely resolve public symbols on demand to avoid eager import warnings with runpy."""
    if name in __all__:
        from backend.training import train_classifier
        return getattr(train_classifier, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + __all__)
