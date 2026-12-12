"""Proximal breakthrough gradient step subpackage exports."""

from .contracts import (
    FeedbackLabel,
    ProximalStepConfig,
    StaleEpochError,
    StepReceipt,
    WeightSnapshot,
)
from .service import BreakthroughStepService

__all__ = [
    "BreakthroughStepService",
    "FeedbackLabel",
    "ProximalStepConfig",
    "StaleEpochError",
    "StepReceipt",
    "WeightSnapshot",
]
