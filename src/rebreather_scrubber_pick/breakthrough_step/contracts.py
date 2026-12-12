"""Contracts for L2-proximal micro-batch ranking gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from ..dive_shard_fold.contracts import FoldWeights


class StaleEpochError(RuntimeError):
    """Raised when a gradient stage or apply call targets an outdated version epoch."""


@dataclass(frozen=True)
class FeedbackLabel:
    """Observed CO2 breakthrough safety margin label for a ranked canister."""

    canonical_key: str
    observed_margin_score: float
    sample_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.sample_weight <= 0.0:
            raise ValueError("sample_weight must be > 0")


@dataclass(frozen=True)
class ProximalStepConfig:
    """Hyperparameters for regularized proximal ranking weight updates."""

    base_lr: Decimal = Decimal("0.08")
    l2_prox_lambda: Decimal = Decimal("0.05")
    max_grad_norm: Decimal = Decimal("1.50")
    decay_rate: Decimal = Decimal("0.10")
    accum_micro_steps: int = 2
    precision_digits: int = 34

    def __post_init__(self) -> None:
        if self.base_lr <= Decimal("0"):
            raise ValueError("base_lr must be > 0")
        if self.l2_prox_lambda < Decimal("0"):
            raise ValueError("l2_prox_lambda must be >= 0")
        if self.max_grad_norm <= Decimal("0"):
            raise ValueError("max_grad_norm must be > 0")
        if self.accum_micro_steps < 1:
            raise ValueError("accum_micro_steps must be >= 1")


@dataclass(frozen=True)
class WeightSnapshot:
    """Versioned ranking weight state checkpoint."""

    step_index: int
    version_epoch: int
    weights: FoldWeights
    last_grad_norm: str = "0.000000000000"
    clipped: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "step_index": self.step_index,
            "version_epoch": self.version_epoch,
            "weights": self.weights.to_dict(),
            "last_grad_norm": self.last_grad_norm,
            "clipped": self.clipped,
        }


@dataclass(frozen=True)
class StepReceipt:
    """Result returned after applying accumulated proximal ranking gradients."""

    applied: bool
    step_index: int
    version_epoch: int
    effective_lr: str
    grad_norm: str
    clipped: bool
    staged_samples: int
    weights_after: FoldWeights
