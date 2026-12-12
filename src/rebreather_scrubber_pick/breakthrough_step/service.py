"""L2-proximal micro-batch ranking gradient accumulator with version fencing."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Sequence

from ..dive_shard_fold.contracts import FoldWeights, ScoredEntry
from .contracts import FeedbackLabel, ProximalStepConfig, StaleEpochError, StepReceipt, WeightSnapshot

QUANT_12 = Decimal("0.000000000001")


class BreakthroughStepService:
    """Accumulates ranking gradients across micro-batches with exact order invariance."""

    def __init__(self, initial_weights: FoldWeights | None = None, config: ProximalStepConfig | None = None) -> None:
        self._config = config or ProximalStepConfig()
        base = initial_weights or FoldWeights()
        self._prior_weights = base
        self._weights = base
        self._step_index: int = 0
        self._active_version: int = base.version_epoch
        self._staged_by_key: dict[str, tuple[Decimal, Decimal, Decimal, Decimal, Decimal]] = {}
        self._staged_micro_batches: int = 0
        self._history: dict[int, WeightSnapshot] = {
            base.version_epoch: WeightSnapshot(0, base.version_epoch, base)
        }

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def current_weights(self) -> FoldWeights:
        return self._weights

    @property
    def step_index(self) -> int:
        return self._step_index

    @property
    def staged_count(self) -> int:
        return len(self._staged_by_key)

    def _compensated_sum(self, values: Sequence[Decimal]) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = self._config.precision_digits
            total = Decimal("0")
            comp = Decimal("0")
            for term in values:
                tentative = total + term
                if abs(total) >= abs(term):
                    comp += (total - tentative) + term
                else:
                    comp += (term - tentative) + total
                total = tentative
            return total + comp

    def _effective_lr(self) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = self._config.precision_digits
            return self._config.base_lr / (Decimal("1") + (self._config.decay_rate * Decimal(self._step_index)))

    def stage_micro_batch(
        self, scored_entries: Sequence[ScoredEntry], feedback: Sequence[FeedbackLabel], *, version_epoch: int
    ) -> int:
        """Stage per-sample ranking gradients keyed by canonical_key for order-invariant reduction."""
        if version_epoch != self._active_version:
            raise StaleEpochError(f"staged gradient epoch {version_epoch} != active epoch {self._active_version}")

        entry_map = {entry.canonical_key: entry for entry in scored_entries}
        added = 0
        with localcontext() as ctx:
            ctx.prec = self._config.precision_digits
            for label in feedback:
                if not (math.isfinite(label.observed_margin_score) and math.isfinite(label.sample_weight)):
                    continue
                entry = entry_map.get(label.canonical_key)
                if entry is None:
                    continue
                weight = Decimal(str(label.sample_weight))
                err = (Decimal(entry.score_exact) - Decimal(str(label.observed_margin_score))) * weight
                self._staged_by_key[label.canonical_key] = (
                    err * Decimal(entry.z_co2_margin),
                    err * Decimal(entry.z_wob_index),
                    err * Decimal(entry.z_thermal_factor),
                    err,
                    weight,
                )
                added += 1

        if added > 0:
            self._staged_micro_batches += 1
        return added

    def apply_staged_step(
        self, *, version_epoch: int, next_version_epoch: int | None = None, force: bool = True
    ) -> StepReceipt:
        """Reduce staged gradients in canonical key order, clip norm, and apply proximal update."""
        if version_epoch != self._active_version:
            raise StaleEpochError(f"step apply epoch {version_epoch} != active epoch {self._active_version}")

        target_epoch = self._active_version if next_version_epoch is None else next_version_epoch
        lr = self._effective_lr()
        if not self._staged_by_key or (not force and self._staged_micro_batches < self._config.accum_micro_steps):
            return StepReceipt(
                False, self._step_index, self._active_version,
                f"{lr.quantize(QUANT_12, rounding=ROUND_HALF_EVEN):.12f}", "0.000000000000", False,
                len(self._staged_by_key), self._weights,
            )

        ordered_keys = sorted(self._staged_by_key.keys())
        sample_count = len(ordered_keys)
        with localcontext() as ctx:
            ctx.prec = self._config.precision_digits
            sum_w = self._compensated_sum([self._staged_by_key[k][4] for k in ordered_keys])
            denom = sum_w if sum_w > Decimal("0") else Decimal(sample_count)
            grads = [self._compensated_sum([self._staged_by_key[k][i] for k in ordered_keys]) / denom for i in range(4)]

            grad_sq = sum((g * g for g in grads), Decimal("0"))
            grad_norm = grad_sq.sqrt() if grad_sq > Decimal("0") else Decimal("0")
            clipped = grad_norm > self._config.max_grad_norm
            if clipped:
                scale = self._config.max_grad_norm / grad_norm
                grads = [g * scale for g in grads]

            cur_vec = self._weights.as_decimals()
            pri_vec = self._prior_weights.as_decimals()
            lam = self._config.l2_prox_lambda
            prox_denom = Decimal("1") + (lr * lam)
            updated = [
                ((cur_vec[i] - (lr * grads[i]) + (lr * lam * pri_vec[i])) / prox_denom).quantize(
                    QUANT_12, rounding=ROUND_HALF_EVEN
                )
                for i in range(4)
            ]
            norm_q = grad_norm.quantize(QUANT_12, rounding=ROUND_HALF_EVEN)
            lr_q = lr.quantize(QUANT_12, rounding=ROUND_HALF_EVEN)

        new_weights = FoldWeights(
            f"{updated[0]:.12f}", f"{updated[1]:.12f}", f"{updated[2]:.12f}", f"{updated[3]:.12f}", target_epoch
        )
        self._weights = new_weights
        self._step_index += 1
        self._active_version = target_epoch
        self._staged_by_key.clear()
        self._staged_micro_batches = 0
        self._history[target_epoch] = WeightSnapshot(
            self._step_index, target_epoch, new_weights, f"{norm_q:.12f}", clipped
        )
        return StepReceipt(
            True, self._step_index, target_epoch, f"{lr_q:.12f}", f"{norm_q:.12f}", clipped, sample_count, new_weights
        )

    def advance_epoch(self, new_version_epoch: int) -> None:
        """Record current weights under a newly committed version epoch without stepping."""
        if new_version_epoch < self._active_version:
            raise StaleEpochError(f"cannot advance epoch backwards from {self._active_version} to {new_version_epoch}")
        self._active_version = new_version_epoch
        self._weights = FoldWeights(
            self._weights.w_co2, self._weights.w_wob, self._weights.w_thermal, self._weights.bias, new_version_epoch
        )
        self._history[new_version_epoch] = WeightSnapshot(self._step_index, new_version_epoch, self._weights)

    def rollback_to_version(
        self, target_version: int, restored_weights: FoldWeights | None = None
    ) -> WeightSnapshot:
        """Atomically wipe staged gradient buffers and restore weights to target_version."""
        if target_version < 0:
            raise ValueError("target_version must be >= 0")

        self._staged_by_key.clear()
        self._staged_micro_batches = 0
        for ver in [ep for ep in self._history if ep > target_version]:
            del self._history[ver]

        if target_version in self._history and restored_weights is None:
            snap = self._history[target_version]
            self._weights, self._step_index, self._active_version = snap.weights, snap.step_index, target_version
            return snap

        weights = restored_weights or self._prior_weights
        fenced = FoldWeights(weights.w_co2, weights.w_wob, weights.w_thermal, weights.bias, target_version)
        step_idx = self._history[target_version].step_index if target_version in self._history else 0
        snap = WeightSnapshot(step_idx, target_version, fenced)
        self._weights, self._step_index, self._active_version = fenced, step_idx, target_version
        self._history[target_version] = snap
        return snap
