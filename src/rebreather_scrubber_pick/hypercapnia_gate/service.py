"""Cross-batch CO2 breakthrough drift detector and damp-sorbent lot quarantine."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Sequence

from ..dive_shard_fold.contracts import ScoredEntry
from .contracts import (
    GatePolicy,
    GateVerdict,
    LotHealthSignal,
    LotWeightEntry,
    StaleGateVersionError,
)


class HypercapniaGateService:
    """Evaluates lot-level moisture quarantine, overflow-safe lot weights, and cross-batch drift."""

    def __init__(self, policy: GatePolicy | None = None) -> None:
        self._policy = policy or GatePolicy()
        self._active_version: int = 0
        self._baseline_history: list[tuple[int, float]] = []
        self._quarantine_history: dict[str, int] = {}
        self._last_verdict: GateVerdict | None = None

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def policy(self) -> GatePolicy:
        return self._policy

    @property
    def last_verdict(self) -> GateVerdict | None:
        return self._last_verdict

    @property
    def quarantined_lots(self) -> frozenset[str]:
        return frozenset(self._quarantine_history.keys())

    def stable_shifted_weights(
        self, logits: Sequence[float], *, temperature: float | None = None
    ) -> list[float]:
        """Compute overflow/underflow-safe normalized exponential weights from arbitrary logits."""
        if not logits:
            return []
        temp = self._policy.temperature if temperature is None else temperature
        if temp <= 0.0:
            raise ValueError("temperature must be > 0")

        scaled = [val / temp for val in logits]
        max_val = max(scaled)
        # Shift by max_val so every exponent argument is <= 0.0, preventing OverflowError.
        shifted_exps: list[float] = []
        for s in scaled:
            diff = s - max_val
            if diff < -740.0:
                shifted_exps.append(0.0)
            else:
                shifted_exps.append(math.exp(diff))

        denom = math.fsum(shifted_exps)
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / len(logits)
            return [uniform for _ in logits]
        return [val / denom for val in shifted_exps]

    def build_lot_signals(self, entries: Sequence[ScoredEntry]) -> tuple[LotHealthSignal, ...]:
        """Aggregate canonical scored entries into deterministic lot-level health signals."""
        grouped: dict[tuple[str, str, int], list[ScoredEntry]] = {}
        for entry in entries:
            key = (entry.dive_profile, entry.canister_sku, entry.lot_seq)
            grouped.setdefault(key, []).append(entry)

        signals: list[LotHealthSignal] = []
        for key in sorted(grouped.keys()):
            group = grouped[key]
            scores = [float(Decimal(item.score_exact)) for item in group]
            mean_score = math.fsum(scores) / len(scores)
            max_moisture = max(item.moisture_pct for item in group)
            # Higher score and optimal hydration yield higher selection logit.
            hydration_pen = max(0.0, max_moisture - 16.5) * 0.45
            risk_logit = mean_score - hydration_pen
            signals.append(
                LotHealthSignal(
                    dive_profile=key[0],
                    canister_sku=key[1],
                    lot_seq=key[2],
                    mean_score=mean_score,
                    max_moisture_pct=max_moisture,
                    risk_logit=risk_logit,
                    sample_count=len(group),
                )
            )
        return tuple(signals)

    def _compute_drift_z(self, current_mean: float) -> tuple[bool, float]:
        """Compare current batch mean score against trailing baseline window."""
        window_vals = [val for _, val in self._baseline_history[-self._policy.baseline_window :]]
        if len(window_vals) < 2:
            return False, 0.0

        min_v = min(window_vals)
        max_v = max(window_vals)
        anchor = (min_v + max_v) * 0.5
        shifted = [v - anchor for v in window_vals]
        mean_shifted = math.fsum(shifted) / len(shifted)
        baseline_mean = anchor + mean_shifted
        var = math.fsum((d - mean_shifted) ** 2 for d in shifted) / len(shifted)
        std = math.sqrt(max(0.0, var))

        if std <= 1e-9:
            delta = abs(current_mean - baseline_mean)
            drift_score = delta / 0.05 if delta > 1e-6 else 0.0
        else:
            drift_score = abs(current_mean - baseline_mean) / std

        return drift_score >= self._policy.drift_z_threshold, drift_score

    def evaluate_signals(
        self,
        signals: Sequence[LotHealthSignal],
        *,
        batch_key: str,
        version_epoch: int,
    ) -> GateVerdict:
        """Quarantine damp/outlier lots, weight active lots safely, and detect cross-batch drift."""
        if version_epoch < self._active_version:
            raise StaleGateVersionError(
                f"stale gate version {version_epoch} < active {self._active_version}"
            )

        ordered = sorted(signals, key=lambda sig: sig.lot_key())
        active_signals: list[LotHealthSignal] = []
        quarantined_reasons: dict[str, str] = {}

        for sig in ordered:
            lkey = sig.lot_key()
            if sig.max_moisture_pct > self._policy.max_moisture_quarantine_pct:
                quarantined_reasons[lkey] = (
                    f"damp_sorbent_moisture_{sig.max_moisture_pct:.2f}pct"
                )
                self._quarantine_history[lkey] = version_epoch
            elif sig.mean_score < self._policy.outlier_score_floor:
                quarantined_reasons[lkey] = f"outlier_score_{sig.mean_score:.3f}"
                self._quarantine_history[lkey] = version_epoch
            else:
                active_signals.append(sig)

        active_weights = self.stable_shifted_weights([sig.risk_logit for sig in active_signals])
        weight_by_key = {
            sig.lot_key(): wt for sig, wt in zip(active_signals, active_weights)
        }

        weight_entries: list[LotWeightEntry] = []
        for sig in ordered:
            lkey = sig.lot_key()
            if lkey in quarantined_reasons:
                weight_entries.append(
                    LotWeightEntry(
                        lot_key=lkey,
                        normalized_weight=0.0,
                        quarantined=True,
                        reason=quarantined_reasons[lkey],
                    )
                )
            else:
                weight_entries.append(
                    LotWeightEntry(
                        lot_key=lkey,
                        normalized_weight=weight_by_key[lkey],
                        quarantined=False,
                        reason="active",
                    )
                )

        if active_signals:
            batch_mean = math.fsum(sig.mean_score for sig in active_signals) / len(active_signals)
        elif ordered:
            batch_mean = math.fsum(sig.mean_score for sig in ordered) / len(ordered)
        else:
            batch_mean = 0.0

        drift_detected, drift_score = self._compute_drift_z(batch_mean)
        if active_signals:
            self._baseline_history.append((version_epoch, batch_mean))

        if drift_detected:
            status = "DRIFT_ALERT"
        elif quarantined_reasons:
            status = "QUARANTINE_ACTIVE"
        else:
            status = "PASS"

        self._active_version = version_epoch
        verdict = GateVerdict(
            version_epoch=version_epoch,
            batch_key=batch_key,
            gate_status=status,
            drift_detected=drift_detected,
            drift_score=drift_score,
            batch_mean_score=batch_mean,
            quarantined_lots=tuple(sorted(quarantined_reasons.keys())),
            lot_weights=tuple(weight_entries),
        )
        self._last_verdict = verdict
        return verdict

    def evaluate_entries(
        self,
        entries: Sequence[ScoredEntry],
        *,
        batch_key: str,
        version_epoch: int,
    ) -> GateVerdict:
        """Convenience wrapper evaluating scored entries directly."""
        signals = self.build_lot_signals(entries)
        return self.evaluate_signals(signals, batch_key=batch_key, version_epoch=version_epoch)

    def reset_to_version(self, target_version: int) -> int:
        """Fence drift history and lot quarantines strictly newer than target_version."""
        if target_version < 0:
            raise ValueError("target_version must be >= 0")

        before_hist = len(self._baseline_history)
        self._baseline_history = [
            (ep, val) for ep, val in self._baseline_history if ep <= target_version
        ]
        removed_quarantine = [
            key for key, ep in self._quarantine_history.items() if ep > target_version
        ]
        for key in removed_quarantine:
            del self._quarantine_history[key]

        if self._last_verdict is not None and self._last_verdict.version_epoch > target_version:
            self._last_verdict = None

        self._active_version = target_version
        return (before_hist - len(self._baseline_history)) + len(removed_quarantine)
