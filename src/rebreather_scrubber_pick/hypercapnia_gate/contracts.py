"""Contracts for early CO2 breakthrough drift gating and damp-sorbent lot quarantine."""

from __future__ import annotations

from dataclasses import dataclass


class StaleGateVersionError(RuntimeError):
    """Raised when gate evaluation targets an outdated dive policy version epoch."""


@dataclass(frozen=True)
class GatePolicy:
    """Thresholds governing drift detection, damp-lot quarantine, and lot weighting."""

    drift_z_threshold: float = 2.75
    max_moisture_quarantine_pct: float = 18.5
    outlier_score_floor: float = -3.5
    min_lot_weight: float = 0.0001
    temperature: float = 1.0
    baseline_window: int = 8

    def __post_init__(self) -> None:
        if self.drift_z_threshold <= 0.0:
            raise ValueError("drift_z_threshold must be > 0")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be > 0")
        if self.baseline_window < 1:
            raise ValueError("baseline_window must be >= 1")


@dataclass(frozen=True)
class LotHealthSignal:
    """Aggregated sorbent health summary for a manufacturing canister lot."""

    dive_profile: str
    canister_sku: str
    lot_seq: int
    mean_score: float
    max_moisture_pct: float
    risk_logit: float
    sample_count: int

    def lot_key(self) -> str:
        return f"{self.dive_profile}|{self.canister_sku}|{self.lot_seq}"


@dataclass(frozen=True)
class LotWeightEntry:
    """Normalized lot selection weight and quarantine disposition."""

    lot_key: str
    normalized_weight: float
    quarantined: bool
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_key": self.lot_key,
            "normalized_weight": round(self.normalized_weight, 10),
            "quarantined": self.quarantined,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GateVerdict:
    """Gate evaluation report for a committed or candidate ranking batch."""

    version_epoch: int
    batch_key: str
    gate_status: str
    drift_detected: bool
    drift_score: float
    batch_mean_score: float
    quarantined_lots: tuple[str, ...]
    lot_weights: tuple[LotWeightEntry, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "version_epoch": self.version_epoch,
            "batch_key": self.batch_key,
            "gate_status": self.gate_status,
            "drift_detected": self.drift_detected,
            "drift_score": round(self.drift_score, 8),
            "batch_mean_score": round(self.batch_mean_score, 8),
            "quarantined_lots": list(self.quarantined_lots),
            "lot_weights": [entry.to_dict() for entry in self.lot_weights],
        }
