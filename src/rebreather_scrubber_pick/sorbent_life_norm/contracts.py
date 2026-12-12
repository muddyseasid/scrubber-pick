"""Contracts for shift-invariant sorbent life feature scaling."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class NormConfig:
    """Precision and numerical guard configuration for feature scaling."""

    epsilon_std: Decimal = Decimal("1e-12")
    clip_z: Decimal = Decimal("8.0")
    precision_digits: int = 34

    def __post_init__(self) -> None:
        if self.precision_digits < 18:
            raise ValueError("precision_digits must be >= 18")
        if self.epsilon_std <= Decimal("0"):
            raise ValueError("epsilon_std must be > 0")
        if self.clip_z <= Decimal("0"):
            raise ValueError("clip_z must be > 0")


@dataclass(frozen=True)
class ProfileScaleFrame:
    """Shift-invariant per-profile statistics anchored around feature midrange."""

    dive_profile: str
    count: int
    version_epoch: int
    anchor_co2: str
    mean_co2: str
    std_co2: str
    anchor_wob: str
    mean_wob: str
    std_wob: str
    anchor_thermal: str
    mean_thermal: str
    std_thermal: str
    zero_var_fields: tuple[str, ...] = ()

    @classmethod
    def empty(cls, dive_profile: str, version_epoch: int) -> ProfileScaleFrame:
        return cls(
            dive_profile=dive_profile,
            count=0,
            version_epoch=version_epoch,
            anchor_co2="0",
            mean_co2="0",
            std_co2="0",
            anchor_wob="0",
            mean_wob="0",
            std_wob="0",
            anchor_thermal="0",
            mean_thermal="0",
            std_thermal="0",
            zero_var_fields=("co2_margin", "wob_index", "thermal_factor"),
        )


@dataclass(frozen=True)
class ScaledCandidate:
    """Candidate with shift-invariant standardized sorbent features."""

    dive_profile: str
    canister_sku: str
    lot_seq: int
    canonical_key: str
    shard_id: int
    moisture_pct: float
    z_co2_margin: str
    z_wob_index: str
    z_thermal_factor: str
    scale_version: int

    def sort_key(self) -> tuple[str, str, int]:
        return (self.dive_profile, self.canister_sku, self.lot_seq)


@dataclass(frozen=True)
class NormBatchResult:
    """Normalized candidates alongside per-profile scale frames."""

    scaled: tuple[ScaledCandidate, ...]
    frames: dict[str, ProfileScaleFrame]
    version_epoch: int
