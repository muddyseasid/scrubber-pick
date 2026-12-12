"""Data contracts for CCR soda-lime canister candidate intake."""

from __future__ import annotations

from dataclasses import dataclass, field


def canonical_key_str(dive_profile: str, canister_sku: str, lot_seq: int) -> str:
    """Build deterministic string form of a canonical canister identity."""
    return f"{dive_profile}|{canister_sku}|{lot_seq}"


@dataclass(frozen=True)
class CanisterCandidate:
    """Raw candidate soda-lime canister record for a cave-dive profile."""

    dive_profile: str
    canister_sku: str
    lot_seq: int
    mesh_grade: float
    dwell_minutes: float
    water_temp_c: float
    depth_m: float
    rmv_lpm: float
    moisture_pct: float
    inspected_epoch_s: int
    is_padded: bool = False
    is_expired: bool = False
    shard_tag: str = ""
    retracted: bool = False

    def identity_tuple(self) -> tuple[str, str, int]:
        return (self.dive_profile, self.canister_sku, self.lot_seq)

    def canonical_key(self) -> str:
        return canonical_key_str(self.dive_profile, self.canister_sku, self.lot_seq)

    def to_payload_dict(self) -> dict[str, object]:
        """Serialize to the JSON payload shape understood by ``from_payload_dict``."""
        return {
            "dive_profile": self.dive_profile,
            "canister_sku": self.canister_sku,
            "lot_seq": self.lot_seq,
            "mesh_grade": self.mesh_grade,
            "dwell_minutes": self.dwell_minutes,
            "water_temp_c": self.water_temp_c,
            "depth_m": self.depth_m,
            "rmv_lpm": self.rmv_lpm,
            "moisture_pct": self.moisture_pct,
            "inspected_epoch_s": self.inspected_epoch_s,
            "is_padded": self.is_padded,
            "is_expired": self.is_expired,
            "shard_tag": self.shard_tag,
            "retracted": self.retracted,
        }


@dataclass(frozen=True)
class IntakePolicy:
    """Validation and causal cutoff policy for canister lot intake."""

    causal_cutoff_epoch_s: int = 1760000000
    min_depth_m: float = 5.0
    max_depth_m: float = 220.0
    min_temp_c: float = 1.0
    max_temp_c: float = 34.0
    max_moisture_pct: float = 22.0
    shard_count: int = 4

    def __post_init__(self) -> None:
        if self.shard_count < 1:
            raise ValueError("shard_count must be >= 1")
        if self.min_depth_m > self.max_depth_m:
            raise ValueError("min_depth_m cannot exceed max_depth_m")
        if self.min_temp_c > self.max_temp_c:
            raise ValueError("min_temp_c cannot exceed max_temp_c")


@dataclass(frozen=True)
class SanitizedCandidate:
    """Validated and canonically sharded canister candidate."""

    dive_profile: str
    canister_sku: str
    lot_seq: int
    canonical_key: str
    shard_id: int
    mesh_grade: float
    dwell_minutes: float
    water_temp_c: float
    depth_m: float
    rmv_lpm: float
    moisture_pct: float
    inspected_epoch_s: int
    raw_co2_margin: float
    raw_wob_index: float
    raw_thermal_factor: float

    def sort_key(self) -> tuple[str, str, int]:
        return (self.dive_profile, self.canister_sku, self.lot_seq)


@dataclass(frozen=True)
class IntakeSummary:
    """Accounting counts produced during candidate batch ingestion."""

    total_received: int
    accepted: int
    padded_dropped: int
    expired_dropped: int
    non_finite_dropped: int
    future_leaked_dropped: int
    out_of_bounds_dropped: int
    duplicate_dropped: int
    shard_counts: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class IntakeBatchResult:
    """Combined output of sanitized candidates and intake accounting."""

    candidates: tuple[SanitizedCandidate, ...]
    summary: IntakeSummary
