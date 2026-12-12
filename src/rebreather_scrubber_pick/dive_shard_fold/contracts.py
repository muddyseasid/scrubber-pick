"""Contracts for compensated decimal shard folding and deterministic Top-K ranking."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class FoldWeights:
    """Linear ranking weights and bias in exact decimal representation."""

    w_co2: str = "0.52"
    w_wob: str = "-0.31"
    w_thermal: str = "0.17"
    bias: str = "0.05"
    version_epoch: int = 0

    def as_decimals(self) -> tuple[Decimal, Decimal, Decimal, Decimal]:
        return (
            Decimal(self.w_co2),
            Decimal(self.w_wob),
            Decimal(self.w_thermal),
            Decimal(self.bias),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "w_co2": self.w_co2,
            "w_wob": self.w_wob,
            "w_thermal": self.w_thermal,
            "bias": self.bias,
            "version_epoch": self.version_epoch,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> FoldWeights:
        return cls(
            w_co2=str(payload["w_co2"]),
            w_wob=str(payload["w_wob"]),
            w_thermal=str(payload["w_thermal"]),
            bias=str(payload["bias"]),
            version_epoch=int(payload.get("version_epoch", 0)),
        )


@dataclass(frozen=True)
class ScoredEntry:
    """Intermediate high-precision score record for one active canister."""

    dive_profile: str
    canister_sku: str
    lot_seq: int
    canonical_key: str
    shard_id: int
    moisture_pct: float
    z_co2_margin: str
    z_wob_index: str
    z_thermal_factor: str
    score_exact: str

    def identity_key(self) -> tuple[str, str, int]:
        return (self.dive_profile, self.canister_sku, self.lot_seq)


@dataclass(frozen=True)
class ShardAccumulator:
    """Associative shard-level fold summary preserving canonical items."""

    shard_id: int
    item_count: int
    total_score_dec: str
    entries: tuple[ScoredEntry, ...]


@dataclass(frozen=True)
class RankedCanister:
    """Deterministic Top-K canister ranking row."""

    rank: int
    dive_profile: str
    canister_sku: str
    lot_seq: int
    canonical_key: str
    shard_id: int
    score_dec: str
    score_float: float

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "dive_profile": self.dive_profile,
            "canister_sku": self.canister_sku,
            "lot_seq": self.lot_seq,
            "canonical_key": self.canonical_key,
            "shard_id": self.shard_id,
            "score_dec": self.score_dec,
            "score_float": self.score_float,
        }


@dataclass(frozen=True)
class FoldResult:
    """Deterministic ranking and compensated fold totals for a batch execution."""

    mode: str
    top_k: int
    ranked: tuple[RankedCanister, ...]
    all_entries: tuple[ScoredEntry, ...]
    total_active: int
    retracted_count: int
    total_score_dec: str
    mean_score_dec: str
    checksum_sha256: str
    version_epoch: int
