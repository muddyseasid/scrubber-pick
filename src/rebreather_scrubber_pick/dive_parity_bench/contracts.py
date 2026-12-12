"""Contracts for six-mode parity audit, fault replay, and linear memory benchmark."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModeRunOutcome:
    """Execution summary for one ranking mode during parity auditing."""

    mode: str
    checksum_sha256: str
    total_score_dec: str
    top_k_keys: tuple[str, ...]
    active_count: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "checksum_sha256": self.checksum_sha256,
            "total_score_dec": self.total_score_dec,
            "top_k_keys": list(self.top_k_keys),
            "active_count": self.active_count,
            "elapsed_ms": round(self.elapsed_ms, 4),
        }


@dataclass(frozen=True)
class ParityAuditReport:
    """Cross-mode parity comparison report across all six execution paths."""

    all_match: bool
    reference_checksum: str
    modes: tuple[ModeRunOutcome, ...]
    mismatches: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "all_match": self.all_match,
            "reference_checksum": self.reference_checksum,
            "modes": [m.to_dict() for m in self.modes],
            "mismatches": list(self.mismatches),
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Comprehensive fault-injection and invariant replay report."""

    all_passed: bool
    parity_passed: bool
    retraction_passed: bool
    rollback_fencing_passed: bool
    stale_epoch_rejected: bool
    idempotent_replay_passed: bool
    conflict_rejected: bool
    details: dict[str, object]
    reinspection_passed: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "all_passed": self.all_passed,
            "parity_passed": self.parity_passed,
            "retraction_passed": self.retraction_passed,
            "rollback_fencing_passed": self.rollback_fencing_passed,
            "stale_epoch_rejected": self.stale_epoch_rejected,
            "idempotent_replay_passed": self.idempotent_replay_passed,
            "conflict_rejected": self.conflict_rejected,
            "reinspection_passed": self.reinspection_passed,
            "details": self.details,
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, tail latency, and tracemalloc peak memory metrics."""

    items: int
    batches: int
    total_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    bytes_per_item: float

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "batches": self.batches,
            "total_ms": round(self.total_ms, 4),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
        }
