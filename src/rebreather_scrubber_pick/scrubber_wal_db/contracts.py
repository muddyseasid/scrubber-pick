"""Contracts and error types for SQLite WAL scrubber ranking ledger."""

from __future__ import annotations

from dataclasses import dataclass


class OptimisticConcurrencyError(RuntimeError):
    """Raised when a commit's expected_version does not match the active WAL version."""


class BatchKeyConflictError(RuntimeError):
    """Raised when an existing batch_key is re-submitted with a differing payload digest."""


@dataclass(frozen=True)
class CommitRequest:
    """Atomic WAL commit payload for one ranked scrubber batch."""

    batch_key: str
    expected_version: int
    mode: str
    top_k_json: str
    checksum_sha256: str
    weights_json: str
    gate_status: str
    item_count: int
    payload_digest: str
    candidate_payload_json: str = ""


@dataclass(frozen=True)
class CommitReceipt:
    """Outcome of a WAL batch commit or idempotent replay."""

    version_epoch: int
    batch_key: str
    replayed: bool
    checksum_sha256: str
    gate_status: str
    item_count: int


@dataclass(frozen=True)
class VersionRecord:
    """Persisted scrubber version checkpoint row."""

    version_epoch: int
    batch_key: str
    mode: str
    checksum_sha256: str
    weights_json: str
    gate_status: str
    item_count: int
    status: str
    created_epoch_s: int

    def to_dict(self) -> dict[str, object]:
        return {
            "version_epoch": self.version_epoch,
            "batch_key": self.batch_key,
            "mode": self.mode,
            "checksum_sha256": self.checksum_sha256,
            "gate_status": self.gate_status,
            "item_count": self.item_count,
            "status": self.status,
            "created_epoch_s": self.created_epoch_s,
        }


@dataclass(frozen=True)
class RetractionRecord:
    """Persisted late canister retraction entry."""

    canonical_key: str
    reason: str
    retracted_at_version: int
    created_epoch_s: int

    def to_dict(self) -> dict[str, object]:
        return {
            "canonical_key": self.canonical_key,
            "reason": self.reason,
            "retracted_at_version": self.retracted_at_version,
            "created_epoch_s": self.created_epoch_s,
        }


@dataclass(frozen=True)
class RollbackReceipt:
    """Outcome of an atomic SQLite WAL version rollback."""

    from_version: int
    target_version: int
    reverted_versions: int
    cleared_retractions: int
    restored_weights_json: str
    status: str
    fenced_inspections: int = 0


@dataclass(frozen=True)
class InspectionRecordRow:
    """Persisted supplementary-inspection event and derived disposition."""

    inspection_key: str
    canonical_key: str
    order_kind: int
    order_seq: int
    inspected_epoch_s: int
    payload_json: str
    disposition: str
    reason: str
    applied_version: int
    status: str
    payload_digest: str
    created_epoch_s: int

    def to_dict(self) -> dict[str, object]:
        return {
            "inspection_key": self.inspection_key,
            "canonical_key": self.canonical_key,
            "order_key": [self.order_kind, self.order_seq, self.inspected_epoch_s],
            "inspected_epoch_s": self.inspected_epoch_s,
            "payload": json_loads(self.payload_json),
            "disposition": self.disposition,
            "reason": self.reason,
            "applied_version": self.applied_version,
            "status": self.status,
            "payload_digest": self.payload_digest,
            "created_epoch_s": self.created_epoch_s,
        }


@dataclass(frozen=True)
class AuditEventRow:
    """Append-only audit trail row carrying a disposition/rollback reason."""

    audit_id: int
    event_type: str
    canonical_key: str
    inspection_key: str
    version_epoch: int
    reason: str
    detail_json: str
    created_epoch_s: int

    def to_dict(self) -> dict[str, object]:
        return {
            "audit_id": self.audit_id,
            "event_type": self.event_type,
            "canonical_key": self.canonical_key,
            "inspection_key": self.inspection_key,
            "version_epoch": self.version_epoch,
            "reason": self.reason,
            "detail": json_loads(self.detail_json),
            "created_epoch_s": self.created_epoch_s,
        }


@dataclass(frozen=True)
class InspectionSubmissionRow:
    """Idempotent supplementary-inspection submission log (survives rollback)."""

    inspection_key: str
    payload_digest: str
    canonical_key: str
    receipt_json: str
    created_version: int
    created_epoch_s: int


def json_loads(raw: str) -> object:
    """Tolerant JSON decode used by row ``to_dict`` helpers."""
    import json

    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return {}
