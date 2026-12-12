"""Supplementary-inspection domain service: latest-wins registry, safety disposition, board decision."""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Iterable, Sequence

from ..canister_lot_intake.contracts import CanisterCandidate
from .contracts import (
    DECISION_AMEND,
    DECISION_DEFER,
    DECISION_FAILED,
    DECISION_REPLAY,
    DECISION_STALE,
    DISPOSITION_DAMP,
    DISPOSITION_FAILED,
    DISPOSITION_HEALTHY,
    DISPOSITION_OUT_OF_BOUNDS,
    AuditEvent,
    InspectionKeyConflictError,
    InspectionReceipt,
    InspectionRecord,
    InvalidInspectionError,
    PUBLISH_AMEND,
    PUBLISH_AUTO,
    PUBLISH_DEFER,
    PublicationDecision,
    ReinspectionPolicy,
    StaleInspectionError,
    SAFETY_DISPOSITIONS,
)

EVENT_INSPECTION_RECORDED = "INSPECTION_RECORDED"
EVENT_STALE_REJECTED = "INSPECTION_STALE_REJECTED"
EVENT_FAILED_ATTEMPT = "INSPECTION_ATTEMPT_FAILED"
EVENT_KEY_CONFLICT = "INSPECTION_KEY_CONFLICT"
EVENT_BOARD_AMENDED = "BOARD_AMENDED"
EVENT_BOARD_DEFERRED = "BOARD_DEFERRED"
EVENT_ROLLBACK_FENCE = "REINSPECTION_ROLLBACK_FENCE"


@dataclass(frozen=True)
class LatestInspectionState:
    """Effective latest inspection plus its derived disposition."""

    record: InspectionRecord
    disposition: str
    reason: str
    applied_version: int


class ReinspectionService:
    """Owns the per-canister latest-inspection view and the publication decision policy.

    The service is intentionally in-memory and deterministic so it can be used
    standalone in unit tests; the pipeline backs every transition with the
    SQLite WAL ledger and rebuilds this view after rollback.
    """

    def __init__(self, policy: ReinspectionPolicy | None = None) -> None:
        self._policy = policy or ReinspectionPolicy()
        self._lock = threading.RLock()
        self._latest: dict[str, LatestInspectionState] = {}
        self._submission_digests: dict[str, str] = {}
        self._submission_receipts: dict[str, InspectionReceipt] = {}
        self._audit: list[AuditEvent] = []
        self._audit_seq = 0
        self._active_version = 0

    @property
    def policy(self) -> ReinspectionPolicy:
        return self._policy

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def audit_log(self) -> tuple[AuditEvent, ...]:
        with self._lock:
            return tuple(self._audit)

    def _next_audit_id(self) -> int:
        self._audit_seq += 1
        return self._audit_seq

    def _append_audit(
        self,
        event_type: str,
        *,
        canonical_key: str = "",
        inspection_key: str = "",
        version_epoch: int = 0,
        reason: str = "",
        detail: dict[str, Any] | None = None,
        created_epoch_s: int | None = None,
    ) -> AuditEvent:
        event = AuditEvent(
            event_type=event_type,
            canonical_key=canonical_key,
            inspection_key=inspection_key,
            version_epoch=int(version_epoch),
            reason=reason,
            detail=dict(detail or {}),
            audit_id=self._next_audit_id(),
            created_epoch_s=int(time.time() if created_epoch_s is None else created_epoch_s),
        )
        self._audit.append(event)
        return event

    # ------------------------------------------------------------------
    # Disposition evaluation
    # ------------------------------------------------------------------

    def _effective_readings(
        self, record: InspectionRecord, base: CanisterCandidate | None
    ) -> dict[str, float]:
        """Merge base candidate readings with inspection overrides (inspection wins)."""
        readings: dict[str, float] = {}
        if base is not None:
            for name in InspectionRecord._NUMERIC_FIELDS:
                readings[name] = float(getattr(base, name))
        readings.update(record.reading_overrides())
        return readings

    def evaluate_disposition(
        self,
        record: InspectionRecord,
        base: CanisterCandidate | None = None,
    ) -> tuple[str, str]:
        """Return ``(disposition, reason_code)`` for the latest inspection."""
        if record.is_failed_attempt():
            reason = str(record.reason or "inspection_procedure_failed")
            return DISPOSITION_FAILED, f"inspection_failed:{reason}"

        overrides = record.reading_overrides()
        for name, value in overrides.items():
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise InvalidInspectionError(f"inspection reading {name} must be finite, got {value!r}")

        readings = self._effective_readings(record, base)
        bounds = self._policy.bounds()
        for name, (low, high) in bounds.items():
            if name not in readings:
                continue
            value = readings[name]
            if not math.isfinite(value) or value < low or value > high:
                if math.isinf(value) or math.isnan(value):
                    return DISPOSITION_OUT_OF_BOUNDS, f"non_finite_{name}"
                return DISPOSITION_OUT_OF_BOUNDS, f"out_of_bounds_{name}_{value:.2f}"

        moisture = readings.get("moisture_pct")
        if moisture is not None and moisture > self._policy.damp_moisture_pct:
            return DISPOSITION_DAMP, f"damp_sorbent_moisture_{moisture:.2f}pct"

        return DISPOSITION_HEALTHY, "inspection_passed_in_bounds"

    # ------------------------------------------------------------------
    # Latest-wins registry state machine (standalone / direct use)
    # ------------------------------------------------------------------

    def latest_state(self, canonical_key: str) -> LatestInspectionState | None:
        with self._lock:
            return self._latest.get(canonical_key)

    def latest_record(self, canonical_key: str) -> InspectionRecord | None:
        state = self.latest_state(canonical_key)
        return state.record if state is not None else None

    def latest_records(self) -> tuple[InspectionRecord, ...]:
        with self._lock:
            return tuple(state.record for _, state in sorted(self._latest.items()))

    def latest_states(self) -> tuple[LatestInspectionState, ...]:
        with self._lock:
            return tuple(state for _, state in sorted(self._latest.items()))

    def disqualified_keys(self) -> frozenset[str]:
        """Canonical keys whose newest valid inspection is damp or out-of-bounds."""
        with self._lock:
            return frozenset(
                key
                for key, state in self._latest.items()
                if state.disposition in SAFETY_DISPOSITIONS
            )

    def remember(
        self,
        record: InspectionRecord,
        disposition: str,
        reason: str,
        *,
        applied_version: int = 0,
    ) -> LatestInspectionState:
        """Install a record as the effective latest inspection (pipeline sync hook)."""
        ckey = record.resolved_canonical_key()
        state = LatestInspectionState(record, disposition, reason, int(applied_version))
        with self._lock:
            self._latest[ckey] = state
            self._active_version = max(self._active_version, int(applied_version))
        return state

    def rebuild_from_rows(self, rows: Sequence[Any], *, active_version: int | None = None) -> int:
        """Rebuild the latest-view from persisted WAL rows (after rollback/restart).

        Each row must expose ``payload_json``, ``disposition``, ``reason`` and
        ``applied_version``.  The newest order token per canonical key wins.
        """
        with self._lock:
            self._latest.clear()
            chosen: dict[str, LatestInspectionState] = {}
            for row in rows:
                record = InspectionRecord.from_payload(json.loads(row.payload_json))
                ckey = record.resolved_canonical_key()
                state = LatestInspectionState(
                    record, str(row.disposition), str(row.reason), int(row.applied_version)
                )
                current = chosen.get(ckey)
                if current is None or record.order_key() > current.record.order_key():
                    chosen[ckey] = state
            self._latest.update(chosen)
            row_versions = [state.applied_version for state in chosen.values()]
            self._active_version = max([int(active_version or 0), *row_versions], default=int(active_version or 0))
            return len(chosen)

    def submit(
        self,
        record: InspectionRecord,
        *,
        version_epoch: int = 0,
        base: CanisterCandidate | None = None,
    ) -> InspectionReceipt:
        """Apply one inspection with idempotency, monotonic latest-wins, and audit."""
        record = record.with_resolved_key()
        ckey = record.canonical_key
        key = record.inspection_key
        digest = record.payload_digest()

        with self._lock:
            if key in self._submission_digests:
                if self._submission_digests[key] != digest:
                    event = self._append_audit(
                        EVENT_KEY_CONFLICT, canonical_key=ckey, inspection_key=key,
                        version_epoch=version_epoch,
                        reason="inspection_key_reused_with_different_payload",
                    )
                    raise InspectionKeyConflictError(
                        f"inspection_key '{key}' already used with a different payload digest"
                    )
                cached = self._submission_receipts[key]
                replay_event = self._append_audit(
                    EVENT_INSPECTION_RECORDED, canonical_key=ckey, inspection_key=key,
                    version_epoch=cached.applied_version or version_epoch,
                    reason="idempotent_replay", detail={"replayed": True},
                )
                return replace(cached, replayed=True, audit_events=(cached.audit_events + (replay_event,)))

            disposition, reason = self.evaluate_disposition(record, base=base)

            if disposition == DISPOSITION_FAILED:
                event = self._append_audit(
                    EVENT_FAILED_ATTEMPT, canonical_key=ckey, inspection_key=key,
                    version_epoch=version_epoch, reason=reason,
                    detail={"result": record.result, "passed": record.passed},
                )
                receipt = InspectionReceipt(
                    inspection_key=key, canonical_key=ckey, accepted=False,
                    disposition=disposition, reason=reason, failed_attempt=True,
                    order_key=record.order_key(), inspected_epoch_s=record.inspected_epoch_s,
                    applied_version=version_epoch, decision=DECISION_FAILED,
                    decision_reason=reason, audit_events=(event,),
                )
                self._submission_digests[key] = digest
                self._submission_receipts[key] = receipt
                return receipt

            current = self._latest.get(ckey)
            if current is not None and record.order_key() <= current.record.order_key():
                stale_reason = (
                    f"stale_inspection_order_{record.order_key()[1]}-{record.order_key()[2]}"
                    f"<=current_{current.record.order_key()[1]}-{current.record.order_key()[2]}"
                )
                event = self._append_audit(
                    EVENT_STALE_REJECTED, canonical_key=ckey, inspection_key=key,
                    version_epoch=version_epoch, reason=stale_reason,
                    detail={
                        "incoming_order": list(record.order_key()),
                        "current_order": list(current.record.order_key()),
                        "current_disposition": current.disposition,
                    },
                )
                receipt = InspectionReceipt(
                    inspection_key=key, canonical_key=ckey, accepted=False,
                    disposition=current.disposition, reason=stale_reason, stale=True,
                    order_key=record.order_key(), inspected_epoch_s=record.inspected_epoch_s,
                    applied_version=current.applied_version, decision=DECISION_STALE,
                    decision_reason=stale_reason, audit_events=(event,),
                )
                self._submission_digests[key] = digest
                self._submission_receipts[key] = receipt
                if self._policy.strict_out_of_order:
                    raise StaleInspectionError(stale_reason)
                return receipt

            event = self._append_audit(
                EVENT_INSPECTION_RECORDED, canonical_key=ckey, inspection_key=key,
                version_epoch=version_epoch, reason=reason,
                detail={"disposition": disposition, "order_key": list(record.order_key())},
            )
            self._latest[ckey] = LatestInspectionState(record, disposition, reason, int(version_epoch))
            self._active_version = max(self._active_version, int(version_epoch))
            receipt = InspectionReceipt(
                inspection_key=key, canonical_key=ckey, accepted=True,
                disposition=disposition, reason=reason,
                order_key=record.order_key(), inspected_epoch_s=record.inspected_epoch_s,
                applied_version=version_epoch,
                decision=DECISION_DEFER,  # pipeline upgrades to amend via decide_publication
                decision_reason="awaiting_publication_decision", audit_events=(event,),
            )
            self._submission_digests[key] = digest
            self._submission_receipts[key] = receipt
            return receipt

    def remember_audit_event(self, event: AuditEvent) -> AuditEvent:
        with self._lock:
            self._audit.append(event)
            if event.audit_id > self._audit_seq:
                self._audit_seq = event.audit_id
            return event

    # ------------------------------------------------------------------
    # Board publication decision: amend now vs defer to next version
    # ------------------------------------------------------------------

    def decide_publication(
        self,
        disposition: str,
        *,
        canonical_key: str,
        previous_version: int,
        key_in_active_universe: bool,
        on_published_board: bool = False,
        board_rank: int | None = None,
        publish_hint: str = PUBLISH_AUTO,
        resulting_version: int | None = None,
    ) -> PublicationDecision:
        """Deterministically choose immediate amendment or deferral.

        Safety exclusions (damp / out-of-bounds) of a canister in the active
        candidate universe always force an immediate amendment, even if the
        caller asked to defer: the hard invariant is that such canisters never
        stay on the official board.  Healthy reading corrections only perturb
        ranks and are deferred to the next version unless explicitly amended.
        """
        hint = str(publish_hint or PUBLISH_AUTO).strip().lower()
        safety = disposition in SAFETY_DISPOSITIONS
        next_version = previous_version + 1 if resulting_version is None else resulting_version

        if disposition == DISPOSITION_FAILED:
            return PublicationDecision(
                DECISION_FAILED, "inspection_attempt_failed_no_board_change", False,
                canonical_key, disposition, previous_version, previous_version,
                key_in_active_universe, on_published_board, board_rank,
            )

        if hint == PUBLISH_AMEND:
            reason = f"operator_forced_amend:{disposition}" if not safety else f"{disposition}_operator_forced_amend"
            return PublicationDecision(
                DECISION_AMEND, reason, safety, canonical_key, disposition,
                previous_version, next_version, key_in_active_universe,
                on_published_board, board_rank,
            )

        if safety and key_in_active_universe and self._policy.auto_amend_safety:
            reason = f"{disposition}_violates_board_safety_must_amend"
            if hint == PUBLISH_DEFER:
                reason = f"safety_override_rejects_defer:{disposition}"
            return PublicationDecision(
                DECISION_AMEND, reason, True, canonical_key, disposition,
                previous_version, next_version, key_in_active_universe,
                on_published_board, board_rank,
            )

        if hint == PUBLISH_DEFER:
            reason = f"operator_deferred_to_next_version:{disposition}"
        elif safety:
            reason = f"{disposition}_key_absent_from_active_universe_defer_record"
        else:
            reason = "healthy_reading_update_deferred_to_next_version"
        return PublicationDecision(
            DECISION_DEFER, reason, safety, canonical_key, disposition,
            previous_version, previous_version, key_in_active_universe,
            on_published_board, board_rank,
        )

    # ------------------------------------------------------------------
    # Reading overlay onto candidate batches
    # ------------------------------------------------------------------

    def overlay_candidates(
        self,
        candidates: Sequence[CanisterCandidate],
        *,
        keys: Iterable[str] | None = None,
    ) -> list[CanisterCandidate]:
        """Apply the newest inspection readings to matching candidates.

        Only measurement fields explicitly carried by the latest inspection are
        overridden; identity, causal inspection epoch, masks, and shard tags are
        preserved so causal-cutoff and parity invariants keep holding.
        """
        wanted = frozenset(keys) if keys is not None else None
        with self._lock:
            latest = dict(self._latest)
        if not latest:
            return list(candidates)

        overlaid: list[CanisterCandidate] = []
        for candidate in candidates:
            ckey = candidate.canonical_key()
            state = latest.get(ckey)
            if state is None or (wanted is not None and ckey not in wanted):
                overlaid.append(candidate)
                continue
            overrides = state.record.reading_overrides()
            if not overrides:
                overlaid.append(candidate)
                continue
            overlaid.append(replace(candidate, **overrides))
        return overlaid

    # ------------------------------------------------------------------
    # Fencing
    # ------------------------------------------------------------------

    def reset_to_version(self, target_version: int) -> int:
        """Clear live inspection state (pipeline rebuilds from WAL after rollback)."""
        if target_version < 0:
            raise ValueError("target_version must be >= 0")
        removed = sum(1 for state in self._latest.values() if state.applied_version > target_version)
        self._latest.clear()
        self._submission_digests.clear()
        self._submission_receipts.clear()
        self._audit.clear()
        self._audit_seq = 0
        self._active_version = target_version
        return removed
