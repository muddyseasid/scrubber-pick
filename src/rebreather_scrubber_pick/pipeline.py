"""End-to-end orchestration pipeline wiring intake, scaling, folding, stepping, gating, and WAL DB."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

from .breakthrough_step import BreakthroughStepService, FeedbackLabel, ProximalStepConfig
from .canister_lot_intake import CanisterCandidate, CanisterLotIntakeService, IntakePolicy
from .dive_parity_bench import DiveParityBenchService, ParityAuditReport
from .dive_shard_fold import DiveShardFoldService, FoldWeights
from .hypercapnia_gate import GatePolicy, HypercapniaGateService
from .reinspection import (
    DECISION_AMEND,
    DECISION_DEFER,
    DECISION_FAILED,
    DECISION_STALE,
    AuditEvent,
    InspectionKeyConflictError as ReinspectionKeyConflictError,
    InspectionRecord,
    PublicationDecision,
    ReinspectionPolicy,
    ReinspectionService,
    StaleInspectionError,
)
from .scrubber_wal_db import CommitRequest, ScrubberWalDbService
from .sorbent_life_norm import NormConfig, SorbentLifeNormService


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration aggregating all domain subpackage policies."""

    db_path: str = ":memory:"
    default_top_k: int = 5
    micro_batch_size: int = 4
    intake: IntakePolicy = field(default_factory=IntakePolicy)
    norm: NormConfig = field(default_factory=NormConfig)
    step: ProximalStepConfig = field(default_factory=ProximalStepConfig)
    gate: GatePolicy = field(default_factory=GatePolicy)
    reinspection: ReinspectionPolicy = field(default_factory=ReinspectionPolicy)
    initial_weights: FoldWeights = field(default_factory=FoldWeights)

    @classmethod
    def from_json_file(cls, path: Path, *, db_path: str | None = None) -> PipelineConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        i_r, n_r, f_r = raw.get("intake", {}), raw.get("norm", {}), raw.get("fold", {})
        s_r, g_r, st_r = raw.get("step", {}), raw.get("gate", {}), raw.get("storage", {})
        r_r = raw.get("reinspection", {})
        w_r = f_r.get("initial_weights", {})
        return cls(
            db_path=db_path or str(st_r.get("db_path", ":memory:")),
            default_top_k=int(f_r.get("default_top_k", 5)),
            micro_batch_size=int(f_r.get("micro_batch_size", 4)),
            intake=IntakePolicy(
                int(i_r.get("causal_cutoff_epoch_s", 1760000000)),
                float(i_r.get("min_depth_m", 5.0)), float(i_r.get("max_depth_m", 220.0)),
                float(i_r.get("min_temp_c", 1.0)), float(i_r.get("max_temp_c", 34.0)),
                float(i_r.get("max_moisture_pct", 22.0)), int(i_r.get("shard_count", 4)),
            ),
            norm=NormConfig(
                Decimal(str(n_r.get("epsilon_std", "1e-12"))),
                Decimal(str(n_r.get("clip_z", "8.0"))),
                int(n_r.get("precision_digits", 34)),
            ),
            step=ProximalStepConfig(
                Decimal(str(s_r.get("base_lr", "0.08"))),
                Decimal(str(s_r.get("l2_prox_lambda", "0.05"))),
                Decimal(str(s_r.get("max_grad_norm", "1.50"))),
                Decimal(str(s_r.get("decay_rate", "0.10"))),
                int(s_r.get("accum_micro_steps", 2)),
            ),
            gate=GatePolicy(
                drift_z_threshold=float(g_r.get("drift_z_threshold", 2.75)),
                max_moisture_quarantine_pct=float(g_r.get("max_moisture_quarantine_pct", 18.5)),
                min_lot_weight=float(g_r.get("min_lot_weight", 0.0001)),
                temperature=float(g_r.get("temperature", 1.0)),
                baseline_window=int(g_r.get("baseline_window", 8)),
            ),
            reinspection=ReinspectionPolicy(
                damp_moisture_pct=float(
                    r_r.get("damp_moisture_pct", g_r.get("max_moisture_quarantine_pct", 18.5))
                ),
                max_moisture_pct=float(r_r.get("max_moisture_pct", 100.0)),
                min_depth_m=float(r_r.get("min_depth_m", i_r.get("min_depth_m", 5.0))),
                max_depth_m=float(r_r.get("max_depth_m", i_r.get("max_depth_m", 220.0))),
                min_temp_c=float(r_r.get("min_temp_c", i_r.get("min_temp_c", 1.0))),
                max_temp_c=float(r_r.get("max_temp_c", i_r.get("max_temp_c", 34.0))),
                min_mesh_grade=float(r_r.get("min_mesh_grade", 0.0)),
                min_dwell_minutes=float(r_r.get("min_dwell_minutes", 0.0)),
                min_rmv_lpm=float(r_r.get("min_rmv_lpm", 0.0)),
                auto_amend_safety=bool(r_r.get("auto_amend_safety", True)),
                strict_out_of_order=bool(r_r.get("strict_out_of_order", False)),
            ),
            initial_weights=FoldWeights(
                str(w_r.get("w_co2", "0.52")), str(w_r.get("w_wob", "-0.31")),
                str(w_r.get("w_thermal", "0.17")), str(w_r.get("bias", "0.05")), 0,
            ),
        )


class ScrubberPickPipeline:
    """Coordinates deterministic canister ranking, gating, gradient steps, and WAL commits."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = config or PipelineConfig()
        self.intake = CanisterLotIntakeService(self._config.intake)
        self.norm = SorbentLifeNormService(self._config.norm)
        self.fold = DiveShardFoldService(self._config.norm.precision_digits)
        self.step = BreakthroughStepService(self._config.initial_weights, self._config.step)
        self.gate = HypercapniaGateService(self._config.gate)
        self.reinspection = ReinspectionService(self._config.reinspection)
        self.wal = ScrubberWalDbService(self._config.db_path, self._config.initial_weights)
        self.parity_bench = DiveParityBenchService(self._config.intake)
        self._hydrate_reinspection_from_wal()

    def _hydrate_reinspection_from_wal(self) -> None:
        """Rebuild the live latest-inspection view from persisted APPLIED rows."""
        rows = self.wal.list_latest_effective_inspections()
        if rows:
            self.reinspection.rebuild_from_rows(rows, active_version=self.wal.get_active_version())

    def close(self) -> None:
        self.wal.close()

    def _compute_payload_digest(
        self, batch_key: str, mode: str, top_k: int, candidates: Sequence[CanisterCandidate]
    ) -> str:
        rows = sorted(
            [
                [
                    c.dive_profile, c.canister_sku, c.lot_seq, c.mesh_grade, c.dwell_minutes,
                    c.water_temp_c, c.depth_m, c.rmv_lpm, c.moisture_pct, c.inspected_epoch_s,
                    c.is_padded, c.is_expired,
                ]
                for c in candidates
            ]
        )
        blob = json.dumps({"batch_key": batch_key, "mode": mode, "top_k": top_k, "rows": rows}, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def _fence_modules(self, version: int, restored_weights: FoldWeights | None = None) -> dict[str, object]:
        norm_cleared = self.norm.reset_to_version(version)
        fold_cleared = self.fold.reset_to_version(version)
        snap = self.step.rollback_to_version(version, restored_weights=restored_weights)
        gate_cleared = self.gate.reset_to_version(version)
        return {
            "restored_weights": snap.weights.to_dict(),
            "fenced_modules": {
                "sorbent_life_norm": {"active_version": self.norm.active_version, "cleared": norm_cleared},
                "dive_shard_fold": {"active_version": self.fold.active_version, "cleared": fold_cleared},
                "breakthrough_step": {"active_version": self.step.active_version, "staged": self.step.staged_count},
                "hypercapnia_gate": {"active_version": self.gate.active_version, "cleared": gate_cleared},
            },
        }

    def submit_rank_batch(
        self,
        *,
        batch_key: str,
        candidates: Sequence[CanisterCandidate],
        expected_version: int | None = None,
        mode: str = "sharded",
        top_k: int | None = None,
        feedback: Sequence[FeedbackLabel] = (),
    ) -> dict[str, object]:
        """Run intake -> norm -> fold -> gate -> optional proximal step -> WAL commit."""
        active_ver = self.wal.get_active_version()
        exp_ver = active_ver if expected_version is None else expected_version
        k = self._config.default_top_k if top_k is None else top_k

        payload_digest = self._compute_payload_digest(batch_key, mode, k, candidates)
        # Latest supplementary readings win for every canonical identity; the
        # overlay preserves causal inspection epochs and mask flags.
        effective_candidates = self.reinspection.overlay_candidates(candidates)
        ingested = self.intake.ingest_candidates(effective_candidates)
        retracted = frozenset(r.canonical_key for r in self.wal.list_active_retractions())
        # Damp / out-of-bounds latest inspections are hard exclusions: they never
        # reach the fold board (and therefore never the gate weights/drift).
        inspection_excluded = self.reinspection.disqualified_keys()
        excluded_keys = retracted | inspection_excluded

        prospective_ver = active_ver + 1
        norm_res = self.norm.normalize_batch(ingested.candidates, version_epoch=prospective_ver)
        fold_res = self.fold.fold_candidates(
            norm_res.scaled, self.step.current_weights, mode=mode, top_k=k,
            micro_batch_size=self._config.micro_batch_size, version_epoch=prospective_ver, retracted_keys=excluded_keys,
        )
        gate_verdict = self.gate.evaluate_entries(fold_res.all_entries, batch_key=batch_key, version_epoch=prospective_ver)

        weights_for_commit = self.step.current_weights
        step_info: dict[str, object] | None = None
        if feedback:
            self.step.stage_micro_batch(fold_res.all_entries, feedback, version_epoch=self.step.active_version)
            step_receipt = self.step.apply_staged_step(version_epoch=self.step.active_version, next_version_epoch=prospective_ver, force=True)
            weights_for_commit = step_receipt.weights_after
            step_info = {
                "applied": step_receipt.applied, "step_index": step_receipt.step_index,
                "effective_lr": step_receipt.effective_lr, "grad_norm": step_receipt.grad_norm,
                "clipped": step_receipt.clipped, "staged_samples": step_receipt.staged_samples,
            }

        candidate_payload_json = json.dumps(
            [candidate.to_payload_dict() for candidate in effective_candidates],
            sort_keys=True, separators=(",", ":"),
        )
        commit_req = CommitRequest(
            batch_key, exp_ver, mode, json.dumps([r.to_dict() for r in fold_res.ranked]),
            fold_res.checksum_sha256, json.dumps(weights_for_commit.to_dict(), sort_keys=True),
            gate_verdict.gate_status, fold_res.total_active, payload_digest,
            candidate_payload_json,
        )
        try:
            receipt = self.wal.commit_batch(commit_req)
        except Exception:
            self._fence_modules(active_ver)
            raise

        if not receipt.replayed and not feedback:
            self.step.advance_epoch(receipt.version_epoch)
        elif receipt.replayed:
            self._fence_modules(active_ver)

        return {
            "version_epoch": receipt.version_epoch, "batch_key": receipt.batch_key, "replayed": receipt.replayed,
            "mode": mode, "checksum_sha256": fold_res.checksum_sha256, "total_score_dec": fold_res.total_score_dec,
            "total_active": fold_res.total_active, "intake_accepted": ingested.summary.accepted,
            "ranked": [row.to_dict() for row in fold_res.ranked], "gate": gate_verdict.to_dict(), "step": step_info,
        }

    def retract_and_rerank(self, *, canonical_key: str, reason: str, top_k: int | None = None) -> dict[str, object]:
        """Persist late canister retraction and deterministically rerank cached entries."""
        active_ver = self.wal.get_active_version()
        rec = self.wal.retract_canister(canonical_key, reason, expected_version=active_ver)
        k = self._config.default_top_k if top_k is None else top_k
        refold = self.fold.retract_canisters([canonical_key], version_epoch=active_ver, top_k=k)
        return {
            "retracted": rec.to_dict(), "checksum_sha256": refold.checksum_sha256,
            "total_active": refold.total_active, "ranked": [row.to_dict() for row in refold.ranked],
        }

    # ------------------------------------------------------------------
    # Supplementary inspection (补检): latest-wins intake, amend/defer decision
    # ------------------------------------------------------------------

    def _active_universe(self) -> tuple[int, list[CanisterCandidate], list[dict[str, object]], str]:
        """Load the active version's full candidate snapshot and published Top-K."""
        payload_info = self.wal.get_active_rank_payload()
        candidates: list[CanisterCandidate] = []
        active_ver = self.wal.get_active_version()
        if payload_info is not None:
            active_ver, _batch_key, payload_json = payload_info
            rows = json.loads(payload_json)
            candidates = [CanisterLotIntakeService.from_payload_dict(row) for row in rows if isinstance(row, dict)]
        board_info = self.wal.get_active_board()
        board_rows: list[dict[str, object]] = board_info[1] if board_info is not None else []
        checksum = board_info[2] if board_info is not None else ""
        return active_ver, candidates, board_rows, checksum

    @staticmethod
    def _board_rank(board_rows: Sequence[Mapping[str, object]], canonical_key: str) -> tuple[bool, int | None]:
        for row in board_rows:
            if str(row.get("canonical_key", "")) == canonical_key:
                try:
                    return True, int(row.get("rank"))  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    return True, None
        return False, None

    def _persist_inspection_audit(
        self,
        events: Sequence[AuditEvent],
        *,
        extra: Sequence[tuple[str, str, dict[str, object]]] = (),
    ) -> list[dict[str, object]]:
        audit_dicts: list[dict[str, object]] = []
        for event in events:
            audit_id = self.wal.insert_audit_event(
                event_type=event.event_type,
                canonical_key=event.canonical_key,
                inspection_key=event.inspection_key,
                version_epoch=event.version_epoch,
                reason=event.reason,
                detail=dict(event.detail),
            )
            audit_dicts.append(
                {
                    "audit_id": audit_id,
                    "event_type": event.event_type,
                    "canonical_key": event.canonical_key,
                    "inspection_key": event.inspection_key,
                    "version_epoch": event.version_epoch,
                    "reason": event.reason,
                    "detail": dict(event.detail),
                }
            )
        for event_type, reason, detail in extra:
            audit_id = self.wal.insert_audit_event(
                event_type=event_type, reason=reason, detail=detail
            )
            audit_dicts.append(
                {
                    "audit_id": audit_id,
                    "event_type": event_type,
                    "reason": reason,
                    "detail": detail,
                }
            )
        return audit_dicts

    def submit_reinspection(
        self,
        inspection: InspectionRecord | Mapping[str, Any],
        *,
        publish: str = "auto",
        top_k: int | None = None,
        mode: str = "sharded",
    ) -> dict[str, object]:
        """Ingest one supplementary inspection and apply the system's board decision.

        The same ``inspection_key`` with identical payload is an idempotent retry:
        it replays the stored receipt and never adds an inspection row or version.
        Older records lose the monotonic latest-wins comparison and are audited as
        stale without flipping the effective state back.
        """
        hint = str(publish or "auto").strip().lower()
        if hint not in ("auto", "amend", "defer"):
            raise ValueError(f"unsupported publish policy: {publish!r}")
        if isinstance(inspection, InspectionRecord):
            record = inspection.with_resolved_key()
        else:
            record = InspectionRecord.from_payload(inspection)

        key = record.inspection_key
        ckey = record.canonical_key
        digest = record.payload_digest()

        # Durable idempotency / conflict check across retries and rollbacks.
        submission = self.wal.get_inspection_submission(key)
        if submission is not None:
            if submission.payload_digest != digest:
                raise ReinspectionKeyConflictError(
                    f"inspection_key '{key}' already submitted with a different payload digest"
                )
            cached = json.loads(submission.receipt_json)
            if isinstance(cached, dict):
                cached = dict(cached)
                cached["replayed"] = True
                reins = cached.get("reinspection")
                if isinstance(reins, dict):
                    reins["replayed"] = True
            return cached

        active_ver, universe, board_rows, board_checksum = self._active_universe()
        base_candidate = next((c for c in universe if c.canonical_key() == ckey), None)
        on_board, board_rank = self._board_rank(board_rows, ckey)

        # Domain state machine: disposition, latest-wins ordering, in-memory audit.
        receipt = self.reinspection.submit(record, version_epoch=active_ver, base=base_candidate)
        disposition = receipt.disposition
        reason = receipt.reason

        if receipt.stale:
            # The late record itself is rejected; its underlying disposition must
            # not be presented as a new board decision.
            decision = PublicationDecision(
                DECISION_STALE, reason, False, ckey, disposition,
                active_ver, active_ver, base_candidate is not None, on_board, board_rank,
            )
        else:
            decision = self.reinspection.decide_publication(
                disposition,
                canonical_key=ckey,
                previous_version=active_ver,
                key_in_active_universe=base_candidate is not None,
                on_published_board=on_board,
                board_rank=board_rank,
                publish_hint=hint,
            )

        # ----- Failed inspection attempt: audit only, latest reading untouched -----
        if receipt.failed_attempt or decision.action == DECISION_FAILED:
            audit_dicts = self._persist_inspection_audit(receipt.audit_events)
            info = receipt.to_dict()
            response: dict[str, object] = {
                "version_epoch": active_ver,
                "batch_key": f"reinspection:{key}",
                "replayed": False,
                "amended": False,
                "ranked": board_rows,
                "checksum_sha256": board_checksum,
                "reinspection": info,
                "inspection": info,
                "publication_decision": decision.to_dict(),
                "decision": decision.to_dict(),
                "audit_events": audit_dicts,
            }
            self.wal.insert_inspection_record(
                inspection_key=key, canonical_key=ckey, order_kind=record.order_key()[0],
                order_seq=record.order_key()[1], inspected_epoch_s=record.inspected_epoch_s,
                payload_json=json.dumps(record.to_dict(), sort_keys=True), disposition=disposition,
                reason=reason, applied_version=active_ver, status="FAILED", payload_digest=digest,
            )
            self.wal.insert_inspection_submission(
                inspection_key=key, payload_digest=digest, canonical_key=ckey,
                receipt_json=json.dumps(response, sort_keys=True, default=str), created_version=active_ver,
            )
            return response

        # ----- Stale late record: never flip the latest state back -----
        if receipt.stale or decision.action == DECISION_STALE:
            current = self.reinspection.latest_state(ckey)
            current_disposition = current.disposition if current is not None else disposition
            audit_dicts = self._persist_inspection_audit(receipt.audit_events)
            info = receipt.to_dict()
            response = {
                "version_epoch": active_ver,
                "batch_key": f"reinspection:{key}",
                "replayed": False,
                "amended": False,
                "stale": True,
                "ranked": board_rows,
                "checksum_sha256": board_checksum,
                "reinspection": info,
                "inspection": info,
                "publication_decision": decision.to_dict(),
                "decision": decision.to_dict(),
                "current_disposition": current_disposition,
                "audit_events": audit_dicts,
            }
            self.wal.insert_inspection_record(
                inspection_key=key, canonical_key=ckey, order_kind=record.order_key()[0],
                order_seq=record.order_key()[1], inspected_epoch_s=record.inspected_epoch_s,
                payload_json=json.dumps(record.to_dict(), sort_keys=True), disposition=disposition,
                reason=reason, applied_version=active_ver, status="STALE", payload_digest=digest,
            )
            self.wal.insert_inspection_submission(
                inspection_key=key, payload_digest=digest, canonical_key=ckey,
                receipt_json=json.dumps(response, sort_keys=True, default=str), created_version=active_ver,
            )
            if self._config.reinspection.strict_out_of_order:
                raise StaleInspectionError(reason)
            return response

        # ----- Healthy reading update: defer to the next published version -----
        if decision.action == DECISION_DEFER:
            audit_dicts = self._persist_inspection_audit(
                receipt.audit_events,
                extra=(
                    (
                        "BOARD_DEFERRED",
                        decision.reason_code,
                        {
                            "canonical_key": ckey,
                            "disposition": disposition,
                            "active_version": active_ver,
                            "on_published_board": on_board,
                            "board_rank": board_rank,
                        },
                    ),
                ),
            )
            self.reinspection.remember(record, disposition, reason, applied_version=active_ver)
            info = receipt.to_dict()
            info.update(
                {
                    "accepted": True,
                    "decision": decision.action,
                    "decision_reason": decision.reason_code,
                    "applied_version": active_ver,
                }
            )
            response = {
                "version_epoch": active_ver,
                "batch_key": f"reinspection:{key}",
                "replayed": False,
                "amended": False,
                "deferred": True,
                "mode": mode,
                "checksum_sha256": board_checksum,
                "ranked": board_rows,
                "gate": self.gate.last_verdict.to_dict() if self.gate.last_verdict is not None else None,
                "reinspection": info,
                "inspection": info,
                "publication_decision": decision.to_dict(),
                "decision": decision.to_dict(),
                "audit_events": audit_dicts,
            }
            self.wal.insert_inspection_record(
                inspection_key=key, canonical_key=ckey, order_kind=record.order_key()[0],
                order_seq=record.order_key()[1], inspected_epoch_s=record.inspected_epoch_s,
                payload_json=json.dumps(record.to_dict(), sort_keys=True), disposition=disposition,
                reason=reason, applied_version=active_ver, status="APPLIED", payload_digest=digest,
            )
            self.wal.insert_inspection_submission(
                inspection_key=key, payload_digest=digest, canonical_key=ckey,
                receipt_json=json.dumps(response, sort_keys=True, default=str), created_version=active_ver,
            )
            return response

        # ----- Safety exclusion / forced amend: rerank and commit a new board version -----
        if top_k is not None:
            k = top_k
        elif board_rows:
            # Amend the same published Top-K window when the caller omits width.
            k = len(board_rows)
        else:
            k = self._config.default_top_k
        amend_batch_key = f"reinspection:{key}"
        rank_result = self.submit_rank_batch(
            batch_key=amend_batch_key,
            candidates=universe,
            expected_version=active_ver,
            mode=mode,
            top_k=k,
            feedback=(),
        )
        new_ver = int(rank_result["version_epoch"])
        new_rows = rank_result.get("ranked", [])
        old_keys = [str(row.get("canonical_key")) for row in board_rows]
        new_keys = [str(row.get("canonical_key")) for row in new_rows]  # type: ignore[union-attr]
        perturbation = {
            "previous_version": active_ver,
            "amended_version": new_ver,
            "previous_top_k_keys": old_keys,
            "amended_top_k_keys": new_keys,
            "removed_from_top_k": [key for key in old_keys if key not in new_keys],
            "added_to_top_k": [key for key in new_keys if key not in old_keys],
            "excluded_canonical_keys": sorted(self.reinspection.disqualified_keys()),
        }
        audit_dicts = self._persist_inspection_audit(
            receipt.audit_events,
            extra=(
                (
                    "BOARD_AMENDED",
                    decision.reason_code,
                    {
                        "canonical_key": ckey,
                        "disposition": disposition,
                        "from_version": active_ver,
                        "to_version": new_ver,
                        "rank_perturbation": perturbation,
                        "on_published_board_before": on_board,
                        "board_rank_before": board_rank,
                    },
                ),
            ),
        )
        self.reinspection.remember(record, disposition, reason, applied_version=new_ver)
        info = receipt.to_dict()
        info.update(
            {
                "accepted": True,
                "decision": decision.action,
                "decision_reason": decision.reason_code,
                "applied_version": new_ver,
            }
        )
        response = {
            **rank_result,
            "replayed": False,
            "amended": True,
            "reinspection": info,
            "inspection": info,
            "publication_decision": decision.to_dict(),
            "decision": decision.to_dict(),
            "rank_perturbation": perturbation,
            "audit_events": audit_dicts,
        }
        self.wal.insert_inspection_record(
            inspection_key=key, canonical_key=ckey, order_kind=record.order_key()[0],
            order_seq=record.order_key()[1], inspected_epoch_s=record.inspected_epoch_s,
            payload_json=json.dumps(record.to_dict(), sort_keys=True), disposition=disposition,
            reason=reason, applied_version=new_ver, status="APPLIED", payload_digest=digest,
        )
        self.wal.insert_inspection_submission(
            inspection_key=key, payload_digest=digest, canonical_key=ckey,
            receipt_json=json.dumps(response, sort_keys=True, default=str), created_version=new_ver,
        )
        return response

    def submit_reinspection_payload(self, raw: Mapping[str, Any]) -> dict[str, object]:
        """Accept a flat inspection mapping, a nested ``inspection`` object, or a batch list."""
        if not isinstance(raw, Mapping):
            raise ValueError("reinspection payload must be a JSON object")

        batch = raw.get("inspections")
        if isinstance(batch, list):
            publish = str(raw.get("publish", "auto"))
            top_k_raw = raw.get("top_k")
            mode = str(raw.get("mode", "sharded"))
            top_k = int(top_k_raw) if top_k_raw is not None else None
            results = [
                self.submit_reinspection(
                    InspectionRecord.from_payload(item) if isinstance(item, Mapping) else item,
                    publish=publish, top_k=top_k, mode=mode,
                )
                for item in batch
            ]
            return {
                "count": len(results),
                "results": results,
                "all_replayed": all(bool(item.get("replayed")) for item in results),
            }

        nested = raw.get("inspection") if isinstance(raw.get("inspection"), Mapping) else None
        if nested is not None:
            record = InspectionRecord.from_payload(nested)
            publish = str(raw.get("publish", nested.get("publish", "auto")))
        else:
            record = InspectionRecord.from_payload(raw)
            publish = str(raw.get("publish", "auto"))
        top_k_raw = raw.get("top_k")
        top_k = int(top_k_raw) if top_k_raw is not None else None
        mode = str(raw.get("mode", "sharded"))
        return self.submit_reinspection(record, publish=publish, top_k=top_k, mode=mode)

    # --- Naming aliases for alternative call surfaces -----------------------

    def submit_inspection(self, inspection: InspectionRecord | Mapping[str, Any], **kwargs: Any) -> dict[str, object]:
        """Alias for :meth:`submit_reinspection`."""
        return self.submit_reinspection(inspection, **kwargs)

    def record_inspection(self, inspection: InspectionRecord | Mapping[str, Any], **kwargs: Any) -> dict[str, object]:
        """Alias for :meth:`submit_reinspection`."""
        return self.submit_reinspection(inspection, **kwargs)

    def reinspect(self, inspection: InspectionRecord | Mapping[str, Any], **kwargs: Any) -> dict[str, object]:
        """Alias for :meth:`submit_reinspection`."""
        return self.submit_reinspection(inspection, **kwargs)

    def apply_reinspection(self, inspection: InspectionRecord | Mapping[str, Any], **kwargs: Any) -> dict[str, object]:
        """Alias for :meth:`submit_reinspection`."""
        return self.submit_reinspection(inspection, **kwargs)

    def rollback_version(self, target_version: int) -> dict[str, object]:
        """Atomically roll back WAL ledger and fence norm, fold, step, gate, and inspection state."""
        receipt = self.wal.rollback_to_version(target_version)
        restored_weights = FoldWeights.from_dict(json.loads(receipt.restored_weights_json))
        fenced = self._fence_modules(target_version, restored_weights=restored_weights)
        # Rebuild the latest-inspection / quarantine view from rows still APPLIED
        # at the restored version so board, weights-adjacent gate state, and
        # isolation all return to exactly that version.
        self.reinspection.reset_to_version(target_version)
        effective_rows = self.wal.list_latest_effective_inspections()
        self.reinspection.rebuild_from_rows(effective_rows, active_version=target_version)
        fenced["reinspection"] = {
            "active_version": self.reinspection.active_version,
            "fenced_inspection_records": receipt.fenced_inspections,
            "effective_inspections": [row.to_dict() for row in effective_rows],
            "quarantined_keys": sorted(self.reinspection.disqualified_keys()),
        }
        return {
            "from_version": receipt.from_version, "target_version": receipt.target_version,
            "reverted_versions": receipt.reverted_versions, "cleared_retractions": receipt.cleared_retractions,
            "fenced_inspections": receipt.fenced_inspections,
            **fenced,
        }

    def query_reinspection_state(self) -> dict[str, object]:
        """Return latest effective inspections, safety exclusions, and audit trail."""
        latest_rows = self.wal.list_latest_effective_inspections()
        return {
            "active_version": self.wal.get_active_version(),
            "policy": {
                "damp_moisture_pct": self._config.reinspection.damp_moisture_pct,
                "auto_amend_safety": self._config.reinspection.auto_amend_safety,
                "strict_out_of_order": self._config.reinspection.strict_out_of_order,
            },
            "inspections": [row.to_dict() for row in latest_rows],
            "quarantined_keys": sorted(self.reinspection.disqualified_keys()),
            "audit_events": [event.to_dict() for event in self.wal.list_audit_events()],
        }

    def query_ledger(self) -> dict[str, object]:
        """Return active version, committed versions, active retractions, and active weights."""
        return {
            "active_version": self.wal.get_active_version(),
            "journal_mode": self.wal.get_journal_mode(),
            "active_weights": self.step.current_weights.to_dict(),
            "versions": [v.to_dict() for v in self.wal.list_versions()],
            "active_retractions": [r.to_dict() for r in self.wal.list_active_retractions()],
            "last_gate_verdict": self.gate.last_verdict.to_dict() if self.gate.last_verdict is not None else None,
            "reinspection": self.query_reinspection_state(),
        }

    def run_parity_audit(
        self, candidates: Sequence[CanisterCandidate] | None = None, *, top_k: int | None = None
    ) -> ParityAuditReport:
        k = self._config.default_top_k if top_k is None else top_k
        return self.parity_bench.verify_six_mode_parity(candidates=candidates, top_k=k, weights=self.step.current_weights)
