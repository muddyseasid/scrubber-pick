"""Six-mode ranking parity verifier, fault-replay harness, and linear-memory benchmark."""

from __future__ import annotations

import hashlib
import json
import math
import time
import tracemalloc
from typing import Sequence

from ..breakthrough_step import BreakthroughStepService, FeedbackLabel, StaleEpochError
from ..canister_lot_intake import CanisterCandidate, CanisterLotIntakeService, IntakePolicy
from ..dive_shard_fold import DiveShardFoldService, FoldWeights
from ..hypercapnia_gate import HypercapniaGateService
from ..reinspection import InspectionRecord, ReinspectionPolicy, ReinspectionService
from ..scrubber_wal_db import (
    BatchKeyConflictError,
    CommitRequest,
    OptimisticConcurrencyError,
    ScrubberWalDbService,
)
from ..sorbent_life_norm import SorbentLifeNormService
from .contracts import BenchmarkReport, FaultReplayReport, ModeRunOutcome, ParityAuditReport

SIX_MODES = ("single", "micro", "full", "shuffled", "sharded", "padded")
CAVE_PROFILES = ("wakulla_deep_90m", "mexico_cenote_45m", "fontaine_cold_75m")
CANISTER_SKUS = ("SOFNOLIME_797", "INTERSORB_812", "SPHERASORB_48", "EXTEND_AIR_C2")


class DiveParityBenchService:
    """Verifies six-mode ranking invariance, fault fencing, and O(N) memory behavior."""

    def __init__(self, policy: IntakePolicy | None = None) -> None:
        self._policy = policy or IntakePolicy()

    def build_synthetic_candidates(self, count: int = 24, *, seed_offset: int = 0) -> list[CanisterCandidate]:
        """Generate deterministic deep-cave CCR scrubber canister candidates."""
        base_epoch = self._policy.causal_cutoff_epoch_s - 5000
        return [
            CanisterCandidate(
                dive_profile=CAVE_PROFILES[(idx + seed_offset) % len(CAVE_PROFILES)],
                canister_sku=CANISTER_SKUS[((idx + seed_offset) // len(CAVE_PROFILES)) % len(CANISTER_SKUS)],
                lot_seq=1000 + idx + seed_offset,
                mesh_grade=8.0 + (((idx + seed_offset) * 3) % 5) * 0.5,
                dwell_minutes=165.0 + (((idx + seed_offset) * 17) % 95) + (((idx + seed_offset) % 7) * 0.25),
                water_temp_c=6.5 + (((idx + seed_offset) * 5) % 16) * 0.75,
                depth_m=42.0 + (((idx + seed_offset) * 13) % 78),
                rmv_lpm=14.0 + (((idx + seed_offset) * 7) % 10) * 0.6,
                moisture_pct=13.8 + (((idx + seed_offset) * 11) % 40) * 0.1,
                inspected_epoch_s=base_epoch + ((idx + seed_offset) % 1000),
            )
            for idx in range(count)
        ]

    def verify_six_mode_parity(
        self,
        candidates: Sequence[CanisterCandidate] | None = None,
        *,
        top_k: int = 5,
        weights: FoldWeights | None = None,
    ) -> ParityAuditReport:
        """Run identical candidate set across all six execution modes and compare digests."""
        raw_items = list(candidates) if candidates is not None else self.build_synthetic_candidates(24)
        active_weights = weights or FoldWeights()
        intake = CanisterLotIntakeService(self._policy)

        outcomes: list[ModeRunOutcome] = []
        for mode in SIX_MODES:
            t0 = time.perf_counter()
            if mode == "padded":
                sanitized = intake.ingest_candidates(intake.inject_padding(raw_items, 6), sort_canonical=False).candidates
            elif mode == "micro":
                sanitized = tuple(
                    c
                    for chunk in intake.partition_micro_batches(raw_items, 3)
                    for c in intake.ingest_candidates(chunk, sort_canonical=False).candidates
                )
            elif mode == "single":
                sanitized = tuple(
                    c for single in raw_items for c in intake.ingest_candidates([single], sort_canonical=False).candidates
                )
            else:
                sanitized = intake.ingest_candidates(raw_items, sort_canonical=False).candidates

            norm_res = SorbentLifeNormService().normalize_batch(sanitized, version_epoch=0)
            fold_res = DiveShardFoldService().fold_candidates(
                norm_res.scaled, active_weights, mode=mode, top_k=top_k, micro_batch_size=3, version_epoch=0
            )
            outcomes.append(
                ModeRunOutcome(
                    mode, fold_res.checksum_sha256, fold_res.total_score_dec,
                    tuple(r.canonical_key for r in fold_res.ranked), fold_res.total_active,
                    (time.perf_counter() - t0) * 1000.0,
                )
            )

        ref = outcomes[0]
        mismatches = tuple(
            f"mode={out.mode} checksum={out.checksum_sha256} != ref={ref.checksum_sha256}"
            for out in outcomes[1:]
            if out.checksum_sha256 != ref.checksum_sha256 or out.total_score_dec != ref.total_score_dec or out.top_k_keys != ref.top_k_keys
        )
        return ParityAuditReport(len(mismatches) == 0, ref.checksum_sha256, tuple(outcomes), mismatches)

    def run_fault_replay(self) -> FaultReplayReport:
        """Exercise parity, late retraction, WAL rollback fencing, idempotency, and conflict rejection."""
        candidates = self.build_synthetic_candidates(20)
        parity = self.verify_six_mode_parity(candidates, top_k=5)

        intake, norm, fold = CanisterLotIntakeService(self._policy), SorbentLifeNormService(), DiveShardFoldService()
        step, gate = BreakthroughStepService(), HypercapniaGateService()
        wal = ScrubberWalDbService(":memory:", initial_weights=step.current_weights)

        try:
            ingested = intake.ingest_candidates(candidates)
            norm_v1 = norm.normalize_batch(ingested.candidates, version_epoch=1)
            fold_v1 = fold.fold_candidates(norm_v1.scaled, step.current_weights, mode="full", top_k=5, version_epoch=1)
            gate_v1 = gate.evaluate_entries(fold_v1.all_entries, batch_key="fault-b1", version_epoch=1)

            retract_key = fold_v1.ranked[0].canonical_key
            refold_ret = fold.retract_canisters([retract_key], version_epoch=1, top_k=5)
            clean_scaled = SorbentLifeNormService().normalize_batch(ingested.candidates, version_epoch=1)
            clean_fold = DiveShardFoldService().fold_candidates(
                [s for s in clean_scaled.scaled if s.canonical_key != retract_key],
                step.current_weights, mode="full", top_k=5, version_epoch=1,
            )
            retraction_passed = refold_ret.checksum_sha256 == clean_fold.checksum_sha256

            req_b1 = CommitRequest(
                "fault-b1", 0, "full", json.dumps([r.to_dict() for r in fold_v1.ranked]),
                fold_v1.checksum_sha256, json.dumps(step.current_weights.to_dict(), sort_keys=True),
                gate_v1.gate_status, fold_v1.total_active, hashlib.sha256(b"fault-b1-payload").hexdigest(),
            )
            r1, replay_1 = wal.commit_batch(req_b1), wal.commit_batch(req_b1)
            idempotent_ok = (not r1.replayed) and replay_1.replayed and (replay_1.version_epoch == r1.version_epoch)

            conflict_rejected = False
            try:
                wal.commit_batch(CommitRequest("fault-b1", 1, "full", "[]", "bad", "{}", "PASS", 1, "diff-digest"))
            except BatchKeyConflictError:
                conflict_rejected = True

            step.advance_epoch(1)
            wal.retract_canister(retract_key, "late_qa_hold", expected_version=1)
            fb = [FeedbackLabel(e.canonical_key, 0.85, 1.0) for e in fold_v1.all_entries[:4]]
            step.stage_micro_batch(fold_v1.all_entries, fb, version_epoch=1)
            step_res = step.apply_staged_step(version_epoch=1, next_version_epoch=2)
            wal.commit_batch(
                CommitRequest(
                    "fault-b2", 1, "full", json.dumps([r.to_dict() for r in fold_v1.ranked]),
                    fold_v1.checksum_sha256, json.dumps(step_res.weights_after.to_dict(), sort_keys=True),
                    "PASS", fold_v1.total_active, hashlib.sha256(b"fault-b2-payload").hexdigest(),
                )
            )
            step.stage_micro_batch(fold_v1.all_entries, fb[:2], version_epoch=2)

            stale_epoch_rejected = False
            try:
                step.stage_micro_batch(fold_v1.all_entries, fb[:1], version_epoch=0)
            except StaleEpochError:
                stale_epoch_rejected = True

            rb = wal.rollback_to_version(1)
            restored = FoldWeights.from_dict(json.loads(rb.restored_weights_json))
            norm.reset_to_version(1)
            fold.reset_to_version(1)
            step.rollback_to_version(1, restored_weights=restored)
            gate.reset_to_version(1)

            stale_wal_rejected = False
            try:
                wal.commit_batch(CommitRequest("fault-stale", 2, "full", "[]", "x", "{}", "PASS", 0, "d"))
            except OptimisticConcurrencyError:
                stale_wal_rejected = True

            rollback_ok = (
                wal.get_active_version() == 1 and norm.active_version == 1 and fold.active_version == 1
                and step.active_version == 1 and step.staged_count == 0 and gate.active_version == 1 and stale_wal_rejected
            )
        finally:
            wal.close()

        reinspection_passed = self._run_reinspection_fault_check()
        all_ok = all((
            parity.all_match, retraction_passed, rollback_ok, stale_epoch_rejected,
            idempotent_ok, conflict_rejected, reinspection_passed,
        ))
        return FaultReplayReport(
            all_ok, parity.all_match, retraction_passed, rollback_ok, stale_epoch_rejected, idempotent_ok, conflict_rejected,
            {"reference_checksum": parity.reference_checksum, "modes_verified": len(parity.modes)},
            reinspection_passed=reinspection_passed,
        )

    def _run_reinspection_fault_check(self) -> bool:
        """Exercise 补检 latest-wins, idempotent retry, stale rejection, exclusion, and rollback."""
        candidates = self.build_synthetic_candidates(12)
        intake = CanisterLotIntakeService(self._policy)
        ingested = intake.ingest_candidates(candidates)
        weights = FoldWeights()
        wal = ScrubberWalDbService(":memory:", initial_weights=weights)
        registry = ReinspectionService(ReinspectionPolicy())
        try:
            norm_v1 = SorbentLifeNormService().normalize_batch(ingested.candidates, version_epoch=1)
            fold_v1 = DiveShardFoldService().fold_candidates(
                norm_v1.scaled, weights, mode="full", top_k=5, version_epoch=1
            )
            damp_key = fold_v1.ranked[0].canonical_key
            base_candidate = next(c for c in candidates if c.canonical_key() == damp_key)
            payload_json = json.dumps([c.to_payload_dict() for c in candidates], sort_keys=True)
            wal.commit_batch(
                CommitRequest(
                    "fault-reinspect-b1", 0, "full",
                    json.dumps([r.to_dict() for r in fold_v1.ranked]), fold_v1.checksum_sha256,
                    json.dumps(weights.to_dict(), sort_keys=True), "PASS", fold_v1.total_active,
                    hashlib.sha256(b"fault-reinspect-b1").hexdigest(), payload_json,
                )
            )

            damp = InspectionRecord(
                inspection_key="fault-reinspect-k1", canonical_key=damp_key, inspection_seq=1,
                inspected_epoch_s=1760000100, moisture_pct=20.7, reason="damp_check",
            )
            receipt = registry.submit(damp, version_epoch=1, base=base_candidate)
            if not receipt.accepted or receipt.disposition != "damp_quarantined":
                return False
            if damp_key not in registry.disqualified_keys():
                return False

            # Amendment rerun with the safety exclusion applied at fold level.
            overlaid = registry.overlay_candidates(candidates)
            ingested_v2 = intake.ingest_candidates(overlaid)
            norm_v2 = SorbentLifeNormService().normalize_batch(ingested_v2.candidates, version_epoch=2)
            fold_v2 = DiveShardFoldService().fold_candidates(
                norm_v2.scaled, weights, mode="full", top_k=5, version_epoch=2,
                retracted_keys=registry.disqualified_keys(),
            )
            if any(row.canonical_key == damp_key for row in fold_v2.ranked):
                return False
            amend_key = f"reinspection:{damp.inspection_key}"
            wal.commit_batch(
                CommitRequest(
                    amend_key, 1, "full", json.dumps([r.to_dict() for r in fold_v2.ranked]),
                    fold_v2.checksum_sha256, json.dumps(weights.to_dict(), sort_keys=True),
                    "QUARANTINE_ACTIVE", fold_v2.total_active,
                    hashlib.sha256(b"fault-reinspect-amend").hexdigest(),
                    json.dumps([c.to_payload_dict() for c in overlaid], sort_keys=True),
                )
            )
            wal.insert_inspection_record(
                inspection_key=damp.inspection_key, canonical_key=damp_key,
                order_kind=damp.order_key()[0], order_seq=damp.order_key()[1],
                inspected_epoch_s=damp.inspected_epoch_s,
                payload_json=json.dumps(damp.to_dict(), sort_keys=True),
                disposition="damp_quarantined", reason=receipt.reason,
                applied_version=2, status="APPLIED", payload_digest=damp.payload_digest(),
            )
            wal.insert_inspection_submission(
                inspection_key=damp.inspection_key, payload_digest=damp.payload_digest(),
                canonical_key=damp_key, receipt_json=json.dumps({"replayed": False}), created_version=2,
            )
            wal.insert_audit_event(
                event_type="BOARD_AMENDED", canonical_key=damp_key, inspection_key=damp.inspection_key,
                version_epoch=2, reason=receipt.reason,
            )

            # Identical retry is an idempotent replay with no new latest record.
            replay = registry.submit(damp)
            if not replay.replayed or len(registry.latest_records()) != 1:
                return False
            if wal.get_inspection_submission(damp.inspection_key) is None:
                return False

            # Older out-of-order record must not flip the damp reading back.
            old = InspectionRecord(
                inspection_key="fault-reinspect-old", canonical_key=damp_key, inspection_seq=0,
                inspected_epoch_s=1759990001, moisture_pct=15.1,
            )
            stale_receipt = registry.submit(old, version_epoch=2)
            if not stale_receipt.stale:
                return False
            if registry.latest_record(damp_key).moisture_pct != 20.7:
                return False

            # Rollback to v1 fences the amendment inspection and restores isolation.
            rb = wal.rollback_to_version(1)
            if rb.fenced_inspections != 1 or wal.get_active_version() != 1:
                return False
            registry.reset_to_version(1)
            registry.rebuild_from_rows(wal.list_latest_effective_inspections(), active_version=1)
            if registry.disqualified_keys() or registry.latest_record(damp_key) is not None:
                return False
            # Append-only submission log survives rollback for retry replay.
            if wal.get_inspection_submission(damp.inspection_key) is None:
                return False
            return True
        finally:
            wal.close()

    def run_benchmark(self, items: int = 600, batches: int = 12) -> BenchmarkReport:
        """Benchmark throughput, P95 batch latency, and tracemalloc peak KiB."""
        if items < 1 or batches < 1:
            raise ValueError("items and batches must be >= 1")
        per_batch = max(1, items // batches)
        intake, norm, fold, gate = CanisterLotIntakeService(self._policy), SorbentLifeNormService(), DiveShardFoldService(), HypercapniaGateService()
        weights = FoldWeights()

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()

        latencies_ms: list[float] = []
        total_processed = 0
        t_start = time.perf_counter()
        for b_idx in range(batches):
            t0 = time.perf_counter()
            raw = self.build_synthetic_candidates(per_batch, seed_offset=b_idx * per_batch)
            norm_res = norm.normalize_batch(intake.ingest_candidates(raw).candidates, version_epoch=b_idx + 1)
            fold_res = fold.fold_candidates(norm_res.scaled, weights, mode="sharded", top_k=5, version_epoch=b_idx + 1)
            gate.evaluate_entries(fold_res.all_entries, batch_key=f"bench-{b_idx}", version_epoch=b_idx + 1)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            total_processed += len(raw)

        total_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, max(0, math.ceil(0.95 * len(sorted_lat)) - 1))
        throughput = (total_processed / (total_ms / 1000.0)) if total_ms > 0.0 else 0.0
        return BenchmarkReport(
            total_processed, batches, total_ms, throughput, sorted_lat[p95_idx],
            peak_bytes / 1024.0, peak_bytes / max(1, total_processed),
        )
