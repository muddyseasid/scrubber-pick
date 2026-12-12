"""End-to-end orchestration pipeline wiring intake, scaling, folding, stepping, gating, and WAL DB."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Sequence

from .breakthrough_step import BreakthroughStepService, FeedbackLabel, ProximalStepConfig
from .canister_lot_intake import CanisterCandidate, CanisterLotIntakeService, IntakePolicy
from .dive_parity_bench import DiveParityBenchService, ParityAuditReport
from .dive_shard_fold import DiveShardFoldService, FoldWeights
from .hypercapnia_gate import GatePolicy, HypercapniaGateService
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
    initial_weights: FoldWeights = field(default_factory=FoldWeights)

    @classmethod
    def from_json_file(cls, path: Path, *, db_path: str | None = None) -> PipelineConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        i_r, n_r, f_r = raw.get("intake", {}), raw.get("norm", {}), raw.get("fold", {})
        s_r, g_r, st_r = raw.get("step", {}), raw.get("gate", {}), raw.get("storage", {})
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
        self.wal = ScrubberWalDbService(self._config.db_path, self._config.initial_weights)
        self.parity_bench = DiveParityBenchService(self._config.intake)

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
        ingested = self.intake.ingest_candidates(candidates)
        retracted = frozenset(r.canonical_key for r in self.wal.list_active_retractions())

        prospective_ver = active_ver + 1
        norm_res = self.norm.normalize_batch(ingested.candidates, version_epoch=prospective_ver)
        fold_res = self.fold.fold_candidates(
            norm_res.scaled, self.step.current_weights, mode=mode, top_k=k,
            micro_batch_size=self._config.micro_batch_size, version_epoch=prospective_ver, retracted_keys=retracted,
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

        commit_req = CommitRequest(
            batch_key, exp_ver, mode, json.dumps([r.to_dict() for r in fold_res.ranked]),
            fold_res.checksum_sha256, json.dumps(weights_for_commit.to_dict(), sort_keys=True),
            gate_verdict.gate_status, fold_res.total_active, payload_digest,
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

    def rollback_version(self, target_version: int) -> dict[str, object]:
        """Atomically roll back WAL ledger and fence norm, fold, step, and gate state."""
        receipt = self.wal.rollback_to_version(target_version)
        restored_weights = FoldWeights.from_dict(json.loads(receipt.restored_weights_json))
        fenced = self._fence_modules(target_version, restored_weights=restored_weights)
        return {
            "from_version": receipt.from_version, "target_version": receipt.target_version,
            "reverted_versions": receipt.reverted_versions, "cleared_retractions": receipt.cleared_retractions,
            **fenced,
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
        }

    def run_parity_audit(
        self, candidates: Sequence[CanisterCandidate] | None = None, *, top_k: int | None = None
    ) -> ParityAuditReport:
        k = self._config.default_top_k if top_k is None else top_k
        return self.parity_bench.verify_six_mode_parity(candidates=candidates, top_k=k, weights=self.step.current_weights)
