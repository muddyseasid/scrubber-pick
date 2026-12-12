"""Compensated 34-digit decimal shard folding and deterministic Top-K canister ranking."""

from __future__ import annotations

import hashlib
import json
import random
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Iterable, Sequence

from ..sorbent_life_norm.contracts import ScaledCandidate
from .contracts import FoldResult, FoldWeights, RankedCanister, ScoredEntry, ShardAccumulator

QUANT_12 = Decimal("0.000000000001")
FOLD_PRECISION = 34


class DiveShardFoldService:
    """Folds scaled canister candidates into deterministic Top-K rankings across modes."""

    def __init__(self, precision_digits: int = FOLD_PRECISION) -> None:
        if precision_digits < 18:
            raise ValueError("precision_digits must be >= 18")
        self._precision = precision_digits
        self._active_version: int = 0
        self._retracted_by_version: dict[str, int] = {}
        self._last_entries: dict[str, ScoredEntry] = {}

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def retracted_keys(self) -> frozenset[str]:
        return frozenset(self._retracted_by_version.keys())

    def _compensated_sum(self, values: Sequence[Decimal]) -> Decimal:
        """Accumulate Decimal terms with residual compensation in high precision."""
        with localcontext() as ctx:
            ctx.prec = self._precision
            total = Decimal("0")
            comp = Decimal("0")
            for term in values:
                tentative = total + term
                if abs(total) >= abs(term):
                    comp += (total - tentative) + term
                else:
                    comp += (term - tentative) + total
                total = tentative
            return total + comp

    def score_candidate(self, candidate: ScaledCandidate, weights: FoldWeights) -> ScoredEntry:
        """Compute exact decimal score for a single scaled canister candidate."""
        w_co2, w_wob, w_thermal, bias = weights.as_decimals()
        with localcontext() as ctx:
            ctx.prec = self._precision
            z_co2 = Decimal(candidate.z_co2_margin)
            z_wob = Decimal(candidate.z_wob_index)
            z_thm = Decimal(candidate.z_thermal_factor)
            interaction = (z_co2 * z_thm) * Decimal("0.04")
            raw_score = (w_co2 * z_co2) + (w_wob * z_wob) + (w_thermal * z_thm) + interaction + bias
            quantized = raw_score.quantize(QUANT_12, rounding=ROUND_HALF_EVEN)
        return ScoredEntry(
            candidate.dive_profile,
            candidate.canister_sku,
            candidate.lot_seq,
            candidate.canonical_key,
            candidate.shard_id,
            candidate.moisture_pct,
            candidate.z_co2_margin,
            candidate.z_wob_index,
            candidate.z_thermal_factor,
            f"{quantized:.12f}",
        )

    def _build_digest(self, ranked: Sequence[RankedCanister], total_score_dec: str, total_active: int) -> str:
        payload = {
            "total_active": total_active,
            "total_score_dec": total_score_dec,
            "ranked": [[row.rank, row.canonical_key, row.score_dec] for row in ranked],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def _finalize_entries(
        self,
        entries: Sequence[ScoredEntry],
        *,
        mode: str,
        top_k: int,
        version_epoch: int,
        retracted_keys: frozenset[str] | None = None,
    ) -> FoldResult:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        active_retractions = self.retracted_keys if retracted_keys is None else retracted_keys

        active_map: dict[str, ScoredEntry] = {}
        retracted_seen = 0
        for entry in entries:
            if entry.canonical_key in active_retractions:
                retracted_seen += 1
                continue
            active_map[entry.canonical_key] = entry

        canonical_ordered = sorted(active_map.values(), key=lambda item: item.identity_key())
        with localcontext() as ctx:
            ctx.prec = self._precision
            total_dec = self._compensated_sum([Decimal(item.score_exact) for item in canonical_ordered]).quantize(
                QUANT_12, rounding=ROUND_HALF_EVEN
            )
            mean_dec = (
                (total_dec / Decimal(len(canonical_ordered))).quantize(QUANT_12, rounding=ROUND_HALF_EVEN)
                if canonical_ordered
                else Decimal("0").quantize(QUANT_12, rounding=ROUND_HALF_EVEN)
            )

        ranked_ordered = sorted(
            canonical_ordered,
            key=lambda item: (-Decimal(item.score_exact), item.dive_profile, item.canister_sku, item.lot_seq),
        )
        top_rows = [
            RankedCanister(
                idx, item.dive_profile, item.canister_sku, item.lot_seq,
                item.canonical_key, item.shard_id, item.score_exact, float(Decimal(item.score_exact)),
            )
            for idx, item in enumerate(ranked_ordered[:top_k], start=1)
        ]

        total_str = f"{total_dec:.12f}"
        mean_str = f"{mean_dec:.12f}"
        digest = self._build_digest(top_rows, total_str, len(canonical_ordered))
        self._active_version = version_epoch
        self._last_entries = active_map
        return FoldResult(
            mode, top_k, tuple(top_rows), tuple(canonical_ordered),
            len(canonical_ordered), retracted_seen, total_str, mean_str, digest, version_epoch,
        )

    def fold_shard(self, shard_id: int, candidates: Sequence[ScaledCandidate], weights: FoldWeights) -> ShardAccumulator:
        """Fold a single shard's scaled candidates into an associative accumulator."""
        ordered = sorted(candidates, key=lambda item: item.sort_key())
        scored = tuple(self.score_candidate(item, weights) for item in ordered)
        with localcontext() as ctx:
            ctx.prec = self._precision
            total = self._compensated_sum([Decimal(e.score_exact) for e in scored]).quantize(
                QUANT_12, rounding=ROUND_HALF_EVEN
            )
        return ShardAccumulator(shard_id, len(scored), f"{total:.12f}", scored)

    def merge_shards(
        self,
        accumulators: Sequence[ShardAccumulator],
        *,
        top_k: int,
        version_epoch: int,
        mode: str = "sharded",
        retracted_keys: frozenset[str] | None = None,
    ) -> FoldResult:
        """Merge shard accumulators in canonical order for permutation-invariant Top-K."""
        combined = [entry for acc in sorted(accumulators, key=lambda a: a.shard_id) for entry in acc.entries]
        return self._finalize_entries(combined, mode=mode, top_k=top_k, version_epoch=version_epoch, retracted_keys=retracted_keys)

    def fold_candidates(
        self,
        candidates: Sequence[ScaledCandidate],
        weights: FoldWeights,
        *,
        mode: str = "full",
        top_k: int = 5,
        micro_batch_size: int = 3,
        version_epoch: int = 0,
        shuffle_seed: int = 1520,
        retracted_keys: frozenset[str] | None = None,
    ) -> FoldResult:
        """Execute deterministic folding across single, micro, full, shuffled, sharded, or padded mode."""
        if mode == "sharded":
            by_shard: dict[int, list[ScaledCandidate]] = {}
            for item in candidates:
                by_shard.setdefault(item.shard_id, []).append(item)
            accs = [self.fold_shard(sid, items, weights) for sid, items in sorted(by_shard.items())]
            return self.merge_shards(accs, top_k=top_k, version_epoch=version_epoch, mode=mode, retracted_keys=retracted_keys)

        if mode == "micro":
            if micro_batch_size < 1:
                raise ValueError("micro_batch_size must be >= 1")
            entries = [
                self.score_candidate(item, weights)
                for start in range(0, len(candidates), micro_batch_size)
                for item in candidates[start : start + micro_batch_size]
            ]
        elif mode == "shuffled":
            shuffled = list(candidates)
            random.Random(shuffle_seed).shuffle(shuffled)
            entries = [self.score_candidate(item, weights) for item in shuffled]
        elif mode in ("single", "full", "padded"):
            entries = [self.score_candidate(item, weights) for item in candidates]
        else:
            raise ValueError(f"unsupported fold mode: {mode}")

        return self._finalize_entries(entries, mode=mode, top_k=top_k, version_epoch=version_epoch, retracted_keys=retracted_keys)

    def retract_canisters(self, canonical_keys: Iterable[str], *, version_epoch: int, top_k: int = 5) -> FoldResult:
        """Record late canister retractions and deterministically re-fold cached active entries."""
        for key in canonical_keys:
            self._retracted_by_version.setdefault(key, version_epoch)
        return self._finalize_entries(list(self._last_entries.values()), mode="retracted_refold", top_k=top_k, version_epoch=version_epoch)

    def reset_to_version(self, target_version: int) -> int:
        """Clear retractions recorded above target_version and wipe stale entry cache."""
        if target_version < 0:
            raise ValueError("target_version must be >= 0")
        removed = [key for key, ver in self._retracted_by_version.items() if ver > target_version]
        for key in removed:
            del self._retracted_by_version[key]
        self._last_entries.clear()
        self._active_version = target_version
        return len(removed)
