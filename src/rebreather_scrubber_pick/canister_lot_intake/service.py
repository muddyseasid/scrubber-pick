"""Causal canister lot validation, physical feature derivation, and deterministic sharding."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence

from .contracts import (
    CanisterCandidate,
    IntakeBatchResult,
    IntakePolicy,
    IntakeSummary,
    SanitizedCandidate,
    canonical_key_str,
)


class CanisterLotIntakeService:
    """Filters, validates, and deterministically shards CCR scrubber canister lots."""

    def __init__(self, policy: IntakePolicy | None = None) -> None:
        self._policy = policy or IntakePolicy()

    @property
    def policy(self) -> IntakePolicy:
        return self._policy

    def update_policy(self, policy: IntakePolicy) -> None:
        self._policy = policy

    def assign_shard(self, dive_profile: str, canister_sku: str, lot_seq: int) -> int:
        """Compute deterministic shard index from canonical identity."""
        key = canonical_key_str(dive_profile, canister_sku, lot_seq).encode("utf-8")
        digest = hashlib.sha256(key).digest()
        bucket = int.from_bytes(digest[:8], "big")
        return bucket % self._policy.shard_count

    def _is_all_finite(self, candidate: CanisterCandidate) -> bool:
        numeric_fields = (
            candidate.mesh_grade,
            candidate.dwell_minutes,
            candidate.water_temp_c,
            candidate.depth_m,
            candidate.rmv_lpm,
            candidate.moisture_pct,
        )
        return all(isinstance(val, (int, float)) and math.isfinite(val) for val in numeric_fields)

    def _within_physical_bounds(self, candidate: CanisterCandidate) -> bool:
        p = self._policy
        if not candidate.dive_profile.strip() or not candidate.canister_sku.strip():
            return False
        if candidate.lot_seq < 0:
            return False
        if candidate.mesh_grade <= 0.0 or candidate.dwell_minutes <= 0.0:
            return False
        if candidate.rmv_lpm <= 0.0:
            return False
        if candidate.depth_m < p.min_depth_m or candidate.depth_m > p.max_depth_m:
            return False
        if candidate.water_temp_c < p.min_temp_c or candidate.water_temp_c > p.max_temp_c:
            return False
        if candidate.moisture_pct < 0.0 or candidate.moisture_pct > 100.0:
            return False
        return True

    def _derive_physical_metrics(
        self, candidate: CanisterCandidate
    ) -> tuple[float, float, float]:
        """Derive deterministic CO2 margin, work-of-breathing, and thermal stability."""
        ambient_ata = 1.0 + (candidate.depth_m / 10.0)
        temp_penalty = max(0.0, 18.0 - candidate.water_temp_c) * 1.15
        hydration_delta = abs(candidate.moisture_pct - 15.5) * 2.4
        mesh_surface_gain = candidate.mesh_grade * 1.85
        co2_margin = (
            (candidate.dwell_minutes * 1.4)
            + mesh_surface_gain
            - (candidate.rmv_lpm * 3.1)
            - temp_penalty
            - hydration_delta
        )

        # Higher mesh number (finer granules) and higher ambient gas density raise WOB.
        wob_index = (
            (ambient_ata * candidate.rmv_lpm * 0.042)
            + (candidate.mesh_grade * 0.28)
            + (candidate.moisture_pct * 0.015)
        )

        # Thermal stability rewards warmer cave water and ideal 14-17% hydration.
        thermal_factor = (
            (candidate.water_temp_c * 0.65)
            - (abs(candidate.moisture_pct - 15.5) * 0.45)
            - (ambient_ata * 0.12)
        )
        return co2_margin, wob_index, thermal_factor

    def ingest_candidates(
        self,
        candidates: Iterable[CanisterCandidate],
        *,
        sort_canonical: bool = True,
    ) -> IntakeBatchResult:
        """Validate, strip masks/non-finite/future lots, deduplicate, and shard."""
        total = 0
        padded_dropped = 0
        expired_dropped = 0
        non_finite_dropped = 0
        future_leaked_dropped = 0
        out_of_bounds_dropped = 0
        duplicate_dropped = 0

        accepted_by_key: dict[str, SanitizedCandidate] = {}

        for raw in candidates:
            total += 1
            if raw.is_padded:
                padded_dropped += 1
                continue
            if raw.is_expired or raw.retracted:
                expired_dropped += 1
                continue
            if not self._is_all_finite(raw):
                non_finite_dropped += 1
                continue
            if raw.inspected_epoch_s > self._policy.causal_cutoff_epoch_s:
                future_leaked_dropped += 1
                continue
            if not self._within_physical_bounds(raw):
                out_of_bounds_dropped += 1
                continue

            ckey = raw.canonical_key()
            if ckey in accepted_by_key:
                duplicate_dropped += 1
                continue

            co2_margin, wob_index, thermal_factor = self._derive_physical_metrics(raw)
            shard_id = self.assign_shard(raw.dive_profile, raw.canister_sku, raw.lot_seq)
            sanitized = SanitizedCandidate(
                dive_profile=raw.dive_profile,
                canister_sku=raw.canister_sku,
                lot_seq=raw.lot_seq,
                canonical_key=ckey,
                shard_id=shard_id,
                mesh_grade=float(raw.mesh_grade),
                dwell_minutes=float(raw.dwell_minutes),
                water_temp_c=float(raw.water_temp_c),
                depth_m=float(raw.depth_m),
                rmv_lpm=float(raw.rmv_lpm),
                moisture_pct=float(raw.moisture_pct),
                inspected_epoch_s=int(raw.inspected_epoch_s),
                raw_co2_margin=co2_margin,
                raw_wob_index=wob_index,
                raw_thermal_factor=thermal_factor,
            )
            accepted_by_key[ckey] = sanitized

        items = list(accepted_by_key.values())
        if sort_canonical:
            items.sort(key=lambda item: item.sort_key())

        shard_counts: dict[int, int] = {idx: 0 for idx in range(self._policy.shard_count)}
        for item in items:
            shard_counts[item.shard_id] = shard_counts.get(item.shard_id, 0) + 1

        summary = IntakeSummary(
            total_received=total,
            accepted=len(items),
            padded_dropped=padded_dropped,
            expired_dropped=expired_dropped,
            non_finite_dropped=non_finite_dropped,
            future_leaked_dropped=future_leaked_dropped,
            out_of_bounds_dropped=out_of_bounds_dropped,
            duplicate_dropped=duplicate_dropped,
            shard_counts=shard_counts,
        )
        return IntakeBatchResult(candidates=tuple(items), summary=summary)

    def partition_micro_batches(
        self, candidates: Sequence[CanisterCandidate], batch_size: int
    ) -> list[list[CanisterCandidate]]:
        """Slice raw candidates into fixed-size micro-batches."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        return [
            list(candidates[idx : idx + batch_size])
            for idx in range(0, len(candidates), batch_size)
        ]

    def repartition_shards(
        self, candidates: Sequence[SanitizedCandidate]
    ) -> dict[int, list[SanitizedCandidate]]:
        """Group sanitized candidates into canonical deterministic shards."""
        shards: dict[int, list[SanitizedCandidate]] = {
            idx: [] for idx in range(self._policy.shard_count)
        }
        for item in candidates:
            shards.setdefault(item.shard_id, []).append(item)
        for shard_items in shards.values():
            shard_items.sort(key=lambda entry: entry.sort_key())
        return shards

    def inject_padding(
        self, candidates: Sequence[CanisterCandidate], pad_count: int
    ) -> list[CanisterCandidate]:
        """Append masked padding records with extreme values to verify mask isolation."""
        padded = list(candidates)
        for idx in range(pad_count):
            padded.append(
                CanisterCandidate(
                    dive_profile="__pad_profile__",
                    canister_sku=f"PAD_SKU_{idx}",
                    lot_seq=900000 + idx,
                    mesh_grade=999.0,
                    dwell_minutes=99999.0,
                    water_temp_c=99.0,
                    depth_m=999.0,
                    rmv_lpm=99.0,
                    moisture_pct=99.0,
                    inspected_epoch_s=self._policy.causal_cutoff_epoch_s - 10,
                    is_padded=True,
                )
            )
        return padded

    @staticmethod
    def from_payload_dict(raw: dict[str, object]) -> CanisterCandidate:
        """Construct a CanisterCandidate from a JSON-decoded dictionary."""
        return CanisterCandidate(
            dive_profile=str(raw["dive_profile"]),
            canister_sku=str(raw["canister_sku"]),
            lot_seq=int(raw["lot_seq"]),
            mesh_grade=float(raw["mesh_grade"]),
            dwell_minutes=float(raw["dwell_minutes"]),
            water_temp_c=float(raw["water_temp_c"]),
            depth_m=float(raw["depth_m"]),
            rmv_lpm=float(raw["rmv_lpm"]),
            moisture_pct=float(raw["moisture_pct"]),
            inspected_epoch_s=int(raw["inspected_epoch_s"]),
            is_padded=bool(raw.get("is_padded", False)),
            is_expired=bool(raw.get("is_expired", False)),
            shard_tag=str(raw.get("shard_tag", "")),
            retracted=bool(raw.get("retracted", False)),
        )
