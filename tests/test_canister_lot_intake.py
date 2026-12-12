"""Unit tests for canister_lot_intake validation, masking, causal cutoff, and sharding."""

from __future__ import annotations

import math
import unittest

from rebreather_scrubber_pick.canister_lot_intake import (
    CanisterCandidate,
    CanisterLotIntakeService,
    IntakePolicy,
)


def _make_candidate(
    *,
    profile: str = "wakulla_deep_90m",
    sku: str = "SOFNOLIME_797",
    lot_seq: int = 101,
    mesh_grade: float = 8.5,
    dwell_minutes: float = 210.0,
    water_temp_c: float = 12.0,
    depth_m: float = 85.0,
    rmv_lpm: float = 16.5,
    moisture_pct: float = 15.2,
    inspected_epoch_s: int = 1759990000,
    is_padded: bool = False,
    is_expired: bool = False,
) -> CanisterCandidate:
    return CanisterCandidate(
        dive_profile=profile,
        canister_sku=sku,
        lot_seq=lot_seq,
        mesh_grade=mesh_grade,
        dwell_minutes=dwell_minutes,
        water_temp_c=water_temp_c,
        depth_m=depth_m,
        rmv_lpm=rmv_lpm,
        moisture_pct=moisture_pct,
        inspected_epoch_s=inspected_epoch_s,
        is_padded=is_padded,
        is_expired=is_expired,
    )


class TestCanisterLotIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = IntakePolicy(causal_cutoff_epoch_s=1760000000, shard_count=4)
        self.service = CanisterLotIntakeService(self.policy)

    def test_padding_and_expired_masks_isolated(self) -> None:
        clean = [
            _make_candidate(lot_seq=101, dwell_minutes=210.0),
            _make_candidate(lot_seq=102, dwell_minutes=230.0),
        ]
        padded_and_expired = self.service.inject_padding(clean, pad_count=5)
        padded_and_expired.append(_make_candidate(lot_seq=103, is_expired=True))

        res_clean = self.service.ingest_candidates(clean)
        res_noisy = self.service.ingest_candidates(padded_and_expired)

        self.assertEqual(res_clean.candidates, res_noisy.candidates)
        self.assertEqual(res_noisy.summary.padded_dropped, 5)
        self.assertEqual(res_noisy.summary.expired_dropped, 1)
        self.assertEqual(res_noisy.summary.accepted, 2)

    def test_non_finite_and_future_causal_cutoff_rejected(self) -> None:
        items = [
            _make_candidate(lot_seq=201),
            _make_candidate(lot_seq=202, dwell_minutes=math.nan),
            _make_candidate(lot_seq=203, water_temp_c=math.inf),
            _make_candidate(lot_seq=204, depth_m=-math.inf),
            _make_candidate(lot_seq=205, inspected_epoch_s=1760000001),
            _make_candidate(lot_seq=206, inspected_epoch_s=1760000000),
        ]
        res = self.service.ingest_candidates(items)
        self.assertEqual(res.summary.non_finite_dropped, 3)
        self.assertEqual(res.summary.future_leaked_dropped, 1)
        self.assertEqual([c.lot_seq for c in res.candidates], [201, 206])

    def test_canonical_sharding_is_order_independent(self) -> None:
        items = [_make_candidate(sku=f"SKU_{i % 3}", lot_seq=300 + i) for i in range(12)]
        fwd = self.service.ingest_candidates(items)
        rev = self.service.ingest_candidates(list(reversed(items)))

        self.assertEqual(fwd.candidates, rev.candidates)
        self.assertEqual(fwd.summary.shard_counts, rev.summary.shard_counts)
        for cand in fwd.candidates:
            expected_shard = self.service.assign_shard(
                cand.dive_profile, cand.canister_sku, cand.lot_seq
            )
            self.assertEqual(cand.shard_id, expected_shard)

    def test_duplicate_canonical_keys_deduplicated(self) -> None:
        dup_a = _make_candidate(lot_seq=401, dwell_minutes=200.0)
        dup_b = _make_candidate(lot_seq=401, dwell_minutes=240.0)
        res = self.service.ingest_candidates([dup_a, dup_b])
        self.assertEqual(res.summary.accepted, 1)
        self.assertEqual(res.summary.duplicate_dropped, 1)
        self.assertEqual(res.candidates[0].dwell_minutes, 200.0)

    def test_out_of_bounds_physical_metrics_filtered(self) -> None:
        items = [
            _make_candidate(lot_seq=501, depth_m=2.0),
            _make_candidate(lot_seq=502, depth_m=260.0),
            _make_candidate(lot_seq=503, water_temp_c=0.5),
            _make_candidate(lot_seq=504, rmv_lpm=0.0),
            _make_candidate(lot_seq=505, depth_m=90.0),
        ]
        res = self.service.ingest_candidates(items)
        self.assertEqual(res.summary.out_of_bounds_dropped, 4)
        self.assertEqual([c.lot_seq for c in res.candidates], [505])

    def test_micro_batch_partition_and_shard_repartition(self) -> None:
        raw = [_make_candidate(lot_seq=600 + i) for i in range(10)]
        chunks = self.service.partition_micro_batches(raw, batch_size=3)
        self.assertEqual([len(ch) for ch in chunks], [3, 3, 3, 1])

        ingested = self.service.ingest_candidates(raw)
        shards = self.service.repartition_shards(ingested.candidates)
        self.assertEqual(sum(len(v) for v in shards.values()), 10)
        with self.assertRaises(ValueError):
            self.service.partition_micro_batches(raw, batch_size=0)


if __name__ == "__main__":
    unittest.main()
