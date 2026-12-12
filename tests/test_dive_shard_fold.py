"""Unit tests for dive_shard_fold six-mode parity, tie-breaking, retraction, and fencing."""

from __future__ import annotations

import unittest

from rebreather_scrubber_pick.canister_lot_intake import (
    CanisterCandidate,
    CanisterLotIntakeService,
)
from rebreather_scrubber_pick.dive_shard_fold import (
    DiveShardFoldService,
    FoldWeights,
)
from rebreather_scrubber_pick.sorbent_life_norm import (
    ScaledCandidate,
    SorbentLifeNormService,
)


def _sample_scaled(count: int = 16) -> tuple[ScaledCandidate, ...]:
    intake = CanisterLotIntakeService()
    norm = SorbentLifeNormService()
    raw = [
        CanisterCandidate(
            dive_profile="wakulla_deep_90m" if i % 2 == 0 else "mexico_cenote_45m",
            canister_sku=f"SKU_{i % 3}",
            lot_seq=500 + i,
            mesh_grade=8.0 + (i % 4) * 0.5,
            dwell_minutes=170.0 + (i * 9) % 70,
            water_temp_c=8.0 + (i % 6) * 1.5,
            depth_m=45.0 + (i * 7) % 60,
            rmv_lpm=14.0 + (i % 5) * 0.8,
            moisture_pct=14.5 + (i % 4) * 0.5,
            inspected_epoch_s=1759990000 + i,
        )
        for i in range(count)
    ]
    return norm.normalize_batch(intake.ingest_candidates(raw).candidates, version_epoch=1).scaled


class TestDiveShardFold(unittest.TestCase):
    def setUp(self) -> None:
        self.weights = FoldWeights()
        self.service = DiveShardFoldService()

    def test_six_mode_fold_parity_and_order_invariance(self) -> None:
        scaled = _sample_scaled(16)
        modes = ("single", "micro", "full", "shuffled", "sharded", "padded")
        results = [
            DiveShardFoldService().fold_candidates(
                scaled, self.weights, mode=m, top_k=5, micro_batch_size=3, version_epoch=1
            )
            for m in modes
        ]
        ref = results[0]
        for res in results[1:]:
            self.assertEqual(res.checksum_sha256, ref.checksum_sha256)
            self.assertEqual(res.total_score_dec, ref.total_score_dec)
            self.assertEqual(res.ranked, ref.ranked)

    def test_deterministic_tie_breaking_top_k(self) -> None:
        tied = [
            ScaledCandidate("cave_a", "SKU_B", 20, "cave_a|SKU_B|20", 1, 15.0, "1.000000000000", "0.000000000000", "0.000000000000", 1),
            ScaledCandidate("cave_a", "SKU_A", 30, "cave_a|SKU_A|30", 0, 15.0, "1.000000000000", "0.000000000000", "0.000000000000", 1),
            ScaledCandidate("cave_a", "SKU_A", 10, "cave_a|SKU_A|10", 2, 15.0, "1.000000000000", "0.000000000000", "0.000000000000", 1),
        ]
        fwd = self.service.fold_candidates(tied, self.weights, mode="full", top_k=3, version_epoch=1)
        rev = DiveShardFoldService().fold_candidates(
            list(reversed(tied)), self.weights, mode="shuffled", top_k=3, version_epoch=1
        )
        expected_order = ["cave_a|SKU_A|10", "cave_a|SKU_A|30", "cave_a|SKU_B|20"]
        self.assertEqual([r.canonical_key for r in fwd.ranked], expected_order)
        self.assertEqual([r.canonical_key for r in rev.ranked], expected_order)

    def test_late_retraction_matches_clean_exclusion(self) -> None:
        scaled = _sample_scaled(12)
        initial = self.service.fold_candidates(scaled, self.weights, mode="full", top_k=5, version_epoch=1)
        retract_key = initial.ranked[0].canonical_key
        retracted_fold = self.service.retract_canisters([retract_key], version_epoch=1, top_k=5)

        without_key = [item for item in scaled if item.canonical_key != retract_key]
        clean_fold = DiveShardFoldService().fold_candidates(
            without_key, self.weights, mode="full", top_k=5, version_epoch=1
        )
        self.assertEqual(retracted_fold.checksum_sha256, clean_fold.checksum_sha256)
        self.assertEqual(retracted_fold.ranked, clean_fold.ranked)
        self.assertEqual(retracted_fold.total_score_dec, clean_fold.total_score_dec)

    def test_shard_merge_is_associative_across_shard_orders(self) -> None:
        scaled = _sample_scaled(14)
        by_shard: dict[int, list[ScaledCandidate]] = {}
        for item in scaled:
            by_shard.setdefault(item.shard_id, []).append(item)
        accs = [self.service.fold_shard(sid, items, self.weights) for sid, items in by_shard.items()]

        merged_fwd = self.service.merge_shards(accs, top_k=5, version_epoch=1)
        merged_rev = self.service.merge_shards(list(reversed(accs)), top_k=5, version_epoch=1)
        self.assertEqual(merged_fwd.checksum_sha256, merged_rev.checksum_sha256)
        self.assertEqual(merged_fwd.total_score_dec, merged_rev.total_score_dec)

    def test_rollback_reset_clears_newer_retractions(self) -> None:
        scaled = _sample_scaled(10)
        self.service.fold_candidates(scaled, self.weights, mode="full", top_k=5, version_epoch=1)
        self.service.retract_canisters([scaled[0].canonical_key], version_epoch=1, top_k=5)
        self.service.retract_canisters([scaled[1].canonical_key], version_epoch=2, top_k=5)
        self.assertEqual(len(self.service.retracted_keys), 2)

        cleared = self.service.reset_to_version(1)
        self.assertEqual(cleared, 1)
        self.assertIn(scaled[0].canonical_key, self.service.retracted_keys)
        self.assertNotIn(scaled[1].canonical_key, self.service.retracted_keys)

    def test_unsupported_mode_and_invalid_top_k_rejected(self) -> None:
        scaled = _sample_scaled(4)
        with self.assertRaises(ValueError):
            self.service.fold_candidates(scaled, self.weights, mode="unknown", top_k=3)
        with self.assertRaises(ValueError):
            self.service.fold_candidates(scaled, self.weights, mode="full", top_k=0)


if __name__ == "__main__":
    unittest.main()
