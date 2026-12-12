"""Unit tests for dive_parity_bench six-mode parity, fault replay, and O(N) benchmark."""

from __future__ import annotations

import unittest

from rebreather_scrubber_pick.dive_parity_bench import DiveParityBenchService
from rebreather_scrubber_pick.dive_shard_fold.contracts import FoldWeights


class TestDiveParityBench(unittest.TestCase):
    def setUp(self) -> None:
        self.service = DiveParityBenchService()

    def test_six_mode_parity_audit_exact_match(self) -> None:
        report = self.service.verify_six_mode_parity(top_k=5)
        self.assertTrue(report.all_match)
        self.assertEqual(report.mismatches, ())
        self.assertEqual(len(report.modes), 6)
        checksums = {m.checksum_sha256 for m in report.modes}
        self.assertEqual(len(checksums), 1)

    def test_fault_replay_rollback_fencing_and_retraction(self) -> None:
        report = self.service.run_fault_replay()
        self.assertTrue(report.all_passed)
        self.assertTrue(report.parity_passed)
        self.assertTrue(report.retraction_passed)
        self.assertTrue(report.rollback_fencing_passed)
        self.assertTrue(report.stale_epoch_rejected)
        self.assertTrue(report.idempotent_replay_passed)
        self.assertTrue(report.conflict_rejected)

    def test_synthetic_generator_is_deterministic(self) -> None:
        first = self.service.build_synthetic_candidates(12, seed_offset=5)
        second = self.service.build_synthetic_candidates(12, seed_offset=5)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 12)

    def test_parity_holds_under_custom_weights(self) -> None:
        custom = FoldWeights(w_co2="0.75", w_wob="-0.45", w_thermal="0.25", bias="-0.10")
        candidates = self.service.build_synthetic_candidates(18, seed_offset=7)
        report = self.service.verify_six_mode_parity(candidates, top_k=4, weights=custom)
        self.assertTrue(report.all_match)
        self.assertEqual(len(report.modes[0].top_k_keys), 4)

    def test_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        report = self.service.run_benchmark(items=120, batches=4)
        self.assertEqual(report.items, 120)
        self.assertEqual(report.batches, 4)
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(report.p95_batch_ms, 0.0)
        self.assertGreater(report.peak_memory_kib, 0.0)
        self.assertLess(report.peak_memory_kib, 16384.0)

    def test_benchmark_rejects_non_positive_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.service.run_benchmark(items=0, batches=2)
        with self.assertRaises(ValueError):
            self.service.run_benchmark(items=10, batches=0)


if __name__ == "__main__":
    unittest.main()
