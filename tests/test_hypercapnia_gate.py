"""Unit tests for hypercapnia_gate overflow-safe lot weighting, quarantine, and drift detection."""

from __future__ import annotations

import math
import unittest

from rebreather_scrubber_pick.dive_shard_fold.contracts import ScoredEntry
from rebreather_scrubber_pick.hypercapnia_gate import (
    GatePolicy,
    HypercapniaGateService,
    LotHealthSignal,
    StaleGateVersionError,
)


def _signal(
    lot_seq: int,
    *,
    mean_score: float = 0.5,
    moisture: float = 15.2,
    risk_logit: float = 0.5,
) -> LotHealthSignal:
    return LotHealthSignal(
        dive_profile="wakulla_deep_90m",
        canister_sku="SOFNOLIME_797",
        lot_seq=lot_seq,
        mean_score=mean_score,
        max_moisture_pct=moisture,
        risk_logit=risk_logit,
        sample_count=3,
    )


class TestHypercapniaGate(unittest.TestCase):
    def setUp(self) -> None:
        self.service = HypercapniaGateService(GatePolicy())

    def test_extreme_logits_no_overflow_or_underflow(self) -> None:
        huge_pos = self.service.stable_shifted_weights([10000.0, 10001.0, 9999.0])
        self.assertTrue(all(math.isfinite(w) for w in huge_pos))
        self.assertAlmostEqual(sum(huge_pos), 1.0, places=10)
        self.assertGreater(huge_pos[1], huge_pos[0])

        huge_neg = self.service.stable_shifted_weights([-10000.0, -9998.0, -10005.0])
        self.assertTrue(all(math.isfinite(w) for w in huge_neg))
        self.assertAlmostEqual(sum(huge_neg), 1.0, places=10)
        self.assertGreater(huge_neg[1], huge_neg[0])

    def test_damp_sorbent_and_outlier_lot_quarantine(self) -> None:
        signals = [
            _signal(101, mean_score=0.65, moisture=15.0, risk_logit=0.65),
            _signal(102, mean_score=0.45, moisture=19.8, risk_logit=0.45),
            _signal(103, mean_score=-4.2, moisture=15.1, risk_logit=-4.2),
        ]
        verdict = self.service.evaluate_signals(signals, batch_key="b1", version_epoch=1)
        self.assertEqual(verdict.gate_status, "QUARANTINE_ACTIVE")
        self.assertEqual(
            set(verdict.quarantined_lots),
            {"wakulla_deep_90m|SOFNOLIME_797|102", "wakulla_deep_90m|SOFNOLIME_797|103"},
        )
        active_weights = [w.normalized_weight for w in verdict.lot_weights if not w.quarantined]
        self.assertEqual(len(active_weights), 1)
        self.assertAlmostEqual(active_weights[0], 1.0, places=9)

    def test_cross_batch_drift_alert_triggered(self) -> None:
        self.service.evaluate_signals([_signal(1, mean_score=0.50)], batch_key="b1", version_epoch=1)
        self.service.evaluate_signals([_signal(2, mean_score=0.52)], batch_key="b2", version_epoch=2)
        self.service.evaluate_signals([_signal(3, mean_score=0.49)], batch_key="b3", version_epoch=3)
        alert = self.service.evaluate_signals(
            [_signal(4, mean_score=-1.40)], batch_key="b4", version_epoch=4
        )
        self.assertTrue(alert.drift_detected)
        self.assertEqual(alert.gate_status, "DRIFT_ALERT")
        self.assertGreater(alert.drift_score, self.service.policy.drift_z_threshold)

    def test_stale_version_rejected_and_reset_fences_quarantines(self) -> None:
        self.service.evaluate_signals([_signal(1, moisture=15.0)], batch_key="b1", version_epoch=1)
        self.service.evaluate_signals(
            [_signal(2, moisture=15.0), _signal(3, moisture=20.5)],
            batch_key="b2",
            version_epoch=2,
        )
        with self.assertRaises(StaleGateVersionError):
            self.service.evaluate_signals([_signal(4)], batch_key="b3", version_epoch=1)

        cleared = self.service.reset_to_version(1)
        self.assertGreaterEqual(cleared, 2)
        self.assertEqual(self.service.active_version, 1)
        self.assertEqual(self.service.quarantined_lots, frozenset())

    def test_evaluate_entries_builds_deterministic_lot_signals(self) -> None:
        entries = [
            ScoredEntry("wakulla_deep_90m", "SOFNOLIME_797", 10, "wakulla_deep_90m|SOFNOLIME_797|10", 0, 15.0, "0.5", "0.1", "0.2", "0.450000000000"),
            ScoredEntry("wakulla_deep_90m", "INTERSORB_812", 11, "wakulla_deep_90m|INTERSORB_812|11", 1, 15.3, "0.2", "0.3", "0.1", "0.200000000000"),
        ]
        verdict = self.service.evaluate_entries(entries, batch_key="ent-1", version_epoch=1)
        self.assertEqual(verdict.gate_status, "PASS")
        self.assertEqual(len(verdict.lot_weights), 2)
        self.assertAlmostEqual(sum(w.normalized_weight for w in verdict.lot_weights), 1.0, places=9)

    def test_empty_signal_batch_passes_without_error(self) -> None:
        verdict = self.service.evaluate_signals([], batch_key="empty-b", version_epoch=1)
        self.assertEqual(verdict.gate_status, "PASS")
        self.assertEqual(verdict.lot_weights, ())
        self.assertEqual(self.service.stable_shifted_weights([]), [])


if __name__ == "__main__":
    unittest.main()
