"""Unit tests for breakthrough_step proximal micro-batch gradient accumulation and rollback."""

from __future__ import annotations

import unittest
from decimal import Decimal

from rebreather_scrubber_pick.breakthrough_step import (
    BreakthroughStepService,
    FeedbackLabel,
    ProximalStepConfig,
    StaleEpochError,
)
from rebreather_scrubber_pick.dive_shard_fold.contracts import FoldWeights, ScoredEntry


def _make_entries() -> list[ScoredEntry]:
    return [
        ScoredEntry("wakulla_deep_90m", "SOFNOLIME_797", 1, "wakulla_deep_90m|SOFNOLIME_797|1", 0, 15.0, "1.100000000000", "-0.400000000000", "0.500000000000", "0.800000000000"),
        ScoredEntry("wakulla_deep_90m", "INTERSORB_812", 2, "wakulla_deep_90m|INTERSORB_812|2", 1, 15.5, "-0.600000000000", "0.900000000000", "-0.200000000000", "-0.550000000000"),
        ScoredEntry("mexico_cenote_45m", "SPHERASORB_48", 3, "mexico_cenote_45m|SPHERASORB_48|3", 2, 14.8, "0.400000000000", "0.100000000000", "0.700000000000", "0.350000000000"),
        ScoredEntry("mexico_cenote_45m", "SOFNOLIME_797", 4, "mexico_cenote_45m|SOFNOLIME_797|4", 3, 15.2, "-0.900000000000", "-0.600000000000", "-0.300000000000", "-0.250000000000"),
    ]


class TestBreakthroughStep(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = _make_entries()
        self.feedback = [
            FeedbackLabel(self.entries[0].canonical_key, 0.95, 1.0),
            FeedbackLabel(self.entries[1].canonical_key, -0.10, 1.5),
            FeedbackLabel(self.entries[2].canonical_key, 0.55, 1.0),
            FeedbackLabel(self.entries[3].canonical_key, 0.20, 0.5),
        ]

    def test_micro_batch_vs_full_batch_gradient_parity(self) -> None:
        full_svc = BreakthroughStepService(FoldWeights(), ProximalStepConfig())
        full_svc.stage_micro_batch(self.entries, self.feedback, version_epoch=0)
        full_receipt = full_svc.apply_staged_step(version_epoch=0, next_version_epoch=1)

        micro_svc = BreakthroughStepService(FoldWeights(), ProximalStepConfig(accum_micro_steps=2))
        micro_svc.stage_micro_batch(self.entries[:2], list(reversed(self.feedback[:2])), version_epoch=0)
        pending = micro_svc.apply_staged_step(version_epoch=0, next_version_epoch=1, force=False)
        self.assertFalse(pending.applied)
        micro_svc.stage_micro_batch(self.entries[2:], list(reversed(self.feedback[2:])), version_epoch=0)
        micro_receipt = micro_svc.apply_staged_step(version_epoch=0, next_version_epoch=1, force=False)

        self.assertTrue(micro_receipt.applied)
        self.assertEqual(full_receipt.weights_after, micro_receipt.weights_after)
        self.assertEqual(full_receipt.grad_norm, micro_receipt.grad_norm)

    def test_norm_clipping_and_stale_epoch_fencing(self) -> None:
        cfg = ProximalStepConfig(max_grad_norm=Decimal("0.05"))
        svc = BreakthroughStepService(FoldWeights(), cfg)
        extreme_fb = [FeedbackLabel(self.entries[0].canonical_key, 50.0, 2.0)]
        svc.stage_micro_batch(self.entries, extreme_fb, version_epoch=0)
        receipt = svc.apply_staged_step(version_epoch=0, next_version_epoch=1)
        self.assertTrue(receipt.clipped)
        self.assertEqual(svc.active_version, 1)

        with self.assertRaises(StaleEpochError):
            svc.stage_micro_batch(self.entries, extreme_fb, version_epoch=0)
        with self.assertRaises(StaleEpochError):
            svc.apply_staged_step(version_epoch=0, next_version_epoch=2)

    def test_rollback_wipes_staged_buffer_and_restores_weights(self) -> None:
        svc = BreakthroughStepService(FoldWeights(), ProximalStepConfig())
        initial_weights = svc.current_weights
        svc.stage_micro_batch(self.entries, self.feedback, version_epoch=0)
        step1 = svc.apply_staged_step(version_epoch=0, next_version_epoch=1)
        self.assertNotEqual(step1.weights_after, initial_weights)

        # Stage partial gradients at epoch 1, then roll back to 0.
        svc.stage_micro_batch(self.entries[:2], self.feedback[:2], version_epoch=1)
        self.assertEqual(svc.staged_count, 2)

        snap = svc.rollback_to_version(0)
        self.assertEqual(svc.staged_count, 0)
        self.assertEqual(svc.active_version, 0)
        self.assertEqual(svc.step_index, 0)
        self.assertEqual(snap.weights, initial_weights)

    def test_mission_decay_learning_rate_schedule(self) -> None:
        svc = BreakthroughStepService(FoldWeights(), ProximalStepConfig(decay_rate=Decimal("0.25")))
        svc.stage_micro_batch(self.entries, self.feedback, version_epoch=0)
        r1 = svc.apply_staged_step(version_epoch=0, next_version_epoch=1)
        svc.stage_micro_batch(self.entries, self.feedback, version_epoch=1)
        r2 = svc.apply_staged_step(version_epoch=1, next_version_epoch=2)
        self.assertGreater(Decimal(r1.effective_lr), Decimal(r2.effective_lr))

    def test_proximal_regularization_pulls_towards_prior(self) -> None:
        prior = FoldWeights(w_co2="0.50", w_wob="-0.30", w_thermal="0.20", bias="0.00")
        low_reg = BreakthroughStepService(prior, ProximalStepConfig(l2_prox_lambda=Decimal("0.0")))
        high_reg = BreakthroughStepService(prior, ProximalStepConfig(l2_prox_lambda=Decimal("10.0")))

        low_reg.stage_micro_batch(self.entries, self.feedback, version_epoch=0)
        high_reg.stage_micro_batch(self.entries, self.feedback, version_epoch=0)
        r_low = low_reg.apply_staged_step(version_epoch=0, next_version_epoch=1)
        r_high = high_reg.apply_staged_step(version_epoch=0, next_version_epoch=1)

        dist_low = abs(Decimal(r_low.weights_after.w_co2) - Decimal(prior.w_co2))
        dist_high = abs(Decimal(r_high.weights_after.w_co2) - Decimal(prior.w_co2))
        self.assertLess(dist_high, dist_low)

    def test_non_finite_feedback_ignored_safely(self) -> None:
        svc = BreakthroughStepService(FoldWeights())
        added = svc.stage_micro_batch(
            self.entries,
            [FeedbackLabel(self.entries[0].canonical_key, float("nan"), 1.0)],
            version_epoch=0,
        )
        self.assertEqual(added, 0)
        receipt = svc.apply_staged_step(version_epoch=0, next_version_epoch=1)
        self.assertFalse(receipt.applied)


if __name__ == "__main__":
    unittest.main()
