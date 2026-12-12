"""Unit tests for sorbent_life_norm shift invariance, zero-variance guards, and version fencing."""

from __future__ import annotations

import unittest
from dataclasses import replace

from rebreather_scrubber_pick.canister_lot_intake.contracts import SanitizedCandidate
from rebreather_scrubber_pick.sorbent_life_norm import (
    NormConfig,
    SorbentLifeNormService,
)


def _sanitized(
    *,
    profile: str = "wakulla_deep_90m",
    sku: str = "SOFNOLIME_797",
    lot_seq: int = 1,
    co2: float = 100.0,
    wob: float = 5.0,
    thermal: float = 8.0,
) -> SanitizedCandidate:
    return SanitizedCandidate(
        dive_profile=profile,
        canister_sku=sku,
        lot_seq=lot_seq,
        canonical_key=f"{profile}|{sku}|{lot_seq}",
        shard_id=lot_seq % 4,
        mesh_grade=8.5,
        dwell_minutes=200.0,
        water_temp_c=14.0,
        depth_m=75.0,
        rmv_lpm=15.0,
        moisture_pct=15.5,
        inspected_epoch_s=1759990000,
        raw_co2_margin=co2,
        raw_wob_index=wob,
        raw_thermal_factor=thermal,
    )


class TestSorbentLifeNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SorbentLifeNormService(NormConfig())

    def test_large_offset_shift_invariance(self) -> None:
        base = [
            _sanitized(lot_seq=1, co2=1.25, wob=2.10, thermal=3.40),
            _sanitized(lot_seq=2, co2=2.75, wob=2.60, thermal=3.90),
            _sanitized(lot_seq=3, co2=4.50, wob=3.30, thermal=4.70),
            _sanitized(lot_seq=4, co2=6.10, wob=3.80, thermal=5.20),
        ]
        huge_offset = 1e11
        shifted = [
            replace(
                item,
                raw_co2_margin=item.raw_co2_margin + huge_offset,
                raw_wob_index=item.raw_wob_index + huge_offset,
                raw_thermal_factor=item.raw_thermal_factor + huge_offset,
            )
            for item in base
        ]

        res_base = self.service.normalize_batch(base, version_epoch=1)
        res_shifted = SorbentLifeNormService().normalize_batch(shifted, version_epoch=1)

        self.assertEqual(
            [(c.z_co2_margin, c.z_wob_index, c.z_thermal_factor) for c in res_base.scaled],
            [(c.z_co2_margin, c.z_wob_index, c.z_thermal_factor) for c in res_shifted.scaled],
        )

    def test_zero_variance_and_empty_profile_guards(self) -> None:
        constant_items = [
            _sanitized(lot_seq=10, co2=150.0, wob=4.2, thermal=7.5),
            _sanitized(lot_seq=11, co2=150.0, wob=4.2, thermal=7.5),
            _sanitized(lot_seq=12, co2=150.0, wob=4.2, thermal=7.5),
        ]
        res = self.service.normalize_batch(constant_items, version_epoch=1)
        frame = res.frames["wakulla_deep_90m"]
        self.assertEqual(frame.std_co2, "0")
        self.assertEqual(set(frame.zero_var_fields), {"co2_margin", "wob_index", "thermal_factor"})
        for scaled in res.scaled:
            self.assertEqual(scaled.z_co2_margin, "0.000000000000")
            self.assertEqual(scaled.z_wob_index, "0.000000000000")

        empty_frame = self.service.fit_profile_frame("empty_cave", [], version_epoch=1)
        self.assertEqual(empty_frame.count, 0)
        self.assertEqual(empty_frame.std_co2, "0")

    def test_permutation_invariance_across_input_order(self) -> None:
        items = [
            _sanitized(profile="p_a", lot_seq=i, co2=100.0 + i * 3.1, wob=3.0 + i * 0.2, thermal=6.0 + i * 0.4)
            for i in range(8)
        ]
        fwd = self.service.normalize_batch(items, version_epoch=1)
        rev = SorbentLifeNormService().normalize_batch(list(reversed(items)), version_epoch=1)
        self.assertEqual(fwd.scaled, rev.scaled)
        self.assertEqual(fwd.frames, rev.frames)

    def test_multi_profile_isolation(self) -> None:
        items = [
            _sanitized(profile="cave_cold", lot_seq=1, co2=10.0, wob=1.0, thermal=2.0),
            _sanitized(profile="cave_cold", lot_seq=2, co2=30.0, wob=3.0, thermal=4.0),
            _sanitized(profile="cave_warm", lot_seq=3, co2=500.0, wob=50.0, thermal=60.0),
            _sanitized(profile="cave_warm", lot_seq=4, co2=520.0, wob=52.0, thermal=62.0),
        ]
        res = self.service.normalize_batch(items, version_epoch=1)
        self.assertEqual(sorted(res.frames.keys()), ["cave_cold", "cave_warm"])
        by_key = {c.canonical_key: c for c in res.scaled}
        self.assertEqual(
            by_key["cave_cold|SOFNOLIME_797|1"].z_co2_margin,
            by_key["cave_warm|SOFNOLIME_797|3"].z_co2_margin,
        )

    def test_single_item_profile_handled_without_nan(self) -> None:
        res = self.service.normalize_batch([_sanitized(lot_seq=99, co2=222.0)], version_epoch=1)
        self.assertEqual(res.scaled[0].z_co2_margin, "0.000000000000")
        self.assertEqual(res.frames["wakulla_deep_90m"].count, 1)

    def test_stale_version_rejected_and_reset_fences_history(self) -> None:
        items = [_sanitized(lot_seq=1, co2=100.0), _sanitized(lot_seq=2, co2=120.0)]
        self.service.normalize_batch(items, version_epoch=1)
        self.service.normalize_batch(items, version_epoch=2)
        with self.assertRaises(ValueError):
            self.service.normalize_batch(items, version_epoch=1)

        cleared = self.service.reset_to_version(1)
        self.assertEqual(cleared, 1)
        self.assertEqual(self.service.active_version, 1)
        self.assertEqual(self.service.get_cached_frames(2), {})
        self.assertIn("wakulla_deep_90m", self.service.get_cached_frames(1))


if __name__ == "__main__":
    unittest.main()
