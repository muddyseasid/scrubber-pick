"""Midrange-anchored shift-invariant feature scaling for cave-dive scrubber profiles."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Sequence

from ..canister_lot_intake.contracts import SanitizedCandidate
from .contracts import NormBatchResult, NormConfig, ProfileScaleFrame, ScaledCandidate

QUANT_12 = Decimal("0.000000000001")


class SorbentLifeNormService:
    """Computes shift-invariant z-scores per cave profile with zero-variance guards."""

    def __init__(self, config: NormConfig | None = None) -> None:
        self._config = config or NormConfig()
        self._active_version: int = 0
        self._frame_history: dict[int, dict[str, ProfileScaleFrame]] = {0: {}}

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def config(self) -> NormConfig:
        return self._config

    def _compensated_sum(self, values: Sequence[Decimal]) -> Decimal:
        """Sum Decimal sequence with residual compensation inside current precision context."""
        total = Decimal("0")
        comp = Decimal("0")
        for val in values:
            tentative = total + val
            if abs(total) >= abs(val):
                comp += (total - tentative) + val
            else:
                comp += (val - tentative) + total
            total = tentative
        return total + comp

    def _compute_axis_stats(
        self, values: Sequence[Decimal], field_name: str
    ) -> tuple[Decimal, Decimal, Decimal, bool]:
        """Compute midrange anchor, mean, and population std without cancellation."""
        count = len(values)
        if count == 0:
            return Decimal("0"), Decimal("0"), Decimal("0"), True

        with localcontext() as ctx:
            ctx.prec = self._config.precision_digits
            min_v = min(values)
            max_v = max(values)
            anchor = (min_v + max_v) / Decimal("2")
            shifted = [v - anchor for v in values]
            n_dec = Decimal(count)
            mean_shifted = self._compensated_sum(shifted) / n_dec
            mean_val = anchor + mean_shifted

            if count <= 1:
                return anchor, mean_val, Decimal("0"), True

            centered = [d - mean_shifted for d in shifted]
            sq_terms = [c * c for c in centered]
            variance = self._compensated_sum(sq_terms) / n_dec
            if variance <= Decimal("0"):
                return anchor, mean_val, Decimal("0"), True

            std_val = variance.sqrt()
            is_zero_var = std_val <= self._config.epsilon_std
            if is_zero_var:
                return anchor, mean_val, Decimal("0"), True
            return anchor, mean_val, std_val, False

    def _standardize_value(
        self, raw_val: Decimal, anchor: Decimal, mean_val: Decimal, std_val: Decimal
    ) -> Decimal:
        """Compute clipped shift-invariant standardized score."""
        if std_val <= self._config.epsilon_std:
            return Decimal("0")
        with localcontext() as ctx:
            ctx.prec = self._config.precision_digits
            shifted_raw = raw_val - anchor
            shifted_mean = mean_val - anchor
            z_val = (shifted_raw - shifted_mean) / std_val
            clip = self._config.clip_z
            if z_val > clip:
                z_val = clip
            elif z_val < -clip:
                z_val = -clip
            return z_val.quantize(QUANT_12, rounding=ROUND_HALF_EVEN)

    def fit_profile_frame(
        self,
        dive_profile: str,
        candidates: Sequence[SanitizedCandidate],
        version_epoch: int,
    ) -> ProfileScaleFrame:
        """Build a midrange-anchored scale frame for one cave-dive profile."""
        if not candidates:
            return ProfileScaleFrame.empty(dive_profile, version_epoch)

        ordered = sorted(candidates, key=lambda item: item.sort_key())
        co2_vals = [Decimal(str(item.raw_co2_margin)) for item in ordered]
        wob_vals = [Decimal(str(item.raw_wob_index)) for item in ordered]
        therm_vals = [Decimal(str(item.raw_thermal_factor)) for item in ordered]

        a_co2, m_co2, s_co2, zv_co2 = self._compute_axis_stats(co2_vals, "co2_margin")
        a_wob, m_wob, s_wob, zv_wob = self._compute_axis_stats(wob_vals, "wob_index")
        a_thm, m_thm, s_thm, zv_thm = self._compute_axis_stats(therm_vals, "thermal_factor")

        zero_fields: list[str] = []
        if zv_co2:
            zero_fields.append("co2_margin")
        if zv_wob:
            zero_fields.append("wob_index")
        if zv_thm:
            zero_fields.append("thermal_factor")

        return ProfileScaleFrame(
            dive_profile=dive_profile,
            count=len(ordered),
            version_epoch=version_epoch,
            anchor_co2=str(a_co2),
            mean_co2=str(m_co2),
            std_co2=str(s_co2),
            anchor_wob=str(a_wob),
            mean_wob=str(m_wob),
            std_wob=str(s_wob),
            anchor_thermal=str(a_thm),
            mean_thermal=str(m_thm),
            std_thermal=str(s_thm),
            zero_var_fields=tuple(zero_fields),
        )

    def normalize_batch(
        self,
        candidates: Sequence[SanitizedCandidate],
        *,
        version_epoch: int | None = None,
    ) -> NormBatchResult:
        """Fit per-profile scale frames in canonical order and standardize all candidates."""
        target_epoch = self._active_version if version_epoch is None else version_epoch
        if target_epoch < self._active_version:
            raise ValueError(
                f"stale normalization version {target_epoch} < active {self._active_version}"
            )

        ordered = sorted(candidates, key=lambda item: item.sort_key())
        by_profile: dict[str, list[SanitizedCandidate]] = {}
        for item in ordered:
            by_profile.setdefault(item.dive_profile, []).append(item)

        frames: dict[str, ProfileScaleFrame] = {}
        for profile in sorted(by_profile.keys()):
            frames[profile] = self.fit_profile_frame(profile, by_profile[profile], target_epoch)

        scaled_items: list[ScaledCandidate] = []
        for item in ordered:
            frame = frames[item.dive_profile]
            z_co2 = self._standardize_value(
                Decimal(str(item.raw_co2_margin)),
                Decimal(frame.anchor_co2),
                Decimal(frame.mean_co2),
                Decimal(frame.std_co2),
            )
            z_wob = self._standardize_value(
                Decimal(str(item.raw_wob_index)),
                Decimal(frame.anchor_wob),
                Decimal(frame.mean_wob),
                Decimal(frame.std_wob),
            )
            z_thm = self._standardize_value(
                Decimal(str(item.raw_thermal_factor)),
                Decimal(frame.anchor_thermal),
                Decimal(frame.mean_thermal),
                Decimal(frame.std_thermal),
            )
            scaled_items.append(
                ScaledCandidate(
                    dive_profile=item.dive_profile,
                    canister_sku=item.canister_sku,
                    lot_seq=item.lot_seq,
                    canonical_key=item.canonical_key,
                    shard_id=item.shard_id,
                    moisture_pct=item.moisture_pct,
                    z_co2_margin=f"{z_co2:.12f}",
                    z_wob_index=f"{z_wob:.12f}",
                    z_thermal_factor=f"{z_thm:.12f}",
                    scale_version=target_epoch,
                )
            )

        self._active_version = target_epoch
        self._frame_history[target_epoch] = dict(frames)
        return NormBatchResult(
            scaled=tuple(scaled_items),
            frames=frames,
            version_epoch=target_epoch,
        )

    def get_cached_frames(self, version_epoch: int | None = None) -> dict[str, ProfileScaleFrame]:
        epoch = self._active_version if version_epoch is None else version_epoch
        return dict(self._frame_history.get(epoch, {}))

    def reset_to_version(self, target_version: int) -> int:
        """Fence and discard cached profile scale frames strictly newer than target_version."""
        if target_version < 0:
            raise ValueError("target_version must be >= 0")
        stale_keys = [ep for ep in self._frame_history if ep > target_version]
        for ep in stale_keys:
            del self._frame_history[ep]
        self._frame_history.setdefault(target_version, {})
        self._active_version = target_version
        return len(stale_keys)
