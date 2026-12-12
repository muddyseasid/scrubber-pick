# Architecture & Design: Rebreather Scrubber Pick

## 1. System Overview

`rebreather_scrubber_pick` ranks candidate closed-circuit rebreather (CCR) soda-lime CO2 scrubber canisters for deep-cave diving profiles. In field logistics and expedition planning, candidate canisters arrive across warehouse inspection lots, micro-batched inventory feeds, or sharded depot exports. Ranking outputs must remain strictly invariant across arrival order, micro-batch boundaries, shard partitioning, and padded sentinel records.

## 2. Subpackage DAG & Isolation Rules

Every domain subpackage resides under `src/rebreather_scrubber_pick/<subpackage>/` with `contracts.py`, `service.py`, and `__init__.py`. Cross-subpackage imports are strictly acyclic:

```text
canister_lot_intake
   ├──▶ sorbent_life_norm
   │       └──▶ dive_shard_fold
   │               ├──▶ breakthrough_step
   │               ├──▶ hypercapnia_gate
   │               └──▶ scrubber_wal_db ◀── hypercapnia_gate
   └──▶ hypercapnia_gate
                    ▼
            dive_parity_bench  ──▶ pipeline ──▶ http_api / cli
```

No shared utility dump module exists; each subpackage owns its own immutable dataclass contracts and domain service logic.

## 3. Numerical Invariance & Stability Design

### 3.1 Causal Intake & Mask Isolation (`canister_lot_intake`)
- Every incoming candidate is checked for finite floating-point metrics before entering any accumulator. Non-finite inputs (`NaN`, `+/-Inf`) are counted and dropped cleanly.
- Padding records (`is_padded=True`) and expired lots (`is_expired=True`) are stripped prior to feature scaling so mask rows never perturb sample counts, means, variances, or rankings.
- Inspection timestamps strictly greater than `causal_cutoff_epoch_s` are rejected to prevent future inspection-lot leakage into historical ranking runs.
- Deterministic shard assignment hashes the canonical key `(dive_profile, canister_sku, lot_seq)` via SHA-256 modulo `shard_count`, making shard layout independent of input order.

### 3.2 Shift-Invariant Feature Scaling (`sorbent_life_norm`)
- For each cave `dive_profile`, feature values are first centered around the exact midrange `(min_val + max_val) / 2` in 34-digit decimal arithmetic before summing centered residuals and squared residuals.
- This eliminates catastrophic cancellation when raw feature baselines carry large constant offsets (for example `1e12 + small_delta`).
- Zero-variance features and empty dive profiles return zeroed standardized scores and record affected fields explicitly rather than dividing by zero.

### 3.3 Compensated Canonical Folding & Tie-Breaking (`dive_shard_fold`)
- Candidate scores are evaluated in 34-digit decimal precision and accumulated in canonical sorted `(dive_profile, canister_sku, lot_seq)` order with explicit low-order residual compensation.
- Single-item, micro-batch, full-batch, shuffled, sharded, and padded execution paths converge to identical quantized scores, aggregate score totals, and SHA-256 result digests.
- Top-K ranking breaks exact score ties deterministically by ascending `(dive_profile, canister_sku, lot_seq)`.
- Late canister retraction removes specified canonical keys from active fold state and reproduces the exact ranking obtained if those canisters were never admitted.

### 3.4 Proximal Gradient Accumulation (`breakthrough_step`)
- Observed breakthrough-ratio feedback updates ranking weights via a regularized proximal step anchored to safe prior weights.
- Per-sample gradients are accumulated over canonically sorted keys using compensated 34-digit decimal sums, ensuring micro-batch gradient accumulation matches full-batch gradient updates identically.
- Gradient vectors are clipped by L2 norm before applying a mission-decay learning rate schedule.
- Every staged gradient carries a `version_epoch`; stale epochs are rejected, and version rollback atomically wipes staged buffers while restoring the target weight snapshot.

### 3.5 Drift Gate & Damp-Sorbent Quarantine (`hypercapnia_gate`)
- Lot weights are computed from breakthrough-risk logits after subtracting the maximum logit across active lots, avoiding exponential overflow on large positive logits and underflow collapse on extreme negative logits.
- Lots exceeding the damp-sorbent moisture threshold or exhibiting extreme outlier scores are quarantined before weight normalization.
- Cross-batch drift tracks dispersion against a rolling baseline window and raises `DRIFT_ALERT` when deviation exceeds `drift_z_threshold`.

### 3.6 SQLite WAL Ledger & Cross-Module Rollback (`scrubber_wal_db` + `pipeline`)
- Persistent state uses SQLite in WAL mode (`PRAGMA journal_mode=WAL`) with `BEGIN IMMEDIATE` write transactions.
- `commit_batch` enforces two invariants:
  1. **Idempotent replay vs. conflict**: re-submitting an existing `batch_key` with an identical `payload_digest` returns the recorded version; re-submitting the same `batch_key` with a different digest raises `BatchKeyConflictError`.
  2. **Optimistic concurrency**: commits require `expected_version == active_version`; stale writers receive `OptimisticConcurrencyError`.
- `rollback_version(target_version)` in `pipeline.py` commits the WAL rollback and atomically resets and fences downstream state across `sorbent_life_norm`, `dive_shard_fold`, `breakthrough_step`, and `hypercapnia_gate`.

## 4. Phase-2 Extension Hooks

The following extension boundaries are intentionally left decoupled for Phase-2 iteration without affecting Phase-1 behavior:
1. **Multi-gas diluent attenuation hook**: `canister_lot_intake` computes raw physical factors from depth and water temperature; a future diluent profile adapter can inject trimix/heliox density curves without altering downstream contracts.
2. **Expedition WAL snapshot mirror**: `scrubber_wal_db` exposes serializable version records suitable for shipping incremental read-only snapshots to offline dive computers.
3. **Custom Pareto re-ranker stage**: `dive_shard_fold` emits full exact decimal scores per candidate so a secondary multi-objective selector can post-process tied or near-tied canisters.
