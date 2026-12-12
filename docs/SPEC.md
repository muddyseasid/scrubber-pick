# Functional & Interface Specification

## 1. Canonical Domain Entities

### 1.1 Candidate Record (`CanisterCandidate`)
- `dive_profile` (`str`): expedition profile identifier (e.g., `wakulla_deep_90m`).
- `canister_sku` (`str`): soda-lime scrubber canister model (e.g., `SOFNOLIME_797`).
- `lot_seq` (`int`): monotonic manufacturing lot sequence number.
- `mesh_grade` (`float`): granule mesh index controlling gas contact and breathing resistance.
- `dwell_minutes` (`float`): rated CO2 absorption dwell duration in minutes.
- `water_temp_c` (`float`): ambient cave water temperature in Celsius.
- `depth_m` (`float`): planned maximum cave depth in meters.
- `rmv_lpm` (`float`): diver respiratory minute volume in L/min.
- `moisture_pct` (`float`): sorbent moisture percentage.
- `inspected_epoch_s` (`int`): lot QA inspection Unix timestamp in seconds.
- `is_padded` (`bool`): mask flag for fixed-shape batch padding rows.
- `is_expired` (`bool`): shelf-life expiration flag.

Canonical identity key: `(dive_profile, canister_sku, lot_seq)` serialized as `"{dive_profile}|{canister_sku}|{lot_seq}"`.

## 2. Invariant Contracts

1. **Six-Mode Ranking Parity**: Given the same active candidate set, executing in `single`, `micro`, `full`, `shuffled`, `sharded`, or `padded` mode produces identical Top-K canonical keys, quantized decimal scores, aggregate score sum, and SHA-256 digest.
2. **Shift Invariance**: Adding a large constant offset (e.g. `1e12`) to raw feature values produces identical standardized z-scores and Top-K rankings.
3. **Zero-Variance & Empty Guard**: Constant features yield exact `0` z-scores; empty dive profiles return zero-count frames without raising arithmetic errors.
4. **Causal Inspection Cutoff**: Candidates with `inspected_epoch_s > causal_cutoff_epoch_s` never enter scaling, folding, or ledger commits.
5. **Extreme Logit Stability**: Lot weighting remains finite and normalized to sum `1.0` even for logits at `+/- 1e4`.
6. **Optimistic Concurrency & Idempotency**: Duplicate `batch_key` with matching payload digest replays safely; mismatched digest raises a conflict error; stale `expected_version` is rejected.
7. **Atomic Retraction & Rollback Fencing**: Retracting a canister yields the same Top-K as never submitting it; rolling back to version `V` restores weights and resets normalization cache, fold cache, staged gradient buffer, and drift baseline to epoch `V`.

## 3. CLI Specification

Command entry: `python3 -m rebreather_scrubber_pick <command> [options]`

| Command | Arguments | Output |
| --- | --- | --- |
| `demo` | `[--db-path PATH]` | JSON summary of initial rank commit, late retraction rerank, and version rollback. |
| `bench` | `[--items N] [--batches B]` | JSON metrics: `items`, `batches`, `total_ms`, `throughput_items_per_sec`, `p95_batch_ms`, `peak_memory_kib`, `bytes_per_item`. |
| `fault-replay` | none | JSON audit of 6-mode parity, retraction parity, rollback fencing, stale epoch rejection, idempotent replay, and conflict rejection. Exits `0` only if all checks pass. |
| `serve` | `[--host HOST] [--port PORT] [--db-path PATH]` | Starts `ThreadingHTTPServer` until interrupted. |

## 4. HTTP Endpoint Specification

| Method & Path | Request Body | Success Status & Response |
| --- | --- | --- |
| `GET /healthz` | none | `200` `{"status": "ok", "active_version": int, "service": "rebreather_scrubber_pick"}` |
| `GET /routes` | none | `200` `{"routes": [...]}` |
| `POST /api/v1/scrubber/rank` | `{"batch_key": str, "expected_version": int, "mode": str, "top_k": int, "candidates": [...], "feedback": [...]}` | `200` commit receipt, Top-K rankings, gate verdict, and optional step receipt. `409` on version/batch-key conflict; `400` on malformed payload. |
| `GET /api/v1/scrubber/ledger` | none | `200` active version, version list, active retractions, active weights, and last gate verdict. |
| `POST /api/v1/scrubber/rollback` | `{"target_version": int}` | `200` rollback receipt with restored weights and fenced module epochs. `400` on invalid target version. |
| `POST /api/v1/scrubber/parity` | `{"top_k": int, "candidates": [...]}` (optional candidates uses deterministic synthetic set) | `200` six-mode parity audit report. |

## 5. Performance & Memory Targets

- Full unit test suite completes in under 1.0 second on a single core.
- Benchmark memory growth remains linear `O(N)` with bounded `bytes_per_item` verified via `tracemalloc`.
- Phase-2 hooks for multi-gas curves, WAL streaming mirrors, and Pareto export remain decoupled behind dataclass contracts.
