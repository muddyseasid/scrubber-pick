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
8. **Latest Inspection Wins (补检)**: For a canonical key, only the inspection with the greatest monotonic order token `(order_kind, inspection_seq, inspected_epoch_s)` is effective. An identical `inspection_key`+digest retry replays the stored receipt without inserting a row or version; the same key with a different digest raises a conflict. An older record arriving late is audited as stale and cannot replace newer readings or quarantine state.
9. **Safety Exclusion & Audit Reasons**: A latest inspection whose merged readings are damp (`moisture_pct > damp threshold`, default `18.5`) or outside physical bounds yields `damp_quarantined` / `out_of_bounds`; the key is absent from the ranked board, from gate lot-weight normalization, and from the active-only drift baseline. Every disposition and publication decision writes an audit row with a machine-readable reason.
10. **Deterministic Publication Decision**: Safety exclusions for a key in the active candidate universe force `amend_now` (immediate new ledger version with a rerun board and `rank_perturbation`), even under a `defer` hint. Healthy reading corrections default to `defer_next_version` (registered overlay applied by the next rank commit); `publish="amend"` forces a rerank. Decisions depend only on records, thresholds, and the active ledger state.
11. **Rollback of Inspection State**: Rolling back to `V` marks inspection records with `applied_version > V` as `ROLLED_BACK`, rebuilds the latest-view/quarantine set from APPLIED rows at `V`, and restores board/weights/isolation to `V`. The append-only submission/audit logs survive; retrying the same supplementary inspection afterwards returns the idempotent replay and adds no record or version.
12. **Stability & Performance Guards**: Common depth-datum offsets with constant diver RMV and constant mesh grade preserve z-scores and Top-K order/checksum; the `bench` p95 latency and tracemalloc peak memory must stay within the recorded Phase-1 baseline envelope (linear `O(N)`).

## 3. CLI Specification

Command entry: `python3 -m rebreather_scrubber_pick <command> [options]`

| Command | Arguments | Output |
| --- | --- | --- |
| `demo` | `[--db-path PATH]` | JSON summary of initial rank commit, supplementary-inspection amendment, late retraction rerank, and version rollback. |
| `bench` | `[--items N] [--batches B]` | JSON metrics: `items`, `batches`, `total_ms`, `throughput_items_per_sec`, `p95_batch_ms`, `peak_memory_kib`, `bytes_per_item`. |
| `fault-replay` | none | JSON audit of 6-mode parity, retraction parity, rollback fencing, stale epoch rejection, idempotent replay, and conflict rejection. Exits `0` only if all checks pass. |
| `reinspect` (aliases `reinspection`, `recheck`) | `[--db-path PATH] [--key K] [--canonical-key K\|--profile P --sku S --lot-seq N] [--seq N] [--epoch S] [--moisture P] [--depth M] [--mesh G] [--dwell D] [--temp T] [--rmv R] [--result completed\|failed] [--reason R] [--operator O] [--publish auto\|amend\|defer] [--top-k K] [--mode M] [--bootstrap]` | JSON receipt with `publication_decision`, disposition/reason, amended board and rank perturbation when `amend_now`, and audit events. Exit `2` on rejection. |
| `serve` | `[--host HOST] [--port PORT] [--db-path PATH]` | Starts `ThreadingHTTPServer` until interrupted. |

## 4. HTTP Endpoint Specification

| Method & Path | Request Body | Success Status & Response |
| --- | --- | --- |
| `GET /healthz` | none | `200` `{"status": "ok", "active_version": int, "service": "rebreather_scrubber_pick"}` |
| `GET /routes` | none | `200` `{"routes": [...]}` |
| `POST /api/v1/scrubber/rank` | `{"batch_key": str, "expected_version": int, "mode": str, "top_k": int, "candidates": [...], "feedback": [...]}` | `200` commit receipt, Top-K rankings, gate verdict, and optional step receipt. `409` on version/batch-key conflict; `400` on malformed payload. |
| `GET /api/v1/scrubber/ledger` | none | `200` active version, version list, active retractions, active weights, and last gate verdict. |
| `POST /api/v1/scrubber/rollback` | `{"target_version": int}` | `200` rollback receipt with restored weights and fenced module epochs (including reinspection view/quarantine). `400` on invalid target version. |
| `POST /api/v1/scrubber/parity` | `{"top_k": int, "candidates": [...]}` (optional candidates uses deterministic synthetic set) | `200` six-mode parity audit report. |
| `POST /api/v1/scrubber/reinspections` (aliases `/reinspection`, `/reinspect`, `/recheck`, `/inspections`, `/inspection`) | Inspection mapping with `inspection_key` (optional, derived), canonical identity (`canonical_key` or profile/sku/lot_seq), ordering (`inspection_seq` and/or `inspected_epoch_s`), readings (`moisture_pct`, `depth_m`, …), `result`, `reason`, `publish` (`auto`/`amend`/`defer`), `top_k`, `mode`; also accepts `{"inspection": {...}}` or `{"inspections": [...]}` | `200` receipt: `replayed`, `disposition`/`reason`, `publication_decision` (`amend_now`/`defer_next_version`/`stale_rejected`/`failed_recorded`), `ranked` board, `rank_perturbation` on amendment, `audit_events`. `409` on key digest conflict or strict stale ordering; `400` on malformed/non-finite payload. |
| `GET /api/v1/scrubber/inspections` | none | `200` latest effective inspection rows, policy, and `quarantined_keys`. |
| `GET /api/v1/scrubber/audit` (alias `/audit-log`) | none | `200` append-only `audit_events` with reasons and active version. |

## 5. Performance & Memory Targets

- Full unit test suite completes in under 1.0 second on a single core.
- Benchmark memory growth remains linear `O(N)` with bounded `bytes_per_item` verified via `tracemalloc`.
- Phase-2 hooks for multi-gas curves, WAL streaming mirrors, and Pareto export remain decoupled behind dataclass contracts.
