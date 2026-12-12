> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Rebreather Scrubber Pick

Deterministic micro-batch candidate ranking, shard aggregation, and versioned SQLite ledger for deep-cave closed-circuit rebreather (CCR) soda-lime CO2 scrubber canister selection.

Pure Python 3.11 standard-library implementation with zero third-party runtime dependencies.

## Local Quickstart & Verification

Run the full unit test suite and CLI checks directly with Python 3.11+:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q
```

Run the built-in CLI workflows:

```bash
PYTHONPATH=src python3 -m rebreather_scrubber_pick demo
PYTHONPATH=src python3 -m rebreather_scrubber_pick bench --items 600 --batches 12
PYTHONPATH=src python3 -m rebreather_scrubber_pick fault-replay
PYTHONPATH=src python3 -m rebreather_scrubber_pick reinspect --bootstrap --moisture 20.7 --seq 1 --key recheck-001
PYTHONPATH=src python3 -m rebreather_scrubber_pick serve --host 127.0.0.1 --port 8000
```

## Supplementary Inspection (补检) Workflow

A supplementary inspection re-measures a published canister identity. The system
enforces the following contract:

- **Latest inspection wins per canonical key** `(dive_profile, canister_sku, lot_seq)`
  using the monotonic order token `(inspection_seq, inspected_epoch_s)` (explicit
  sequence always orders above epoch-only records). An older record arriving late is
  persisted as `STALE`, audited, and never flips the effective reading back.
- **Idempotent retries**: every inspection carries (or deterministically derives) an
  `inspection_key`; repeating the same key with the same payload replays the stored
  receipt (`replayed: true`) and adds no inspection row or ledger version. Reusing a
  key with a different digest raises `InspectionKeyConflictError` (HTTP `409`).
  Malformed submissions are rejected with `400` and may be retried unchanged.
- **Safety exclusions**: a latest reading that is damp (`moisture_pct > gate
  max_moisture_quarantine_pct`, default `18.5`) or out of physical bounds produces
  `damp_quarantined` / `out_of_bounds`. Such keys are removed from the fold board,
  excluded from gate lot-weight normalization and the drift baseline, and every
  disposition writes an audit reason (`inspection_audit`).
- **System decision — amend vs defer**: `POST /api/v1/scrubber/reinspections` returns
  `publication_decision.action`:
  - `amend_now` — a safety-disqualified canister exists in the active candidate
    universe (including a currently published board member). The pipeline reruns
    intake→norm→fold→gate over the active snapshot with latest readings overlaid and
    commits a new ledger version (`batch_key=reinspection:<inspection_key>`); the
    response includes `rank_perturbation` (keys removed/added). The `defer` hint cannot
    override this safety rule.
  - `defer_next_version` — the latest inspection is healthy (or its key is absent from
    the active universe). The reading is registered and overlaid on the next rank
    batch without perturbing the published version. `publish: "amend"` forces a
    rerank for healthy updates.
- **Rollback consistency**: `POST /api/v1/scrubber/rollback` fences inspection records
  with `applied_version > target` to `ROLLED_BACK`, rebuilds the live latest-view and
  quarantine set, and re-fences norm/fold/step/gate state and weights. Retrying the
  same supplementary inspection after rollback still replays its submission receipt
  without adding rows or versions (the submission log and audit trail are append-only).

## Domain Architecture & Subpackages

Deep-cave CCR missions require selecting soda-lime scrubber canisters that maximize CO2 absorption dwell time while keeping work-of-breathing resistance low under cold, high-pressure cave conditions. Candidate batches arrive from inspection lots, warehouse micro-batches, or partitioned shards and must yield identical Top-K rankings regardless of batching, padding, or arrival order.

The package `src/rebreather_scrubber_pick/` is structured into seven isolated domain subpackages plus top-level orchestration:

| Subpackage | Responsibility |
| --- | --- |
| `canister_lot_intake` | Candidate ingestion, causal inspection-lot cutoff, expired/padding mask filtering, finite-value validation, and canonical `(dive_profile, canister_sku, lot_seq)` sharding. |
| `sorbent_life_norm` | Midrange-anchored shift-invariant feature scaling for CO2 absorption margin, breathing resistance, and thermal stability with zero-variance and empty-profile guards. |
| `dive_shard_fold` | High-precision compensated canonical-order score folding, deterministic tie-broken Top-K ranking across six execution modes, and late canister retraction. |
| `breakthrough_step` | Regularized proximal micro-batch ranking-weight gradient accumulator with norm clipping, mission-decay step schedule, version fencing, and atomic rollback buffer clearing. |
| `hypercapnia_gate` | Cross-batch early CO2 breakthrough drift detector, overflow-safe max-shifted exponential lot weighting, damp-sorbent lot quarantine, and policy version fencing. |
| `reinspection` | Supplementary-inspection (补检) registry: per-canister latest-wins ordering, idempotent retry/conflict keys, stale late-record rejection, damp/out-of-bounds disposition, deterministic amend-vs-defer publication decision, reading overlay, and audit reasons. |
| `scrubber_wal_db` | SQLite WAL ledger (`scrubber_versions`, `canister_rank_commits`, `retracted_canisters`, `rank_batch_payloads`, `inspection_records`, `inspection_audit`, `inspection_submissions`) with `BEGIN IMMEDIATE` optimistic version concurrency, idempotent batch-key replay/conflict checks, retraction, inspection audit, and rollback. |
| `dive_parity_bench` | Six-mode parity verifier (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), fault-replay harness, and linear-memory benchmark using `tracemalloc`. |

Top-level entry points: `pipeline.py`, `http_api.py`, `cli.py`, and `__main__.py`.

## HTTP API & Configuration

Runtime defaults live in `config/defaults.json` and can be overridden via environment variable `SCRUBBER_DB_PATH` or CLI flags.

Exposed HTTP endpoints (`ThreadingHTTPServer`):

- `GET /healthz`: service liveness and active ledger version.
- `GET /routes`: machine-readable list of registered routes.
- `POST /api/v1/scrubber/rank`: ingest a candidate batch, compute deterministic Top-K canister rankings, run hypercapnia gate evaluation, optionally apply proximal weight updates, and commit to the WAL ledger. The body may additionally carry an `inspections` list processed after the rank commit.
- `GET /api/v1/scrubber/ledger`: inspect active version epoch, committed versions, active retractions, active ranking weights, latest gate verdict, and the `reinspection` state (latest inspections, quarantined keys, audit events).
- `POST /api/v1/scrubber/rollback`: atomically roll back the WAL ledger to an earlier version and fence downstream normalization, fold, gradient, and reinspection state.
- `POST /api/v1/scrubber/parity`: run six-mode parity audit over supplied or synthetic cave-dive candidate lots.
- `POST /api/v1/scrubber/reinspections` (aliases `/reinspection`, `/reinspect`, `/recheck`, `/inspections`, `/inspection`): submit one supplementary inspection (flat fields, nested `{"inspection": {...}}`, or `{"inspections": [...]}` batch); returns the replay flag, disposition/reason, deterministic `publication_decision` (`amend_now`/`defer_next_version`/`stale_rejected`/`failed_recorded`), the amended board plus `rank_perturbation` when amending, and audit events. `409` on key conflict or strict stale ordering; `400` on malformed payload.
- `GET /api/v1/scrubber/inspections`: latest effective inspection records and current safety-quarantine keys.
- `GET /api/v1/scrubber/audit` (alias `/audit-log`): append-only inspection and rollback audit trail with reasons.

## Phase-2 Roadmap

Planned follow-on work documented in `docs/DESIGN.md` and `docs/SPEC.md`:

- Pluggable multi-gas helium/oxygen partial-pressure attenuation curves for ultra-deep (>150 m) cave profiles.
- Asynchronous WAL replication hook for read-only expedition tablet mirrors.
- Multi-objective Pareto frontier export balancing scrubber weight, canister geometry, and cold-water CO2 margin.

## Optional Container Deployment

To run the HTTP API in an isolated container mapped to host port `18589`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18589/healthz
docker compose down
```
