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
PYTHONPATH=src python3 -m rebreather_scrubber_pick serve --host 127.0.0.1 --port 8000
```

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
| `scrubber_wal_db` | SQLite WAL ledger (`scrubber_versions`, `canister_rank_commits`, `retracted_canisters`) with `BEGIN IMMEDIATE` optimistic version concurrency, idempotent batch-key replay/conflict checks, retraction, and rollback. |
| `dive_parity_bench` | Six-mode parity verifier (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), fault-replay harness, and linear-memory benchmark using `tracemalloc`. |

Top-level entry points: `pipeline.py`, `http_api.py`, `cli.py`, and `__main__.py`.

## HTTP API & Configuration

Runtime defaults live in `config/defaults.json` and can be overridden via environment variable `SCRUBBER_DB_PATH` or CLI flags.

Exposed HTTP endpoints (`ThreadingHTTPServer`):

- `GET /healthz`: service liveness and active ledger version.
- `GET /routes`: machine-readable list of registered routes.
- `POST /api/v1/scrubber/rank`: ingest a candidate batch, compute deterministic Top-K canister rankings, run hypercapnia gate evaluation, optionally apply proximal weight updates, and commit to the WAL ledger.
- `GET /api/v1/scrubber/ledger`: inspect active version epoch, committed versions, active retractions, and active ranking weights.
- `POST /api/v1/scrubber/rollback`: atomically roll back the WAL ledger to an earlier version and fence downstream normalization, fold, gradient, and gate state.
- `POST /api/v1/scrubber/parity`: run six-mode parity audit over supplied or synthetic cave-dive candidate lots.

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
