"""Command-line interface for demo, benchmark, fault-replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from .breakthrough_step import FeedbackLabel
from .dive_parity_bench import DiveParityBenchService
from .http_api import create_server
from .pipeline import PipelineConfig, ScrubberPickPipeline


def _default_config_path() -> Path | None:
    candidate = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    return candidate if candidate.is_file() else None


def _build_pipeline(db_path: str | None = None) -> ScrubberPickPipeline:
    resolved_db = db_path or os.environ.get("SCRUBBER_DB_PATH")
    cfg_path = _default_config_path()
    if cfg_path is not None:
        cfg = PipelineConfig.from_json_file(cfg_path, db_path=resolved_db)
    else:
        cfg = PipelineConfig(db_path=resolved_db or ":memory:")
    return ScrubberPickPipeline(cfg)


def run_demo(db_path: str | None = None) -> dict[str, object]:
    """Run an end-to-end cave-dive canister rank, retraction, and rollback demonstration."""
    pipeline = _build_pipeline(db_path or ":memory:")
    try:
        candidates_v1 = pipeline.parity_bench.build_synthetic_candidates(18, seed_offset=0)
        res_v1 = pipeline.submit_rank_batch(
            batch_key="demo-batch-001",
            candidates=candidates_v1,
            expected_version=0,
            mode="sharded",
            top_k=5,
        )
        top_key = str(res_v1["ranked"][0]["canonical_key"])  # type: ignore[index]
        retract_res = pipeline.retract_and_rerank(
            canonical_key=top_key,
            reason="moisture_seal_recheck",
            top_k=5,
        )

        candidates_v2 = pipeline.parity_bench.build_synthetic_candidates(18, seed_offset=20)
        feedback = [
            FeedbackLabel(
                canonical_key=c.canonical_key(),
                observed_margin_score=0.72,
                sample_weight=1.0,
            )
            for c in candidates_v2[:4]
        ]
        res_v2 = pipeline.submit_rank_batch(
            batch_key="demo-batch-002",
            candidates=candidates_v2,
            expected_version=1,
            mode="micro",
            top_k=5,
            feedback=feedback,
        )
        rollback_res = pipeline.rollback_version(1)
        parity_res = pipeline.run_parity_audit(candidates_v1, top_k=5)
        return {
            "command": "demo",
            "batch_v1": {
                "version_epoch": res_v1["version_epoch"],
                "checksum_sha256": res_v1["checksum_sha256"],
                "top_ranked": res_v1["ranked"][:3],  # type: ignore[index]
            },
            "retraction": {
                "canonical_key": top_key,
                "new_checksum": retract_res["checksum_sha256"],
            },
            "batch_v2": {
                "version_epoch": res_v2["version_epoch"],
                "step": res_v2["step"],
            },
            "rollback": rollback_res,
            "six_mode_parity_all_match": parity_res.all_match,
        }
    finally:
        pipeline.close()


def run_bench(items: int, batches: int) -> dict[str, object]:
    """Execute synthetic cave-dive throughput and memory benchmark."""
    bench = DiveParityBenchService()
    report = bench.run_benchmark(items=items, batches=batches)
    payload = report.to_dict()
    payload["command"] = "bench"
    return payload


def run_fault_replay() -> tuple[int, dict[str, object]]:
    """Run six-mode parity and fault-replay checks and return (exit_code, report)."""
    bench = DiveParityBenchService()
    report = bench.run_fault_replay()
    payload = report.to_dict()
    payload["command"] = "fault-replay"
    exit_code = 0 if report.all_passed else 1
    return exit_code, payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rebreather-scrubber-pick",
        description="CCR soda-lime scrubber canister micro-batch ranking and parity CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end ranking, retraction, and rollback demo.")
    demo_p.add_argument("--db-path", default=":memory:", help="SQLite WAL file path or :memory:")

    bench_p = sub.add_parser("bench", help="Benchmark throughput, P95 latency, and tracemalloc KiB.")
    bench_p.add_argument("--items", type=int, default=600, help="Total candidate items to score")
    bench_p.add_argument("--batches", type=int, default=12, help="Number of batches to split across")

    sub.add_parser("fault-replay", help="Verify six-mode parity and rollback/retraction fencing.")

    serve_p = sub.add_parser("serve", help="Start the ThreadingHTTPServer API.")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port number")
    serve_p.add_argument("--db-path", default=None, help="SQLite WAL file path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        print(json.dumps(run_demo(args.db_path), indent=2, sort_keys=True))
        return 0

    if args.command == "bench":
        print(json.dumps(run_bench(args.items, args.batches), indent=2, sort_keys=True))
        return 0

    if args.command == "fault-replay":
        code, report = run_fault_replay()
        print(json.dumps(report, indent=2, sort_keys=True))
        return code

    if args.command == "serve":
        pipeline = _build_pipeline(args.db_path)
        server = create_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            pipeline.close()
        return 0

    parser.print_help(sys.stderr)
    return 2
