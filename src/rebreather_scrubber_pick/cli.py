"""Command-line interface for demo, benchmark, fault-replay, reinspection, and HTTP server."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Sequence

from .breakthrough_step import FeedbackLabel
from .dive_parity_bench import DiveParityBenchService
from .http_api import create_server
from .pipeline import PipelineConfig, ScrubberPickPipeline
from .reinspection import (
    InspectionKeyConflictError as ReinspectionKeyConflictError,
    InspectionRecord,
    StaleInspectionError,
)
from .scrubber_wal_db import OptimisticConcurrencyError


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
    """Run an end-to-end cave-dive canister rank, supplementary inspection, retraction, and rollback demo."""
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

        # 补检：对已公布的榜首滤筒做补充检验，测得受潮（20.8% > 18.5% 隔离线）。
        # 系统按安全策略立即改榜：受潮筒移出正式榜，权重/漂移基线不再计入，并留审计因。
        reinspect_res = pipeline.submit_reinspection(
            InspectionRecord(
                inspection_key="demo-reinspection-001",
                canonical_key=top_key,
                inspection_seq=2,
                inspected_epoch_s=1760000200,
                moisture_pct=20.8,
                reason="supplementary_moisture_seal_check",
                operator="field-qa",
            ),
            publish="auto",
            top_k=5,
            mode="sharded",
        )
        amended_version = int(reinspect_res["version_epoch"])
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
            expected_version=amended_version,
            mode="micro",
            top_k=5,
            feedback=feedback,
        )
        # 回滚到补检前的 v1：榜单、权重、隔离与补检状态一并回到该版。
        rollback_res = pipeline.rollback_version(1)
        parity_res = pipeline.run_parity_audit(candidates_v1, top_k=5)
        amended_keys = [str(row["canonical_key"]) for row in reinspect_res["ranked"]]  # type: ignore[index]
        return {
            "command": "demo",
            "batch_v1": {
                "version_epoch": res_v1["version_epoch"],
                "checksum_sha256": res_v1["checksum_sha256"],
                "top_ranked": res_v1["ranked"][:3],  # type: ignore[index]
            },
            "reinspection": {
                "inspection_key": reinspect_res["reinspection"]["inspection_key"],  # type: ignore[index]
                "canonical_key": top_key,
                "decision": reinspect_res["publication_decision"]["action"],  # type: ignore[index]
                "decision_reason": reinspect_res["publication_decision"]["reason_code"],  # type: ignore[index]
                "amended_version": amended_version,
                "damp_key_absent_from_amended_board": top_key not in amended_keys,
                "audit_reasons": [event["reason"] for event in reinspect_res["audit_events"]],  # type: ignore[index]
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


def run_reinspect_cli(args: argparse.Namespace) -> tuple[int, dict[str, object]]:
    """Submit one supplementary inspection from CLI flags, optionally bootstrapping a demo board."""
    pipeline = _build_pipeline(getattr(args, "db_path", None))
    try:
        canonical_key = getattr(args, "canonical_key", None)
        if getattr(args, "bootstrap", False) and not canonical_key:
            candidates = pipeline.parity_bench.build_synthetic_candidates(12, seed_offset=0)
            first = pipeline.submit_rank_batch(
                batch_key=f"cli-bootstrap-{int(time.time())}",
                candidates=candidates,
                expected_version=None,
                mode="sharded",
                top_k=5,
            )
            canonical_key = str(first["ranked"][0]["canonical_key"])  # type: ignore[index]

        record = InspectionRecord(
            inspection_key=getattr(args, "key", "") or "",
            canonical_key=canonical_key or "",
            dive_profile=getattr(args, "profile", "") or "",
            canister_sku=getattr(args, "sku", "") or "",
            lot_seq=args.lot_seq if getattr(args, "lot_seq", None) is not None else 0,
            inspection_seq=getattr(args, "seq", None),
            inspected_epoch_s=getattr(args, "epoch", 0) or int(time.time()),
            moisture_pct=getattr(args, "moisture", None),
            mesh_grade=getattr(args, "mesh", None),
            dwell_minutes=getattr(args, "dwell", None),
            water_temp_c=getattr(args, "temp", None),
            depth_m=getattr(args, "depth", None),
            rmv_lpm=getattr(args, "rmv", None),
            result=getattr(args, "result", "completed"),
            reason=getattr(args, "reason", "") or "",
            operator=getattr(args, "operator", "") or "",
        )
        result = pipeline.submit_reinspection(
            record,
            publish=getattr(args, "publish", "auto"),
            top_k=getattr(args, "top_k", None),
            mode=getattr(args, "mode", "sharded"),
        )
        return 0, {"command": "reinspect", **result}
    except (ReinspectionKeyConflictError, StaleInspectionError, OptimisticConcurrencyError, ValueError) as exc:
        return 2, {"command": "reinspect", "error": "reinspection_rejected", "message": str(exc)}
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

    def _add_reinspect_args(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--db-path", default=None, help="SQLite WAL file path or :memory:")
        sub.add_argument("--key", default="", help="Idempotency inspection key (same retry replays)")
        sub.add_argument("--canonical-key", default="", help="Canonical key 'profile|sku|lot_seq'")
        sub.add_argument("--profile", default="", help="Dive profile identifier")
        sub.add_argument("--sku", default="", help="Canister SKU")
        sub.add_argument("--lot-seq", type=int, default=None, help="Manufacturing lot sequence")
        sub.add_argument("--seq", type=int, default=None, help="Monotonic inspection sequence per canister")
        sub.add_argument("--epoch", type=int, default=0, help="Inspection Unix timestamp seconds")
        sub.add_argument("--moisture", type=float, default=None, help="Latest moisture percentage")
        sub.add_argument("--mesh", type=float, default=None, help="Mesh grade")
        sub.add_argument("--dwell", type=float, default=None, help="Rated dwell minutes")
        sub.add_argument("--temp", type=float, default=None, help="Water temperature Celsius")
        sub.add_argument("--depth", type=float, default=None, help="Depth meters")
        sub.add_argument("--rmv", type=float, default=None, help="Respiratory minute volume L/min")
        sub.add_argument("--result", default="completed", choices=("completed", "failed"), help="Inspection outcome")
        sub.add_argument("--reason", default="", help="Audit reason text")
        sub.add_argument("--operator", default="", help="Inspection operator")
        sub.add_argument("--publish", default="auto", choices=("auto", "amend", "defer"), help="Publication policy")
        sub.add_argument("--top-k", type=int, default=None, help="Top-K for an immediate amendment")
        sub.add_argument("--mode", default="sharded", help="Fold mode for an immediate amendment")
        sub.add_argument(
            "--bootstrap", action="store_true",
            help="First commit a deterministic synthetic board and inspect its current top canister",
        )

    reinspect_p = sub.add_parser(
        "reinspect", help="Submit a supplementary inspection (补检) and get the amend/defer decision."
    )
    _add_reinspect_args(reinspect_p)
    for alias_name in ("reinspection", "recheck"):
        alias_p = sub.add_parser(alias_name, help=f"Alias for the 'reinspect' command ({alias_name}).")
        _add_reinspect_args(alias_p)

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

    if args.command in ("reinspect", "reinspection", "recheck"):
        code, payload = run_reinspect_cli(args)
        print(json.dumps(payload, indent=2, sort_keys=True))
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
