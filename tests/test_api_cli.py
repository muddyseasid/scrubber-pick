"""Unit tests for HTTP API router dispatch, ephemeral-port HTTP smoke test, and CLI."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from rebreather_scrubber_pick.cli import main as cli_main
from rebreather_scrubber_pick.http_api import ScrubberApiRouter, create_server
from rebreather_scrubber_pick.pipeline import PipelineConfig, ScrubberPickPipeline


def _candidate_payloads(count: int = 8) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for idx in range(count):
        rows.append(
            {
                "dive_profile": "wakulla_deep_90m" if idx % 2 == 0 else "mexico_cenote_45m",
                "canister_sku": f"SOFNOLIME_{797 + (idx % 2)}",
                "lot_seq": 2000 + idx,
                "mesh_grade": 8.0 + (idx % 3) * 0.5,
                "dwell_minutes": 180.0 + idx * 7.5,
                "water_temp_c": 10.0 + (idx % 5) * 1.2,
                "depth_m": 55.0 + idx * 5.0,
                "rmv_lpm": 15.0 + (idx % 4) * 0.7,
                "moisture_pct": 15.0 + (idx % 3) * 0.4,
                "inspected_epoch_s": 1759990000 + idx,
            }
        )
    return rows


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = ScrubberPickPipeline(PipelineConfig(db_path=":memory:"))
        self.router = ScrubberApiRouter(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_dispatch(self) -> None:
        code, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_version"], 0)

        code_r, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}  # type: ignore[index]
        self.assertIn("/api/v1/scrubber/rank", paths)
        self.assertIn("/api/v1/scrubber/rollback", paths)

    def test_rank_ledger_and_rollback_endpoints(self) -> None:
        body = json.dumps(
            {
                "batch_key": "api-batch-1",
                "expected_version": 0,
                "mode": "sharded",
                "top_k": 4,
                "candidates": _candidate_payloads(8),
            }
        ).encode("utf-8")
        code, ranked = self.router.dispatch("POST", "/api/v1/scrubber/rank", body)
        self.assertEqual(code, 200)
        self.assertEqual(ranked["version_epoch"], 1)
        self.assertEqual(len(ranked["ranked"]), 4)  # type: ignore[arg-type]

        code_l, ledger = self.router.dispatch("GET", "/api/v1/scrubber/ledger")
        self.assertEqual(code_l, 200)
        self.assertEqual(ledger["active_version"], 1)

        rb_body = json.dumps({"target_version": 0}).encode("utf-8")
        code_rb, rb = self.router.dispatch("POST", "/api/v1/scrubber/rollback", rb_body)
        self.assertEqual(code_rb, 200)
        self.assertEqual(rb["target_version"], 0)
        self.assertEqual(self.pipeline.wal.get_active_version(), 0)

    def test_conflict_and_bad_request_status_codes(self) -> None:
        body = json.dumps(
            {
                "batch_key": "api-conflict-1",
                "expected_version": 0,
                "candidates": _candidate_payloads(4),
            }
        ).encode("utf-8")
        code1, _ = self.router.dispatch("POST", "/api/v1/scrubber/rank", body)
        self.assertEqual(code1, 200)

        stale_body = json.dumps(
            {
                "batch_key": "api-conflict-2",
                "expected_version": 0,
                "candidates": _candidate_payloads(4),
            }
        ).encode("utf-8")
        code_c, err_c = self.router.dispatch("POST", "/api/v1/scrubber/rank", stale_body)
        self.assertEqual(code_c, 409)
        self.assertEqual(err_c["error"], "conflict")

        code_b, _ = self.router.dispatch("POST", "/api/v1/scrubber/rank", b"{bad-json")
        self.assertEqual(code_b, 400)

        code_nf, _ = self.router.dispatch("GET", "/no/such/route")
        self.assertEqual(code_nf, 404)

    def test_parity_endpoint_dispatch(self) -> None:
        body = json.dumps({"top_k": 3, "candidates": _candidate_payloads(10)}).encode("utf-8")
        code, report = self.router.dispatch("POST", "/api/v1/scrubber/parity", body)
        self.assertEqual(code, 200)
        self.assertTrue(report["all_match"])
        self.assertEqual(len(report["modes"]), 6)  # type: ignore[arg-type]

    def test_ephemeral_port_http_smoke(self) -> None:
        server = create_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_and_bench(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["six_mode_parity_all_match"])

        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--items", "60", "--batches", "3"])
        self.assertEqual(rc_bench, 0)
        bench_out = json.loads(buf_bench.getvalue())
        self.assertEqual(bench_out["items"], 60)
        self.assertGreater(bench_out["peak_memory_kib"], 0.0)

    def test_cli_fault_replay(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["all_passed"])


if __name__ == "__main__":
    unittest.main()
