"""Standard-library ThreadingHTTPServer API and socket-free request router."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .breakthrough_step import FeedbackLabel, StaleEpochError
from .canister_lot_intake import CanisterLotIntakeService
from .hypercapnia_gate import StaleGateVersionError
from .pipeline import ScrubberPickPipeline
from .reinspection import InspectionKeyConflictError as ReinspectionKeyConflictError
from .reinspection import StaleInspectionError
from .scrubber_wal_db import BatchKeyConflictError, OptimisticConcurrencyError

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active WAL version"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {"method": "POST", "path": "/api/v1/scrubber/rank", "summary": "Rank and commit canister batch"},
    {"method": "GET", "path": "/api/v1/scrubber/ledger", "summary": "Query WAL versions and weights"},
    {"method": "POST", "path": "/api/v1/scrubber/rollback", "summary": "Rollback WAL and fence modules"},
    {"method": "POST", "path": "/api/v1/scrubber/parity", "summary": "Run six-mode ranking parity audit"},
    {"method": "POST", "path": "/api/v1/scrubber/reinspections", "summary": "Submit supplementary inspection; system decides board amend or next-version defer"},
    {"method": "POST", "path": "/api/v1/scrubber/reinspection", "summary": "Alias for POST /reinspections"},
    {"method": "POST", "path": "/api/v1/scrubber/reinspect", "summary": "Alias for POST /reinspections"},
    {"method": "POST", "path": "/api/v1/scrubber/recheck", "summary": "Alias for POST /reinspections"},
    {"method": "POST", "path": "/api/v1/scrubber/inspections", "summary": "Submit an inspection record (alias of /reinspections)"},
    {"method": "POST", "path": "/api/v1/scrubber/inspection", "summary": "Alias for POST /reinspections"},
    {"method": "GET", "path": "/api/v1/scrubber/inspections", "summary": "List latest effective inspections and safety quarantines"},
    {"method": "GET", "path": "/api/v1/scrubber/audit", "summary": "Append-only inspection and rollback audit trail"},
    {"method": "GET", "path": "/api/v1/scrubber/audit-log", "summary": "Alias for GET /audit"},
)


class ScrubberApiRouter:
    """Pure in-process HTTP route dispatcher testable without opening sockets."""

    def __init__(self, pipeline: ScrubberPickPipeline) -> None:
        self._pipeline = pipeline

    @property
    def pipeline(self) -> ScrubberPickPipeline:
        return self._pipeline

    def _parse_json_body(self, body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def dispatch(
        self, method: str, raw_path: str, body: bytes = b""
    ) -> tuple[int, dict[str, object]]:
        """Dispatch an HTTP request and return (status_code, json_payload)."""
        path = urlparse(raw_path).path
        verb = method.upper()

        if verb == "GET" and path == "/healthz":
            return (
                int(HTTPStatus.OK),
                {
                    "status": "ok",
                    "service": "rebreather_scrubber_pick",
                    "active_version": self._pipeline.wal.get_active_version(),
                },
            )

        if verb == "GET" and path == "/routes":
            return int(HTTPStatus.OK), {"routes": list(REGISTERED_ROUTES)}

        if verb == "GET" and path == "/api/v1/scrubber/ledger":
            return int(HTTPStatus.OK), self._pipeline.query_ledger()

        if verb == "GET" and path == "/api/v1/scrubber/inspections":
            return int(HTTPStatus.OK), self._pipeline.query_reinspection_state()

        if verb == "GET" and path in ("/api/v1/scrubber/audit", "/api/v1/scrubber/audit-log"):
            state = self._pipeline.query_reinspection_state()
            return int(HTTPStatus.OK), {"audit_events": state["audit_events"], "active_version": state["active_version"]}

        if verb == "POST" and path == "/api/v1/scrubber/rank":
            return self._handle_rank(body)

        if verb == "POST" and path in (
            "/api/v1/scrubber/reinspections",
            "/api/v1/scrubber/reinspection",
            "/api/v1/scrubber/reinspect",
            "/api/v1/scrubber/recheck",
            "/api/v1/scrubber/inspections",
            "/api/v1/scrubber/inspection",
        ):
            return self._handle_reinspection(body)

        if verb == "POST" and path == "/api/v1/scrubber/rollback":
            return self._handle_rollback(body)

        if verb == "POST" and path == "/api/v1/scrubber/parity":
            return self._handle_parity(body)

        return (
            int(HTTPStatus.NOT_FOUND),
            {"error": "not_found", "message": f"no route for {verb} {path}"},
        )

    def _handle_rank(self, body: bytes) -> tuple[int, dict[str, object]]:
        try:
            payload = self._parse_json_body(body)
            batch_key = str(payload.get("batch_key", "")).strip()
            if not batch_key:
                raise ValueError("batch_key is required")
            raw_candidates = payload.get("candidates")
            if not isinstance(raw_candidates, list) or not raw_candidates:
                raise ValueError("candidates must be a non-empty list")

            candidates = [
                CanisterLotIntakeService.from_payload_dict(item)
                for item in raw_candidates
            ]
            raw_feedback = payload.get("feedback", [])
            feedback = [
                FeedbackLabel(
                    canonical_key=str(item["canonical_key"]),
                    observed_margin_score=float(item["observed_margin_score"]),
                    sample_weight=float(item.get("sample_weight", 1.0)),
                )
                for item in raw_feedback
            ]
            expected_ver = (
                int(payload["expected_version"])
                if "expected_version" in payload and payload["expected_version"] is not None
                else None
            )
            mode = str(payload.get("mode", "sharded"))
            top_k = int(payload.get("top_k", 5))
            result = self._pipeline.submit_rank_batch(
                batch_key=batch_key,
                candidates=candidates,
                expected_version=expected_ver,
                mode=mode,
                top_k=top_k,
                feedback=feedback,
            )
            raw_inspections = payload.get("inspections")
            if isinstance(raw_inspections, list) and raw_inspections:
                inspection_results = []
                for item in raw_inspections:
                    inspection_results.append(
                        self._pipeline.submit_reinspection_payload(
                            item if isinstance(item, dict) else {"inspection": item}
                        )
                    )
                result["reinspections"] = inspection_results
            return int(HTTPStatus.OK), result
        except (
            OptimisticConcurrencyError,
            BatchKeyConflictError,
            StaleEpochError,
            StaleGateVersionError,
            ReinspectionKeyConflictError,
            StaleInspectionError,
        ) as exc:
            return int(HTTPStatus.CONFLICT), {"error": "conflict", "message": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "bad_request", "message": str(exc)}

    def _handle_reinspection(self, body: bytes) -> tuple[int, dict[str, object]]:
        try:
            payload = self._parse_json_body(body)
            result = self._pipeline.submit_reinspection_payload(payload)
            return int(HTTPStatus.OK), result
        except (ReinspectionKeyConflictError, StaleInspectionError, OptimisticConcurrencyError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": "conflict", "message": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "bad_request", "message": str(exc)}

    def _handle_rollback(self, body: bytes) -> tuple[int, dict[str, object]]:
        try:
            payload = self._parse_json_body(body)
            if "target_version" not in payload:
                raise ValueError("target_version is required")
            target = int(payload["target_version"])
            result = self._pipeline.rollback_version(target)
            return int(HTTPStatus.OK), result
        except (TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "bad_request", "message": str(exc)}

    def _handle_parity(self, body: bytes) -> tuple[int, dict[str, object]]:
        try:
            payload = self._parse_json_body(body)
            top_k = int(payload.get("top_k", 5))
            raw_candidates = payload.get("candidates")
            candidates = None
            if raw_candidates is not None:
                if not isinstance(raw_candidates, list) or not raw_candidates:
                    raise ValueError("candidates must be a non-empty list when supplied")
                candidates = [
                    CanisterLotIntakeService.from_payload_dict(item)
                    for item in raw_candidates
                ]
            report = self._pipeline.run_parity_audit(candidates=candidates, top_k=top_k)
            return int(HTTPStatus.OK), report.to_dict()
        except (KeyError, TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "bad_request", "message": str(exc)}


def create_server(
    host: str, port: int, pipeline: ScrubberPickPipeline
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given pipeline router."""
    router = ScrubberApiRouter(pipeline)

    class ScrubberHttpHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, object]) -> None:
            encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _read_body(self) -> bytes:
            length_hdr = self.headers.get("Content-Length", "0")
            length = max(0, int(length_hdr))
            return self.rfile.read(length) if length > 0 else b""

        def do_GET(self) -> None:  # noqa: N802
            status_code, payload = router.dispatch("GET", self.path, b"")
            self._send_json(status_code, payload)

        def do_POST(self) -> None:  # noqa: N802
            status_code, payload = router.dispatch("POST", self.path, self._read_body())
            self._send_json(status_code, payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), ScrubberHttpHandler)
    server.daemon_threads = True
    return server
