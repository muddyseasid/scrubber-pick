"""SQLite WAL ledger with BEGIN IMMEDIATE optimistic concurrency, retraction, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from ..dive_shard_fold.contracts import FoldWeights
from .contracts import (
    AuditEventRow,
    BatchKeyConflictError,
    CommitReceipt,
    CommitRequest,
    InspectionRecordRow,
    InspectionSubmissionRow,
    OptimisticConcurrencyError,
    RetractionRecord,
    RollbackReceipt,
    VersionRecord,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS ledger_meta (meta_key TEXT PRIMARY KEY, meta_val TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS scrubber_versions (
        version_epoch INTEGER PRIMARY KEY, batch_key TEXT NOT NULL UNIQUE, mode TEXT NOT NULL,
        checksum_sha256 TEXT NOT NULL, weights_json TEXT NOT NULL, gate_status TEXT NOT NULL,
        item_count INTEGER NOT NULL, status TEXT NOT NULL, created_epoch_s INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS canister_rank_commits (
        commit_id INTEGER PRIMARY KEY AUTOINCREMENT, version_epoch INTEGER NOT NULL,
        batch_key TEXT NOT NULL UNIQUE, payload_digest TEXT NOT NULL, top_k_json TEXT NOT NULL,
        checksum_sha256 TEXT NOT NULL, created_epoch_s INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS retracted_canisters (
        canonical_key TEXT PRIMARY KEY, reason TEXT NOT NULL,
        retracted_at_version INTEGER NOT NULL, created_epoch_s INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS rank_batch_payloads (
        batch_key TEXT PRIMARY KEY, version_epoch INTEGER NOT NULL,
        payload_json TEXT NOT NULL, created_epoch_s INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS inspection_records (
        inspection_key TEXT PRIMARY KEY, canonical_key TEXT NOT NULL,
        order_kind INTEGER NOT NULL, order_seq INTEGER NOT NULL,
        inspected_epoch_s INTEGER NOT NULL, payload_json TEXT NOT NULL,
        disposition TEXT NOT NULL, reason TEXT NOT NULL, applied_version INTEGER NOT NULL,
        status TEXT NOT NULL, payload_digest TEXT NOT NULL, created_epoch_s INTEGER NOT NULL)""",
    """CREATE INDEX IF NOT EXISTS idx_inspection_records_key_order
        ON inspection_records (canonical_key, order_kind, order_seq)""",
    """CREATE TABLE IF NOT EXISTS inspection_audit (
        audit_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL,
        canonical_key TEXT NOT NULL DEFAULT '', inspection_key TEXT NOT NULL DEFAULT '',
        version_epoch INTEGER NOT NULL DEFAULT 0, reason TEXT NOT NULL DEFAULT '',
        detail_json TEXT NOT NULL DEFAULT '{}', created_epoch_s INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS inspection_submissions (
        inspection_key TEXT PRIMARY KEY, payload_digest TEXT NOT NULL,
        canonical_key TEXT NOT NULL, receipt_json TEXT NOT NULL,
        created_version INTEGER NOT NULL, created_epoch_s INTEGER NOT NULL)""",
)


class ScrubberWalDbService:
    """Persists versioned canister rankings and retractions in SQLite WAL mode."""

    def __init__(self, db_path: str = ":memory:", initial_weights: FoldWeights | None = None) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._initial_weights_json = json.dumps((initial_weights or FoldWeights()).to_dict(), sort_keys=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("BEGIN IMMEDIATE")
            try:
                for stmt in SCHEMA_SQL:
                    cur.execute(stmt)
                cur.execute(
                    "INSERT OR IGNORE INTO ledger_meta (meta_key, meta_val) VALUES ('active_version', '0')"
                )
                cur.execute(
                    "INSERT OR IGNORE INTO scrubber_versions VALUES (0,'__genesis__','genesis','',?,'PASS',0,'COMMITTED',?)",
                    (self._initial_weights_json, int(time.time())),
                )
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else ""

    def get_active_version(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT meta_val FROM ledger_meta WHERE meta_key = 'active_version'"
            ).fetchone()
            return int(row["meta_val"]) if row else 0

    def commit_batch(self, request: CommitRequest) -> CommitReceipt:
        """Commit ranked batch with idempotency, conflict detection, and optimistic versioning."""
        if not request.batch_key.strip():
            raise ValueError("batch_key must be non-empty")

        now_s = int(time.time())
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                existing = cur.execute(
                    "SELECT c.version_epoch, c.payload_digest, c.checksum_sha256, v.gate_status, v.item_count "
                    "FROM canister_rank_commits c JOIN scrubber_versions v ON v.version_epoch = c.version_epoch "
                    "WHERE c.batch_key = ?",
                    (request.batch_key,),
                ).fetchone()
                if existing is not None:
                    if existing["payload_digest"] == request.payload_digest:
                        cur.execute("COMMIT")
                        return CommitReceipt(
                            int(existing["version_epoch"]),
                            request.batch_key,
                            True,
                            str(existing["checksum_sha256"]),
                            str(existing["gate_status"]),
                            int(existing["item_count"]),
                        )
                    cur.execute("ROLLBACK")
                    raise BatchKeyConflictError(
                        f"batch_key '{request.batch_key}' already committed with different payload"
                    )

                active_ver = int(
                    cur.execute("SELECT meta_val FROM ledger_meta WHERE meta_key = 'active_version'").fetchone()["meta_val"]
                )
                if request.expected_version != active_ver:
                    cur.execute("ROLLBACK")
                    raise OptimisticConcurrencyError(
                        f"expected version {request.expected_version} != active version {active_ver}"
                    )

                next_ver = active_ver + 1
                cur.execute("DELETE FROM canister_rank_commits WHERE version_epoch >= ?", (next_ver,))
                cur.execute("DELETE FROM scrubber_versions WHERE version_epoch >= ?", (next_ver,))
                cur.execute(
                    "INSERT INTO scrubber_versions VALUES (?,?,?,?,?,?,?,'COMMITTED',?)",
                    (
                        next_ver, request.batch_key, request.mode, request.checksum_sha256,
                        request.weights_json, request.gate_status, request.item_count, now_s,
                    ),
                )
                cur.execute(
                    "INSERT INTO canister_rank_commits (version_epoch,batch_key,payload_digest,top_k_json,checksum_sha256,created_epoch_s) "
                    "VALUES (?,?,?,?,?,?)",
                    (next_ver, request.batch_key, request.payload_digest, request.top_k_json, request.checksum_sha256, now_s),
                )
                if request.candidate_payload_json:
                    cur.execute(
                        "INSERT INTO rank_batch_payloads (batch_key,version_epoch,payload_json,created_epoch_s) "
                        "VALUES (?,?,?,?) ON CONFLICT(batch_key) DO UPDATE SET "
                        "version_epoch=excluded.version_epoch, payload_json=excluded.payload_json, "
                        "created_epoch_s=excluded.created_epoch_s",
                        (request.batch_key, next_ver, request.candidate_payload_json, now_s),
                    )
                cur.execute("UPDATE ledger_meta SET meta_val = ? WHERE meta_key = 'active_version'", (str(next_ver),))
                cur.execute("COMMIT")
                return CommitReceipt(
                    next_ver, request.batch_key, False, request.checksum_sha256, request.gate_status, request.item_count
                )
            except (BatchKeyConflictError, OptimisticConcurrencyError):
                raise
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def retract_canister(self, canonical_key: str, reason: str, expected_version: int) -> RetractionRecord:
        """Persist a late canister retraction fenced by optimistic version check."""
        now_s = int(time.time())
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                active_ver = int(
                    cur.execute("SELECT meta_val FROM ledger_meta WHERE meta_key = 'active_version'").fetchone()["meta_val"]
                )
                if expected_version != active_ver:
                    cur.execute("ROLLBACK")
                    raise OptimisticConcurrencyError(
                        f"retraction expected version {expected_version} != active {active_ver}"
                    )
                cur.execute(
                    "INSERT OR REPLACE INTO retracted_canisters VALUES (?,?,?,?)",
                    (canonical_key, reason, active_ver, now_s),
                )
                cur.execute("COMMIT")
                return RetractionRecord(canonical_key, reason, active_ver, now_s)
            except OptimisticConcurrencyError:
                raise
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def rollback_to_version(self, target_version: int) -> RollbackReceipt:
        """Atomically roll back ledger versions and retractions strictly newer than target_version."""
        now_s = int(time.time())
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                active_ver = int(
                    cur.execute("SELECT meta_val FROM ledger_meta WHERE meta_key = 'active_version'").fetchone()["meta_val"]
                )
                if target_version < 0 or target_version > active_ver:
                    cur.execute("ROLLBACK")
                    raise ValueError(f"target_version {target_version} out of range [0, {active_ver}]")

                target_row = cur.execute(
                    "SELECT weights_json FROM scrubber_versions WHERE version_epoch = ?",
                    (target_version,),
                ).fetchone()
                if target_row is None:
                    cur.execute("ROLLBACK")
                    raise ValueError(f"target_version {target_version} not found in ledger")

                reverted = cur.execute(
                    "UPDATE scrubber_versions SET status = 'ROLLED_BACK' WHERE version_epoch > ? AND status = 'COMMITTED'",
                    (target_version,),
                ).rowcount
                cleared = cur.execute(
                    "DELETE FROM retracted_canisters WHERE retracted_at_version > ?",
                    (target_version,),
                ).rowcount
                fenced_inspections = cur.execute(
                    "UPDATE inspection_records SET status = 'ROLLED_BACK' "
                    "WHERE applied_version > ? AND status = 'APPLIED'",
                    (target_version,),
                ).rowcount
                cur.execute(
                    "INSERT INTO inspection_audit (event_type,canonical_key,inspection_key,version_epoch,reason,detail_json,created_epoch_s) "
                    "VALUES ('ROLLBACK','','',?,?,?,?)",
                    (
                        target_version,
                        f"rollback_to_version_{target_version}_from_{active_ver}",
                        json.dumps(
                            {
                                "from_version": active_ver,
                                "target_version": target_version,
                                "reverted_versions": int(reverted),
                                "cleared_retractions": int(cleared),
                                "fenced_inspections": int(fenced_inspections),
                            },
                            sort_keys=True,
                        ),
                        now_s,
                    ),
                )
                cur.execute("UPDATE ledger_meta SET meta_val = ? WHERE meta_key = 'active_version'", (str(target_version),))
                cur.execute("COMMIT")
                return RollbackReceipt(
                    active_ver, target_version, int(reverted), int(cleared), str(target_row["weights_json"]),
                    "ROLLED_BACK", int(fenced_inspections),
                )
            except ValueError:
                raise
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def list_versions(self) -> list[VersionRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT version_epoch,batch_key,mode,checksum_sha256,weights_json,gate_status,item_count,status,created_epoch_s "
                "FROM scrubber_versions ORDER BY version_epoch ASC"
            ).fetchall()
            return [
                VersionRecord(
                    int(r["version_epoch"]), str(r["batch_key"]), str(r["mode"]), str(r["checksum_sha256"]),
                    str(r["weights_json"]), str(r["gate_status"]), int(r["item_count"]), str(r["status"]), int(r["created_epoch_s"]),
                )
                for r in rows
            ]

    def list_active_retractions(self) -> list[RetractionRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT canonical_key,reason,retracted_at_version,created_epoch_s FROM retracted_canisters ORDER BY canonical_key ASC"
            ).fetchall()
            return [
                RetractionRecord(str(r["canonical_key"]), str(r["reason"]), int(r["retracted_at_version"]), int(r["created_epoch_s"]))
                for r in rows
            ]

    # ------------------------------------------------------------------
    # Rank batch payloads (full candidate snapshot for amendment reruns)
    # ------------------------------------------------------------------

    def save_rank_batch_payload(
        self, batch_key: str, version_epoch: int, payload_json: str, *, now_s: int | None = None
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO rank_batch_payloads (batch_key,version_epoch,payload_json,created_epoch_s) "
                "VALUES (?,?,?,?) ON CONFLICT(batch_key) DO UPDATE SET version_epoch=excluded.version_epoch, "
                "payload_json=excluded.payload_json, created_epoch_s=excluded.created_epoch_s",
                (batch_key, version_epoch, payload_json, int(time.time() if now_s is None else now_s)),
            )

    def get_rank_batch_payload(self, batch_key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM rank_batch_payloads WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            return str(row["payload_json"]) if row else None

    def get_active_rank_payload(self) -> tuple[int, str, str] | None:
        """Return ``(active_version, batch_key, candidate_payload_json)`` for the active version."""
        with self._lock:
            row = self._conn.execute(
                "SELECT v.version_epoch AS ver, v.batch_key AS batch_key, p.payload_json AS payload_json "
                "FROM ledger_meta m JOIN scrubber_versions v ON v.version_epoch = CAST(m.meta_val AS INTEGER) "
                "LEFT JOIN rank_batch_payloads p ON p.batch_key = v.batch_key "
                "WHERE m.meta_key = 'active_version'"
            ).fetchone()
            if row is None or row["payload_json"] is None:
                return None
            return int(row["ver"]), str(row["batch_key"]), str(row["payload_json"])

    def get_active_board(self) -> tuple[int, list[dict[str, object]], str] | None:
        """Return ``(active_version, published Top-K rows, active checksum)``."""
        with self._lock:
            row = self._conn.execute(
                "SELECT v.version_epoch AS ver, c.top_k_json AS top_k_json, v.checksum_sha256 AS checksum "
                "FROM ledger_meta m JOIN scrubber_versions v ON v.version_epoch = CAST(m.meta_val AS INTEGER) "
                "LEFT JOIN canister_rank_commits c ON c.version_epoch = v.version_epoch "
                "WHERE m.meta_key = 'active_version'"
            ).fetchone()
            if row is None:
                return None
            top_k: list[dict[str, object]] = []
            if row["top_k_json"]:
                parsed = json.loads(str(row["top_k_json"]))
                if isinstance(parsed, list):
                    top_k = [item for item in parsed if isinstance(item, dict)]
            return int(row["ver"]), top_k, str(row["checksum"] or "")

    # ------------------------------------------------------------------
    # Supplementary inspection records, audit trail, and submission log
    # ------------------------------------------------------------------

    def insert_inspection_record(
        self,
        *,
        inspection_key: str,
        canonical_key: str,
        order_kind: int,
        order_seq: int,
        inspected_epoch_s: int,
        payload_json: str,
        disposition: str,
        reason: str,
        applied_version: int,
        status: str,
        payload_digest: str,
        now_s: int | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO inspection_records "
                "(inspection_key,canonical_key,order_kind,order_seq,inspected_epoch_s,payload_json,"
                "disposition,reason,applied_version,status,payload_digest,created_epoch_s) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    inspection_key, canonical_key, int(order_kind), int(order_seq), int(inspected_epoch_s),
                    payload_json, disposition, reason, int(applied_version), status, payload_digest,
                    int(time.time() if now_s is None else now_s),
                ),
            )

    def insert_audit_event(
        self,
        *,
        event_type: str,
        canonical_key: str = "",
        inspection_key: str = "",
        version_epoch: int = 0,
        reason: str = "",
        detail: dict[str, object] | None = None,
        now_s: int | None = None,
    ) -> int:
        detail_json = json.dumps(detail or {}, sort_keys=True, separators=(",", ":"))
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO inspection_audit "
                "(event_type,canonical_key,inspection_key,version_epoch,reason,detail_json,created_epoch_s) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    event_type, canonical_key, inspection_key, int(version_epoch), reason, detail_json,
                    int(time.time() if now_s is None else now_s),
                ),
            )
            return int(cur.lastrowid or 0)

    def get_inspection_submission(self, inspection_key: str) -> InspectionSubmissionRow | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT inspection_key,payload_digest,canonical_key,receipt_json,created_version,created_epoch_s "
                "FROM inspection_submissions WHERE inspection_key = ?",
                (inspection_key,),
            ).fetchone()
            if row is None:
                return None
            return InspectionSubmissionRow(
                str(row["inspection_key"]), str(row["payload_digest"]), str(row["canonical_key"]),
                str(row["receipt_json"]), int(row["created_version"]), int(row["created_epoch_s"]),
            )

    def insert_inspection_submission(
        self,
        *,
        inspection_key: str,
        payload_digest: str,
        canonical_key: str,
        receipt_json: str,
        created_version: int,
        now_s: int | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO inspection_submissions "
                "(inspection_key,payload_digest,canonical_key,receipt_json,created_version,created_epoch_s) "
                "VALUES (?,?,?,?,?,?)",
                (
                    inspection_key, payload_digest, canonical_key, receipt_json, int(created_version),
                    int(time.time() if now_s is None else now_s),
                ),
            )

    def list_inspection_records(self, *, status: str | None = None) -> list[InspectionRecordRow]:
        sql = (
            "SELECT inspection_key,canonical_key,order_kind,order_seq,inspected_epoch_s,payload_json,"
            "disposition,reason,applied_version,status,payload_digest,created_epoch_s "
            "FROM inspection_records"
        )
        params: tuple[object, ...] = ()
        if status is not None:
            sql += " WHERE status = ?"
            params = (status,)
        sql += " ORDER BY created_epoch_s ASC, inspection_key ASC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_inspection_record(r) for r in rows]

    @staticmethod
    def _row_to_inspection_record(r: sqlite3.Row) -> InspectionRecordRow:
        return InspectionRecordRow(
            str(r["inspection_key"]), str(r["canonical_key"]), int(r["order_kind"]), int(r["order_seq"]),
            int(r["inspected_epoch_s"]), str(r["payload_json"]), str(r["disposition"]), str(r["reason"]),
            int(r["applied_version"]), str(r["status"]), str(r["payload_digest"]), int(r["created_epoch_s"]),
        )

    def list_latest_effective_inspections(self) -> list[InspectionRecordRow]:
        """Newest APPLIED inspection row per canonical key (version-fenced by rollback status)."""
        records = self.list_inspection_records(status="APPLIED")
        chosen: dict[str, InspectionRecordRow] = {}
        for row in records:
            current = chosen.get(row.canonical_key)
            order = (row.order_kind, row.order_seq, row.inspected_epoch_s)
            current_order = (
                (current.order_kind, current.order_seq, current.inspected_epoch_s) if current is not None else None
            )
            if current is None or order > current_order:  # type: ignore[operator]
                chosen[row.canonical_key] = row
        return [chosen[key] for key in sorted(chosen)]

    def list_audit_events(self, *, limit: int | None = None) -> list[AuditEventRow]:
        sql = (
            "SELECT audit_id,event_type,canonical_key,inspection_key,version_epoch,reason,detail_json,created_epoch_s "
            "FROM inspection_audit ORDER BY audit_id ASC"
        )
        params: tuple[object, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (int(limit),)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [
                AuditEventRow(
                    int(r["audit_id"]), str(r["event_type"]), str(r["canonical_key"]), str(r["inspection_key"]),
                    int(r["version_epoch"]), str(r["reason"]), str(r["detail_json"]), int(r["created_epoch_s"]),
                )
                for r in rows
            ]

    def count_inspection_records(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) AS c FROM inspection_records").fetchone()["c"])

    def count_audit_events(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) AS c FROM inspection_audit").fetchone()["c"])
