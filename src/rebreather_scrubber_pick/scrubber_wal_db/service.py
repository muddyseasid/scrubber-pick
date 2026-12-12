"""SQLite WAL ledger with BEGIN IMMEDIATE optimistic concurrency, retraction, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from ..dive_shard_fold.contracts import FoldWeights
from .contracts import (
    BatchKeyConflictError,
    CommitReceipt,
    CommitRequest,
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
                cur.execute("UPDATE ledger_meta SET meta_val = ? WHERE meta_key = 'active_version'", (str(target_version),))
                cur.execute("COMMIT")
                return RollbackReceipt(
                    active_ver, target_version, int(reverted), int(cleared), str(target_row["weights_json"]), "ROLLED_BACK"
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
