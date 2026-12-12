"""Unit tests for scrubber_wal_db SQLite WAL ledger, concurrency, idempotency, and rollback."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rebreather_scrubber_pick.dive_shard_fold.contracts import FoldWeights
from rebreather_scrubber_pick.scrubber_wal_db import (
    BatchKeyConflictError,
    CommitRequest,
    OptimisticConcurrencyError,
    ScrubberWalDbService,
)


def _req(
    batch_key: str,
    expected_version: int,
    *,
    digest: str = "digest-a",
    weights_co2: str = "0.52",
) -> CommitRequest:
    weights = FoldWeights(w_co2=weights_co2, version_epoch=expected_version + 1)
    return CommitRequest(
        batch_key=batch_key,
        expected_version=expected_version,
        mode="sharded",
        top_k_json=json.dumps([{"rank": 1, "canonical_key": "p|s|1"}]),
        checksum_sha256="chk-" + batch_key,
        weights_json=json.dumps(weights.to_dict(), sort_keys=True),
        gate_status="PASS",
        item_count=10,
        payload_digest=digest,
    )


class TestScrubberWalDb(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmpdir.name) / "scrubber_test.sqlite3")
        self.db = ScrubberWalDbService(self.db_path)

    def tearDown(self) -> None:
        self.db.close()
        self._tmpdir.cleanup()

    def test_wal_journal_mode_enabled_on_file_db(self) -> None:
        self.assertEqual(self.db.get_journal_mode(), "wal")
        self.assertEqual(self.db.get_active_version(), 0)

    def test_idempotent_replay_and_payload_conflict_rejection(self) -> None:
        req = _req("batch-100", 0, digest="sha-identical")
        first = self.db.commit_batch(req)
        self.assertFalse(first.replayed)
        self.assertEqual(first.version_epoch, 1)

        replay = self.db.commit_batch(req)
        self.assertTrue(replay.replayed)
        self.assertEqual(replay.version_epoch, 1)
        self.assertEqual(self.db.get_active_version(), 1)

        with self.assertRaises(BatchKeyConflictError):
            self.db.commit_batch(_req("batch-100", 1, digest="sha-different"))

    def test_optimistic_concurrency_version_conflict(self) -> None:
        self.db.commit_batch(_req("batch-1", 0, digest="d1"))
        with self.assertRaises(OptimisticConcurrencyError):
            self.db.commit_batch(_req("batch-2", 0, digest="d2"))
        ok = self.db.commit_batch(_req("batch-2", 1, digest="d2"))
        self.assertEqual(ok.version_epoch, 2)

    def test_retraction_and_version_rollback_cleanup(self) -> None:
        self.db.commit_batch(_req("b1", 0, digest="d1", weights_co2="0.55"))
        self.db.retract_canister("wakulla|SKU|1", "damp_lot", expected_version=1)
        self.db.commit_batch(_req("b2", 1, digest="d2", weights_co2="0.61"))
        self.db.retract_canister("wakulla|SKU|2", "late_recall", expected_version=2)

        rb = self.db.rollback_to_version(1)
        self.assertEqual(rb.from_version, 2)
        self.assertEqual(rb.target_version, 1)
        self.assertEqual(rb.reverted_versions, 1)
        self.assertEqual(rb.cleared_retractions, 1)
        self.assertEqual(self.db.get_active_version(), 1)
        restored = FoldWeights.from_dict(json.loads(rb.restored_weights_json))
        self.assertEqual(restored.w_co2, "0.55")
        remaining = [r.canonical_key for r in self.db.list_active_retractions()]
        self.assertEqual(remaining, ["wakulla|SKU|1"])

    def test_retraction_rejects_stale_expected_version(self) -> None:
        self.db.commit_batch(_req("b1", 0, digest="d1"))
        with self.assertRaises(OptimisticConcurrencyError):
            self.db.retract_canister("wakulla|SKU|9", "stale", expected_version=0)

    def test_invalid_rollback_target_and_recommit_after_rollback(self) -> None:
        self.db.commit_batch(_req("b1", 0, digest="d1"))
        with self.assertRaises(ValueError):
            self.db.rollback_to_version(5)
        with self.assertRaises(ValueError):
            self.db.rollback_to_version(-1)

        self.db.rollback_to_version(0)
        recommit = self.db.commit_batch(_req("b1-reborn", 0, digest="d-reborn"))
        self.assertEqual(recommit.version_epoch, 1)
        self.assertEqual(self.db.get_active_version(), 1)


if __name__ == "__main__":
    unittest.main()
