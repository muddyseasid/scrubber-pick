"""Tests for the supplementary-inspection (补检) subsystem.

Covers the scenario contract:
- latest inspection per canonical key wins; identical retries are idempotent;
- older out-of-order records cannot flip effective state back;
- damp / out-of-bounds canisters are excluded from board, lot weights and drift
  baseline and carry audit reasons;
- the system deterministically chooses immediate board amendment vs deferral;
- rollback restores board, weights and quarantine to the target version and a
  same supplementary-inspection retry adds no record/version;
- depth-offset / constant-mesh ranking stability and performance guards.
"""

from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from rebreather_scrubber_pick.canister_lot_intake import CanisterCandidate
from rebreather_scrubber_pick.cli import main as cli_main
from rebreather_scrubber_pick.dive_parity_bench import DiveParityBenchService
from rebreather_scrubber_pick.http_api import ScrubberApiRouter
from rebreather_scrubber_pick.pipeline import PipelineConfig, ScrubberPickPipeline
from rebreather_scrubber_pick.reinspection import (
    DECISION_AMEND,
    DECISION_DEFER,
    DECISION_STALE,
    DISPOSITION_DAMP,
    DISPOSITION_HEALTHY,
    DISPOSITION_OUT_OF_BOUNDS,
    InspectionKeyConflictError,
    InspectionRecord,
    ReinspectionPolicy,
    ReinspectionService,
    StaleInspectionError,
)


def make_candidates(count: int = 8, *, profile: str = "wakulla_deep_90m", seed: int = 0) -> list[CanisterCandidate]:
    rows: list[CanisterCandidate] = []
    for idx in range(count):
        rows.append(
            CanisterCandidate(
                dive_profile=profile if idx % 2 == 0 else "mexico_cenote_45m",
                canister_sku=f"SOFNOLIME_{797 + (idx % 2)}",
                lot_seq=2000 + seed + idx,
                mesh_grade=8.0 + (idx % 3) * 0.5,
                dwell_minutes=180.0 + idx * 7.5,
                water_temp_c=10.0 + (idx % 5) * 1.2,
                depth_m=55.0 + idx * 5.0,
                rmv_lpm=15.0 + (idx % 4) * 0.7,
                moisture_pct=15.0 + (idx % 3) * 0.4,
                inspected_epoch_s=1759990000 + idx,
            )
        )
    return rows


def payloads_from(candidates: list[CanisterCandidate]) -> list[dict[str, object]]:
    return [c.to_payload_dict() for c in candidates]


class TestInspectionContractsAndService(unittest.TestCase):
    def test_alias_parsing_and_deterministic_derived_key(self) -> None:
        record = InspectionRecord.from_payload(
            {
                "canonical_key": "p|s|7",
                "reinspection_key": "rk-1",
                "seq": 3,
                "inspection_epoch_s": 1760000100,
                "moisture": 19.2,
                "inspector": "qa-1",
                "reason_code": "moisture",
            }
        )
        self.assertEqual(record.inspection_key, "rk-1")
        self.assertEqual(record.inspection_seq, 3)
        self.assertEqual(record.inspected_epoch_s, 1760000100)
        self.assertAlmostEqual(record.moisture_pct, 19.2)
        self.assertEqual(record.operator, "qa-1")
        self.assertEqual(record.order_key(), (1, 3, 1760000100))

        derived_a = InspectionRecord(
            canonical_key="p|s|7", inspected_epoch_s=100, moisture_pct=16.0
        ).with_resolved_key()
        derived_b = InspectionRecord(
            canonical_key="p|s|7", inspected_epoch_s=100, moisture_pct=16.0
        ).with_resolved_key()
        self.assertTrue(derived_a.inspection_key.startswith("reinspect:p|s|7:"))
        self.assertEqual(derived_a.inspection_key, derived_b.inspection_key)
        changed = InspectionRecord(
            canonical_key="p|s|7", inspected_epoch_s=100, moisture_pct=17.0
        ).with_resolved_key()
        self.assertNotEqual(derived_a.payload_digest(), changed.payload_digest())

    def test_missing_identity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            InspectionRecord.from_payload({"moisture_pct": 16.0})

    def test_disposition_damp_oob_healthy_failed(self) -> None:
        svc = ReinspectionService(ReinspectionPolicy())
        damp = InspectionRecord(canonical_key="p|s|1", moisture_pct=20.8)
        disp, reason = svc.evaluate_disposition(damp)
        self.assertEqual(disp, DISPOSITION_DAMP)
        self.assertIn("damp_sorbent_moisture_20.80pct", reason)

        oob_depth = InspectionRecord(canonical_key="p|s|2", depth_m=300.0)
        disp, reason = svc.evaluate_disposition(oob_depth, base=None)
        # Without a base the other fields are absent; depth alone is out of bounds.
        self.assertEqual(disp, DISPOSITION_OUT_OF_BOUNDS)
        self.assertIn("out_of_bounds_depth_m", reason)

        healthy = InspectionRecord(canonical_key="p|s|3", moisture_pct=15.2, depth_m=80.0)
        self.assertEqual(svc.evaluate_disposition(healthy)[0], DISPOSITION_HEALTHY)

        failed = InspectionRecord(canonical_key="p|s|4", result="failed", reason="sensor_error")
        disp, reason = svc.evaluate_disposition(failed)
        self.assertEqual(disp, "inspection_failed")
        self.assertIn("sensor_error", reason)

        with self.assertRaises(ValueError):
            svc.evaluate_disposition(InspectionRecord(canonical_key="p|s|5", moisture_pct=float("nan")))

    def test_latest_wins_and_stale_record_does_not_flip(self) -> None:
        svc = ReinspectionService()
        newer = InspectionRecord(
            inspection_key="k-new", canonical_key="p|s|1", inspection_seq=2,
            inspected_epoch_s=200, moisture_pct=21.0,
        )
        rec_new = svc.submit(newer, version_epoch=2)
        self.assertTrue(rec_new.accepted)
        self.assertEqual(svc.disqualified_keys(), frozenset({"p|s|1"}))

        old = InspectionRecord(
            inspection_key="k-old", canonical_key="p|s|1", inspection_seq=1,
            inspected_epoch_s=100, moisture_pct=15.0,
        )
        rec_old = svc.submit(old, version_epoch=3)
        self.assertTrue(rec_old.stale)
        self.assertFalse(rec_old.accepted)
        # Effective latest stays the damp new record.
        self.assertEqual(svc.latest_record("p|s|1").moisture_pct, 21.0)
        self.assertEqual(svc.latest_state("p|s|1").disposition, DISPOSITION_DAMP)

        strict = ReinspectionService(ReinspectionPolicy(strict_out_of_order=True))
        strict.submit(newer)
        with self.assertRaises(StaleInspectionError):
            strict.submit(old)

    def test_idempotent_replay_and_key_conflict(self) -> None:
        svc = ReinspectionService()
        record = InspectionRecord(
            inspection_key="k1", canonical_key="p|s|1", inspection_seq=1, moisture_pct=20.0
        )
        first = svc.submit(record)
        replay = svc.submit(record)
        self.assertFalse(first.replayed)
        self.assertTrue(replay.replayed)
        self.assertEqual(len(svc.latest_records()), 1)

        conflicting = InspectionRecord(
            inspection_key="k1", canonical_key="p|s|1", inspection_seq=1, moisture_pct=19.0
        )
        with self.assertRaises(InspectionKeyConflictError):
            svc.submit(conflicting)

    def test_decision_rules_safety_forces_amend_over_defer_hint(self) -> None:
        svc = ReinspectionService()
        common = dict(canonical_key="p|s|1", previous_version=1, key_in_active_universe=True)

        safety_defer_hint = svc.decide_publication(
            DISPOSITION_DAMP, on_published_board=True, board_rank=1, publish_hint="defer", **common
        )
        self.assertEqual(safety_defer_hint.action, DECISION_AMEND)
        self.assertTrue(safety_defer_hint.safety_driven)
        self.assertIn("safety_override", safety_defer_hint.reason_code)

        healthy_auto = svc.decide_publication(DISPOSITION_HEALTHY, publish_hint="auto", **common)
        self.assertEqual(healthy_auto.action, DECISION_DEFER)

        healthy_forced = svc.decide_publication(DISPOSITION_HEALTHY, publish_hint="amend", **common)
        self.assertEqual(healthy_forced.action, DECISION_AMEND)

        safety_unknown = svc.decide_publication(
            DISPOSITION_OUT_OF_BOUNDS, key_in_active_universe=False, publish_hint="auto",
            canonical_key="p|s|9", previous_version=1,
        )
        self.assertEqual(safety_unknown.action, DECISION_DEFER)

    def test_overlay_applies_latest_readings_but_keeps_causal_epoch(self) -> None:
        svc = ReinspectionService()
        candidate = make_candidates(1)[0]
        self.assertEqual(candidate.inspected_epoch_s, 1759990000)
        svc.submit(
            InspectionRecord(
                inspection_key="k", canonical_key=candidate.canonical_key(),
                inspection_seq=1, moisture_pct=20.4, depth_m=91.0,
            )
        )
        overlaid = svc.overlay_candidates([candidate])
        self.assertEqual(len(overlaid), 1)
        self.assertIsNot(overlaid[0], candidate)
        self.assertAlmostEqual(overlaid[0].moisture_pct, 20.4)
        self.assertAlmostEqual(overlaid[0].depth_m, 91.0)
        # Causal inspection epoch and identity are preserved.
        self.assertEqual(overlaid[0].inspected_epoch_s, candidate.inspected_epoch_s)
        self.assertEqual(overlaid[0].canonical_key(), candidate.canonical_key())
        # No inspection state -> same objects back (zero hot-path overhead).
        plain = ReinspectionService().overlay_candidates([candidate])
        self.assertIs(plain[0], candidate)


class TestPipelineReinspectionNarrative(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = ScrubberPickPipeline(PipelineConfig(db_path=":memory:"))
        self.router = ScrubberApiRouter(self.pipeline)
        self.candidates = make_candidates(8)

    def tearDown(self) -> None:
        self.pipeline.close()

    def _rank_v1(self, *, top_k: int = 5, batch_key: str = "b1") -> dict[str, object]:
        return self.pipeline.submit_rank_batch(
            batch_key=batch_key,
            candidates=self.candidates,
            expected_version=0,
            mode="sharded",
            top_k=top_k,
        )

    def _damp_record(self, key: str, *, seq: int = 1, key_id: str = "k-damp", moisture: float = 20.6) -> InspectionRecord:
        return InspectionRecord(
            inspection_key=key_id,
            canonical_key=key,
            inspection_seq=seq,
            inspected_epoch_s=1760000100 + seq,
            moisture_pct=moisture,
            reason="supplementary_moisture_check",
            operator="field-qa",
        )

    def test_damp_reinspection_amends_board_weights_and_audit_reason(self) -> None:
        v1 = self._rank_v1()
        v1_keys = [row["canonical_key"] for row in v1["ranked"]]  # type: ignore[index]
        damp_key = v1_keys[0]

        result = self.pipeline.submit_reinspection(self._damp_record(damp_key), top_k=5)

        self.assertEqual(result["version_epoch"], 2)
        self.assertTrue(result["amended"])
        decision = result["publication_decision"]
        self.assertEqual(decision["action"], DECISION_AMEND)
        self.assertTrue(decision["safety_driven"])
        self.assertIn("damp_quarantined", decision["reason_code"])

        amended_keys = [row["canonical_key"] for row in result["ranked"]]  # type: ignore[index]
        self.assertNotIn(damp_key, amended_keys)
        # The previously second-ranked canister takes the top slot; the board is
        # perturbed deterministically and the perturbation is audited.
        self.assertEqual(amended_keys[0], v1_keys[1])
        perturbation = result["rank_perturbation"]
        self.assertIn(damp_key, perturbation["removed_from_top_k"])  # type: ignore[index]
        self.assertIn(damp_key, perturbation["excluded_canonical_keys"])  # type: ignore[index]

        # Lot weights / gate verdict over the active set never mention the damp key.
        lot_keys = [w["lot_key"] for w in result["gate"]["lot_weights"]]  # type: ignore[index]
        self.assertNotIn(damp_key, lot_keys)
        self.assertAlmostEqual(
            sum(w["normalized_weight"] for w in result["gate"]["lot_weights"] if not w["quarantined"]),  # type: ignore[index]
            1.0,
            places=9,
        )

        # Audit trail keeps the concrete reason.
        reasons = [event["reason"] for event in result["audit_events"]]  # type: ignore[index]
        self.assertTrue(any("damp_sorbent_moisture_20.60pct" in reason for reason in reasons))
        self.assertTrue(any("BOARD_AMENDED" in event["event_type"] for event in result["audit_events"]))  # type: ignore[index]

        state = self.pipeline.query_reinspection_state()
        self.assertEqual(state["quarantined_keys"], [damp_key])
        self.assertEqual(len(state["inspections"]), 1)
        self.assertGreaterEqual(len(state["audit_events"]), 2)

        ledger = self.pipeline.query_ledger()
        self.assertEqual(ledger["active_version"], 2)
        self.assertEqual(ledger["reinspection"]["quarantined_keys"], [damp_key])

    def test_same_reinspection_retry_is_idempotent_and_key_conflict_rejected(self) -> None:
        v1 = self._rank_v1()
        damp_key = v1["ranked"][0]["canonical_key"]  # type: ignore[index]
        record = self._damp_record(damp_key)

        first = self.pipeline.submit_reinspection(record, top_k=5)
        self.assertFalse(first["replayed"])
        rows_after_first = self.pipeline.wal.count_inspection_records()
        versions_after_first = len(self.pipeline.wal.list_versions())

        retry = self.pipeline.submit_reinspection(self._damp_record(damp_key), top_k=5)
        self.assertTrue(retry["replayed"])
        self.assertEqual(retry["version_epoch"], first["version_epoch"])
        self.assertEqual(self.pipeline.wal.count_inspection_records(), rows_after_first)
        self.assertEqual(len(self.pipeline.wal.list_versions()), versions_after_first)

        with self.assertRaises(InspectionKeyConflictError):
            self.pipeline.submit_reinspection(
                self._damp_record(damp_key, moisture=21.5), top_k=5
            )

    def test_old_out_of_order_record_arriving_late_cannot_flip_back(self) -> None:
        v1 = self._rank_v1()
        damp_key = v1["ranked"][0]["canonical_key"]  # type: ignore[index]
        self.pipeline.submit_reinspection(
            self._damp_record(damp_key, seq=2, key_id="k-new", moisture=20.6), top_k=5
        )
        active_version_before = self.pipeline.wal.get_active_version()

        old = self.pipeline.submit_reinspection(
            InspectionRecord(
                inspection_key="k-late-old", canonical_key=damp_key, inspection_seq=1,
                inspected_epoch_s=1759990001, moisture_pct=15.1,
                reason="late_old_reading",
            ),
            top_k=5,
        )
        self.assertEqual(old["publication_decision"]["action"], DECISION_STALE)
        self.assertTrue(old["stale"])
        # The newer damp reading and amendment survive.
        self.assertEqual(self.pipeline.reinspection.latest_record(damp_key).moisture_pct, 20.6)
        self.assertEqual(self.pipeline.reinspection.disqualified_keys(), frozenset({damp_key}))
        self.assertEqual(self.pipeline.wal.get_active_version(), active_version_before)
        amended = self.pipeline.wal.get_active_board()[1]
        self.assertNotIn(damp_key, [row["canonical_key"] for row in amended])

    def test_healthy_recheck_defers_and_next_rank_uses_latest_reading(self) -> None:
        v1 = self._rank_v1()
        key = v1["ranked"][0]["canonical_key"]  # type: ignore[index]
        self.pipeline.submit_reinspection(self._damp_record(key, seq=1, key_id="k-damp"), top_k=5)

        healthy = self.pipeline.submit_reinspection(
            InspectionRecord(
                inspection_key="k-healthy", canonical_key=key, inspection_seq=2,
                inspected_epoch_s=1760000200, moisture_pct=15.2, reason="dried_and_rechecked",
            ),
            top_k=5,
        )
        self.assertEqual(healthy["publication_decision"]["action"], DECISION_DEFER)
        self.assertTrue(healthy["deferred"])
        self.assertEqual(healthy["version_epoch"], 2)  # board version untouched
        self.assertEqual(self.pipeline.wal.get_active_version(), 2)
        self.assertEqual(self.pipeline.reinspection.disqualified_keys(), frozenset())
        # The published board still reflects the safety amendment until next version.
        self.assertNotIn(key, [row["canonical_key"] for row in healthy["ranked"]])  # type: ignore[index]

        # A normal next batch overlays the latest healthy reading and the canister
        # is eligible for the board again.
        next_batch = self.pipeline.submit_rank_batch(
            batch_key="b3", candidates=self.candidates, expected_version=2, mode="full", top_k=5
        )
        self.assertEqual(next_batch["version_epoch"], 3)
        self.assertIn(key, [row["canonical_key"] for row in next_batch["ranked"]])  # type: ignore[index]

    def test_out_of_bounds_inspection_forces_amend_with_reason(self) -> None:
        v1 = self._rank_v1()
        key = v1["ranked"][1]["canonical_key"]  # type: ignore[index]
        result = self.pipeline.submit_reinspection(
            InspectionRecord(
                inspection_key="k-oob", canonical_key=key, inspection_seq=1,
                inspected_epoch_s=1760000300, depth_m=300.0, reason="depth_exceeds_limit",
            ),
            top_k=5,
        )
        self.assertEqual(result["publication_decision"]["action"], DECISION_AMEND)
        self.assertEqual(result["publication_decision"]["disposition"], DISPOSITION_OUT_OF_BOUNDS)
        self.assertTrue(
            any("out_of_bounds_depth_m_300" in event["reason"] for event in result["audit_events"])
        )
        self.assertNotIn(key, [row["canonical_key"] for row in result["ranked"]])  # type: ignore[index]
        self.assertEqual(self.pipeline.query_reinspection_state()["quarantined_keys"], [key])

    def test_malformed_inspection_fails_and_same_key_can_retry_valid(self) -> None:
        v1 = self._rank_v1()
        key = v1["ranked"][0]["canonical_key"]  # type: ignore[index]

        with self.assertRaises(ValueError):
            self.pipeline.submit_reinspection(
                {"inspection_key": "k-retry", "canonical_key": key, "moisture_pct": float("nan")}
            )
        # No partial submission / record was persisted.
        self.assertIsNone(self.pipeline.wal.get_inspection_submission("k-retry"))

        ok = self.pipeline.submit_reinspection(
            {"inspection_key": "k-retry", "canonical_key": key, "inspection_seq": 1,
             "inspected_epoch_s": 1760000100, "moisture_pct": 16.1},
            publish="amend",
            top_k=5,
        )
        self.assertEqual(ok["publication_decision"]["action"], DECISION_AMEND)
        self.assertFalse(ok["replayed"])

    def test_rollback_restores_board_weights_quarantine_and_retry_adds_nothing(self) -> None:
        from rebreather_scrubber_pick.breakthrough_step import FeedbackLabel

        # Commit v1 with a proximal weight update so restored weights are observable.
        feedback = [
            FeedbackLabel(canonical_key=c.canonical_key(), observed_margin_score=0.81, sample_weight=1.0)
            for c in self.candidates[:4]
        ]
        v1 = self.pipeline.submit_rank_batch(
            batch_key="b1-feedback",
            candidates=self.candidates,
            expected_version=0,
            mode="sharded",
            top_k=5,
            feedback=feedback,
        )
        weights_v1 = dict(self.pipeline.step.current_weights.to_dict())
        damp_key = v1["ranked"][0]["canonical_key"]  # type: ignore[index]
        self.assertNotEqual(weights_v1["w_co2"], "0.520000000000")  # step moved the weights

        amend = self.pipeline.submit_reinspection(self._damp_record(damp_key), top_k=5)
        self.assertEqual(amend["version_epoch"], 2)
        self.assertEqual(sorted(self.pipeline.reinspection.disqualified_keys()), [damp_key])

        rb = self.pipeline.rollback_version(1)
        self.assertEqual(rb["target_version"], 1)
        self.assertEqual(rb["fenced_inspections"], 1)
        self.assertEqual(self.pipeline.wal.get_active_version(), 1)

        # Board returns to the v1 published ranking including the canister.
        board_keys = [row["canonical_key"] for row in self.pipeline.wal.get_active_board()[1]]
        self.assertIn(damp_key, board_keys)
        # Weights are the v1 snapshot (post-feedback), not the amendment-era view.
        restored_weights = self.pipeline.step.current_weights.to_dict()
        for field_name in ("w_co2", "w_wob", "w_thermal", "bias"):
            self.assertEqual(restored_weights[field_name], weights_v1[field_name])
        # Quarantine / latest-inspection view is back at v1.
        self.assertEqual(self.pipeline.reinspection.disqualified_keys(), frozenset())
        self.assertEqual(self.pipeline.query_reinspection_state()["quarantined_keys"], [])
        self.assertEqual(self.pipeline.gate.active_version, 1)
        self.assertTrue(all(ep <= 1 for ep, _ in self.pipeline.gate._baseline_history))

        # Retrying the same supplementary inspection after rollback is a replay and
        # creates neither a new inspection row nor a new ledger version.
        rows_before = self.pipeline.wal.count_inspection_records()
        versions_before = len(self.pipeline.wal.list_versions())
        retry = self.pipeline.submit_reinspection(self._damp_record(damp_key), top_k=5)
        self.assertTrue(retry["replayed"])
        self.assertEqual(self.pipeline.wal.count_inspection_records(), rows_before)
        self.assertEqual(len(self.pipeline.wal.list_versions()), versions_before)
        self.assertEqual(self.pipeline.wal.get_active_version(), 1)


class TestReinspectionHttpAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = ScrubberPickPipeline(PipelineConfig(db_path=":memory:"))
        self.router = ScrubberApiRouter(self.pipeline)
        self.candidates = make_candidates(8)

    def tearDown(self) -> None:
        self.pipeline.close()

    def _rank_body(self) -> bytes:
        return json.dumps(
            {"batch_key": "http-b1", "expected_version": 0, "mode": "sharded", "top_k": 4,
             "candidates": payloads_from(self.candidates)}
        ).encode("utf-8")

    def test_http_reinspection_aliases_replay_conflict_and_queries(self) -> None:
        code, ranked = self.router.dispatch("POST", "/api/v1/scrubber/rank", self._rank_body())
        self.assertEqual(code, 200)
        key = ranked["ranked"][0]["canonical_key"]

        body = json.dumps(
            {"inspection_key": "http-k1", "canonical_key": key, "inspection_seq": 1,
             "inspected_epoch_s": 1760000100, "moisture_pct": 20.9}
        ).encode("utf-8")
        for path in (
            "/api/v1/scrubber/reinspections",
            "/api/v1/scrubber/reinspection",
            "/api/v1/scrubber/reinspect",
            "/api/v1/scrubber/recheck",
            "/api/v1/scrubber/inspections",
            "/api/v1/scrubber/inspection",
        ):
            code, out = self.router.dispatch("POST", path, body)
            self.assertEqual(code, 200, path)
            self.assertEqual(out["publication_decision"]["action"], DECISION_AMEND, path)
            self.assertTrue(out.get("replayed") or path == "/api/v1/scrubber/reinspections")

        # The canonical first call created the submission; every alias retries it.
        code, replay = self.router.dispatch("POST", "/api/v1/scrubber/reinspections", body)
        self.assertEqual(code, 200)
        self.assertTrue(replay["replayed"])
        # Omitted top_k amends the same Top-K width (4) as the published board.
        self.assertEqual(len(replay["ranked"]), 4)  # type: ignore[arg-type]

        conflict = json.dumps(
            {"inspection_key": "http-k1", "canonical_key": key, "moisture_pct": 19.0}
        ).encode("utf-8")
        code, err = self.router.dispatch("POST", "/api/v1/scrubber/reinspections", conflict)
        self.assertEqual(code, 409)
        self.assertEqual(err["error"], "conflict")

        code, bad = self.router.dispatch("POST", "/api/v1/scrubber/reinspections", b"{not-json")
        self.assertEqual(code, 400)
        code, missing = self.router.dispatch(
            "POST", "/api/v1/scrubber/reinspections", json.dumps({"moisture_pct": 18}).encode()
        )
        self.assertEqual(code, 400)

        code, state = self.router.dispatch("GET", "/api/v1/scrubber/inspections")
        self.assertEqual(code, 200)
        self.assertEqual(state["quarantined_keys"], [key])
        code, audit = self.router.dispatch("GET", "/api/v1/scrubber/audit")
        self.assertEqual(code, 200)
        self.assertGreaterEqual(len(audit["audit_events"]), 2)
        code, audit_log = self.router.dispatch("GET", "/api/v1/scrubber/audit-log")
        self.assertEqual(code, 200)
        self.assertEqual(len(audit_log["audit_events"]), len(audit["audit_events"]))

        code, routes = self.router.dispatch("GET", "/routes")
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/v1/scrubber/reinspections", paths)
        self.assertIn("/api/v1/scrubber/audit", paths)

    def test_rank_endpoint_accepts_inline_inspections(self) -> None:
        body = json.loads(self._rank_body().decode("utf-8"))
        # First rank without inspections to learn the published top key.
        code, first = self.router.dispatch("POST", "/api/v1/scrubber/rank", json.dumps(body).encode())
        self.assertEqual(code, 200)
        key = first["ranked"][0]["canonical_key"]

        body["batch_key"] = "http-b2-with-recheck"
        body["expected_version"] = 1
        body["inspections"] = [
            {"inspection_key": "inline-k1", "canonical_key": key, "inspection_seq": 1,
             "inspected_epoch_s": 1760000100, "moisture_pct": 20.7}
        ]
        code, out = self.router.dispatch("POST", "/api/v1/scrubber/rank", json.dumps(body).encode())
        self.assertEqual(code, 200)
        self.assertEqual(len(out["reinspections"]), 1)
        self.assertEqual(out["reinspections"][0]["publication_decision"]["action"], DECISION_AMEND)

    def test_cli_demo_and_reinspect_command(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        demo = json.loads(buf.getvalue())
        self.assertTrue(demo["six_mode_parity_all_match"])
        self.assertEqual(demo["reinspection"]["decision"], DECISION_AMEND)
        self.assertTrue(demo["reinspection"]["damp_key_absent_from_amended_board"])
        self.assertTrue(any("damp_sorbent_moisture" in r for r in demo["reinspection"]["audit_reasons"]))

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli_main(
                ["reinspect", "--bootstrap", "--moisture", "20.7", "--seq", "1",
                 "--epoch", "1760000100", "--key", "cli-test-k", "--reason", "cli_check"]
            )
        self.assertEqual(rc2, 0)
        out = json.loads(buf2.getvalue())
        self.assertEqual(out["command"], "reinspect")
        self.assertEqual(out["publication_decision"]["action"], DECISION_AMEND)
        self.assertTrue(out["amended"])


class TestReinspectionPersistenceAndStability(unittest.TestCase):
    def test_file_db_reopens_with_latest_view_and_replays(self) -> None:
        tmpdir = tempfile.TemporaryDirectory()
        db_path = str(Path(tmpdir.name) / "reinspect.sqlite3")
        try:
            candidates = make_candidates(6)
            p1 = ScrubberPickPipeline(PipelineConfig(db_path=db_path))
            v1 = p1.submit_rank_batch(
                batch_key="file-b1", candidates=candidates, expected_version=0, top_k=3
            )
            key = v1["ranked"][0]["canonical_key"]  # type: ignore[index]
            record = InspectionRecord(
                inspection_key="file-k1", canonical_key=key, inspection_seq=1,
                inspected_epoch_s=1760000100, moisture_pct=21.1,
            )
            amended = p1.submit_reinspection(record, top_k=3)
            self.assertEqual(amended["version_epoch"], 2)
            p1.close()

            p2 = ScrubberPickPipeline(PipelineConfig(db_path=db_path))
            try:
                self.assertEqual(sorted(p2.reinspection.disqualified_keys()), [key])
                replay = p2.submit_reinspection(record, top_k=3)
                self.assertTrue(replay["replayed"])
                self.assertEqual(p2.wal.count_inspection_records(), 1)
            finally:
                p2.close()
        finally:
            tmpdir.cleanup()

    def _rank_keys_with_depth(self, depths: list[float], *, mesh: float = 8.0) -> tuple[list[str], str]:
        candidates = [
            CanisterCandidate(
                dive_profile="stable_profile", canister_sku="SKU_STABLE", lot_seq=100 + i,
                mesh_grade=mesh, dwell_minutes=180.0 + i * 40.0, water_temp_c=12.0,
                depth_m=depth_i, rmv_lpm=15.0, moisture_pct=15.5,
                inspected_epoch_s=1759990000 + i,
            )
            for i, depth_i in enumerate(depths)
        ]
        pipeline = ScrubberPickPipeline(PipelineConfig(db_path=":memory:"))
        try:
            result = pipeline.submit_rank_batch(
                batch_key=f"stable-{mesh}-{depths[0]}", candidates=candidates,
                expected_version=0, mode="sharded", top_k=4,
            )
            return [row["canonical_key"] for row in result["ranked"]], str(result["checksum_sha256"])  # type: ignore[index]
        finally:
            pipeline.close()

    def test_depth_offset_and_constant_mesh_keep_ranking_stable(self) -> None:
        depths_a = [30.0 + i * 6.0 for i in range(6)]
        depths_b = [depth + 60.0 for depth in depths_a]  # common depth datum offset, in bounds
        keys_a, checksum_a = self._rank_keys_with_depth(depths_a)
        keys_b, checksum_b = self._rank_keys_with_depth(depths_b)
        self.assertEqual(keys_a, keys_b)
        self.assertEqual(checksum_a, checksum_b)

        # A constant mesh grade across every canister only adds constant feature
        # offsets and must not change the order.
        keys_m8, chk_m8 = self._rank_keys_with_depth(depths_a, mesh=8.0)
        keys_m96, chk_m96 = self._rank_keys_with_depth(depths_a, mesh=96.0)
        self.assertEqual(keys_m8, keys_m96)
        self.assertEqual(chk_m8, chk_m96)

    def test_high_load_benchmark_stays_within_generous_original_bounds(self) -> None:
        report = DiveParityBenchService().run_benchmark(items=600, batches=12)
        self.assertEqual(report.items, 600)
        # Observed original baseline is ~6-7 ms p95 and ~160 KiB peak; the ceilings
        # below only guard against algorithmic regressions, not machine noise.
        self.assertLess(report.p95_batch_ms, 250.0)
        self.assertLess(report.peak_memory_kib, 20_000.0)
        self.assertGreater(report.throughput_items_per_sec, 1_000.0)
        self.assertLess(report.bytes_per_item, 5_000.0)

    def test_pipeline_high_load_with_reinspections_is_linear_and_fast(self) -> None:
        pipeline = ScrubberPickPipeline(PipelineConfig(db_path=":memory:"))
        try:
            started = time.perf_counter()
            for batch_idx in range(6):
                candidates = make_candidates(90, seed=batch_idx * 100)
                v = pipeline.submit_rank_batch(
                    batch_key=f"load-b{batch_idx}", candidates=candidates,
                    expected_version=None, mode="sharded", top_k=5,
                )
                if batch_idx % 2 == 0:
                    key = v["ranked"][0]["canonical_key"]  # type: ignore[index]
                    pipeline.submit_reinspection(
                        InspectionRecord(
                            inspection_key=f"load-k{batch_idx}", canonical_key=key,
                            inspection_seq=1, inspected_epoch_s=1760000100 + batch_idx,
                            moisture_pct=20.3,
                        ),
                        top_k=5,
                    )
            elapsed = time.perf_counter() - started
            self.assertLess(elapsed, 10.0)
            self.assertGreater(pipeline.wal.count_audit_events(), 0)
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
