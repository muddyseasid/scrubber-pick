"""Contracts for supplementary inspection (补检) latest-wins registry and publication decision.

A supplementary inspection re-measures an already published canister identity
``(dive_profile, canister_sku, lot_seq)``.  The registry recognises only the
newest valid inspection per canonical key (monotonic order token); identical
submissions are idempotent replays and older records arriving late can never
flip the effective state backwards.  Damp or out-of-bounds latest readings are
safety exclusions that force an immediate board amendment; purely healthy
reading corrections are deferred to the next published version.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

from ..canister_lot_intake.contracts import canonical_key_str

# --- Disposition codes -------------------------------------------------------

DISPOSITION_HEALTHY = "healthy"
DISPOSITION_DAMP = "damp_quarantined"
DISPOSITION_OUT_OF_BOUNDS = "out_of_bounds"
DISPOSITION_FAILED = "inspection_failed"
DISPOSITION_SUPERSEDED = "superseded"

SAFETY_DISPOSITIONS = frozenset({DISPOSITION_DAMP, DISPOSITION_OUT_OF_BOUNDS})

# --- Publication decision codes ---------------------------------------------

DECISION_AMEND = "amend_now"            # 立即改榜：安全排除必须马上从正式榜移除
DECISION_DEFER = "defer_next_version"   # 留到下一版：读数更新只登记，下一版生效
DECISION_REPLAY = "replayed"            # 同一补检重试：幂等回放，不新增
DECISION_STALE = "stale_rejected"      # 旧记录乱序晚到：拒绝翻回
DECISION_FAILED = "failed_recorded"    # 检验本身失败：只留审计，不覆盖最新有效检验

PUBLISH_AUTO = "auto"
PUBLISH_AMEND = "amend"
PUBLISH_DEFER = "defer"


class ReinspectionError(RuntimeError):
    """Base class for supplementary-inspection domain errors."""


class StaleInspectionError(ReinspectionError):
    """Raised in strict mode when an older inspection arrives after a newer one."""


class InspectionKeyConflictError(ReinspectionError):
    """Raised when an inspection key is reused with a different payload digest."""


class InvalidInspectionError(ValueError):
    """Raised when an inspection record fails identity or finite-value validation."""


@dataclass(frozen=True)
class ReinspectionPolicy:
    """Thresholds and publication policy for supplementary inspections."""

    damp_moisture_pct: float = 18.5
    max_moisture_pct: float = 100.0
    min_depth_m: float = 5.0
    max_depth_m: float = 220.0
    min_temp_c: float = 1.0
    max_temp_c: float = 34.0
    min_mesh_grade: float = 0.0
    min_dwell_minutes: float = 0.0
    min_rmv_lpm: float = 0.0
    auto_amend_safety: bool = True
    strict_out_of_order: bool = False

    def __post_init__(self) -> None:
        if self.damp_moisture_pct <= 0.0 or self.damp_moisture_pct > 100.0:
            raise ValueError("damp_moisture_pct must be within (0, 100]")
        if self.max_moisture_pct < self.damp_moisture_pct:
            raise ValueError("max_moisture_pct cannot be below damp_moisture_pct")
        if self.min_depth_m > self.max_depth_m:
            raise ValueError("min_depth_m cannot exceed max_depth_m")
        if self.min_temp_c > self.max_temp_c:
            raise ValueError("min_temp_c cannot exceed max_temp_c")
        for name in ("min_mesh_grade", "min_dwell_minutes", "min_rmv_lpm"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be >= 0")

    def bounds(self) -> dict[str, tuple[float, float]]:
        """Physical accepted ranges for inspection-supplied readings."""
        return {
            "depth_m": (self.min_depth_m, self.max_depth_m),
            "water_temp_c": (self.min_temp_c, self.max_temp_c),
            "moisture_pct": (0.0, self.max_moisture_pct),
            "mesh_grade": (self.min_mesh_grade, float("inf")),
            "dwell_minutes": (self.min_dwell_minutes, float("inf")),
            "rmv_lpm": (self.min_rmv_lpm, float("inf")),
        }


@dataclass(frozen=True)
class InspectionRecord:
    """One supplementary inspection event for a single canonical canister identity."""

    canonical_key: str = ""
    inspection_key: str = ""
    dive_profile: str = ""
    canister_sku: str = ""
    lot_seq: int = 0
    inspection_seq: int | None = None
    inspected_epoch_s: int = 0
    moisture_pct: float | None = None
    mesh_grade: float | None = None
    dwell_minutes: float | None = None
    water_temp_c: float | None = None
    depth_m: float | None = None
    rmv_lpm: float | None = None
    result: str = "completed"
    passed: bool | None = None
    reason: str = ""
    operator: str = ""
    note: str = ""

    _NUMERIC_FIELDS: tuple[str, ...] = (
        "moisture_pct",
        "mesh_grade",
        "dwell_minutes",
        "water_temp_c",
        "depth_m",
        "rmv_lpm",
    )

    def identity_tuple(self) -> tuple[str, str, int]:
        return (self.dive_profile, self.canister_sku, int(self.lot_seq))

    def resolved_canonical_key(self) -> str:
        if self.canonical_key.strip():
            return self.canonical_key.strip()
        if self.dive_profile.strip() and self.canister_sku.strip():
            return canonical_key_str(self.dive_profile.strip(), self.canister_sku.strip(), int(self.lot_seq))
        return ""

    def with_resolved_key(self) -> "InspectionRecord":
        ckey = self.resolved_canonical_key()
        if not ckey:
            raise InvalidInspectionError(
                "inspection requires canonical_key or (dive_profile, canister_sku, lot_seq)"
            )
        key = self.inspection_key.strip() or self.derive_key(ckey)
        return replace(self, canonical_key=ckey, inspection_key=key)

    def order_key(self) -> tuple[int, int, int]:
        """Monotonic ordering token: explicit sequence beats epoch-only records."""
        if self.inspection_seq is not None:
            return (1, int(self.inspection_seq), int(self.inspected_epoch_s))
        return (0, int(self.inspected_epoch_s), 0)

    def reading_overrides(self) -> dict[str, float]:
        """Return only the numeric readings explicitly supplied by this inspection."""
        overrides: dict[str, float] = {}
        for name in self._NUMERIC_FIELDS:
            value = getattr(self, name)
            if value is not None:
                overrides[name] = float(value)
        return overrides

    def is_failed_attempt(self) -> bool:
        result = str(self.result or "completed").strip().lower()
        if result in ("failed", "failure", "error", "invalid", "unsuccessful"):
            return True
        if self.passed is False:
            return True
        return False

    def digest_material(self) -> dict[str, Any]:
        return {
            "canonical_key": self.resolved_canonical_key(),
            "order_key": list(self.order_key()),
            "inspected_epoch_s": int(self.inspected_epoch_s),
            "readings": {name: getattr(self, name) for name in self._NUMERIC_FIELDS},
            "result": str(self.result or "completed"),
            "passed": self.passed,
            "reason": self.reason,
            "operator": self.operator,
        }

    def payload_digest(self) -> str:
        blob = json.dumps(
            self.digest_material(), sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def derive_key(self, ckey: str | None = None) -> str:
        ckey = ckey or self.resolved_canonical_key()
        token = f"{self.order_key()[1]}-{self.order_key()[2]}"
        return f"reinspect:{ckey}:{token}:{self.payload_digest()[:12]}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "inspection_key": self.inspection_key,
            "canonical_key": self.canonical_key or self.resolved_canonical_key(),
            "dive_profile": self.dive_profile,
            "canister_sku": self.canister_sku,
            "lot_seq": int(self.lot_seq),
            "inspection_seq": self.inspection_seq,
            "inspected_epoch_s": int(self.inspected_epoch_s),
            "moisture_pct": self.moisture_pct,
            "mesh_grade": self.mesh_grade,
            "dwell_minutes": self.dwell_minutes,
            "water_temp_c": self.water_temp_c,
            "depth_m": self.depth_m,
            "rmv_lpm": self.rmv_lpm,
            "result": self.result,
            "passed": self.passed,
            "reason": self.reason,
            "operator": self.operator,
            "note": self.note,
        }

    @classmethod
    def from_payload(cls, raw: Mapping[str, Any]) -> "InspectionRecord":
        """Construct a record from a JSON-decoded mapping with common field aliases."""
        if not isinstance(raw, Mapping):
            raise InvalidInspectionError("inspection payload must be an object")

        def first(*names: str, default: Any = None) -> Any:
            for name in names:
                if name in raw and raw[name] is not None:
                    return raw[name]
            return default

        def opt_float(*names: str) -> float | None:
            value = first(*names)
            if value is None or value == "":
                return None
            try:
                return float(value)
            except (TypeError, ValueError) as exc:
                raise InvalidInspectionError(f"field {names[0]} must be numeric, got {value!r}") from exc

        def opt_int(*names: str, default: int | None = None) -> int | None:
            value = first(*names)
            if value is None or value == "":
                return default
            try:
                return int(value)
            except (TypeError, ValueError) as exc:
                raise InvalidInspectionError(f"field {names[0]} must be integer, got {value!r}") from exc

        canonical = str(first("canonical_key", "canonicalKey", "key_id", default="") or "")
        profile = str(first("dive_profile", "profile", "diveProfile", default="") or "")
        sku = str(first("canister_sku", "sku", "canisterSku", default="") or "")
        lot_seq = opt_int("lot_seq", "lot", "lotSequence") or 0
        inspection_key = str(
            first(
                "inspection_key",
                "reinspection_key",
                "recheck_key",
                "idempotency_key",
                "request_key",
                "submission_key",
                "check_key",
                "key",
                default="",
            )
            or ""
        )
        record = cls(
            canonical_key=canonical,
            inspection_key=inspection_key,
            dive_profile=profile,
            canister_sku=sku,
            lot_seq=lot_seq,
            inspection_seq=opt_int("inspection_seq", "inspection_sequence", "seq", "sequence", "reinspection_seq", "inspection_no"),
            inspected_epoch_s=int(
                opt_int(
                    "inspected_epoch_s",
                    "inspection_epoch_s",
                    "inspected_at",
                    "epoch_s",
                    "timestamp",
                    "ts",
                    "inspection_time",
                    default=0,
                )
                or 0
            ),
            moisture_pct=opt_float("moisture_pct", "moisture", "moisture_percent", "moisture_pct_value"),
            mesh_grade=opt_float("mesh_grade", "mesh", "meshGrade"),
            dwell_minutes=opt_float("dwell_minutes", "dwell", "rated_dwell_minutes"),
            water_temp_c=opt_float("water_temp_c", "water_temp", "temp_c", "temperature_c"),
            depth_m=opt_float("depth_m", "depth", "depth_meters"),
            rmv_lpm=opt_float("rmv_lpm", "rmv", "respiratory_minute_volume_lpm"),
            result=str(first("result", "inspection_result", "inspection_status", "status", default="completed") or "completed"),
            passed=_as_optional_bool(first("passed", "is_passed", "ok", "passed_inspection")),
            reason=str(first("reason", "reason_code", "audit_reason", "message", default="") or ""),
            operator=str(first("operator", "inspector", "technician", "qa_operator", default="") or ""),
            note=str(first("note", "comment", "remarks", "detail", default="") or ""),
        )
        return record.with_resolved_key()


def _as_optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("true", "pass", "passed", "ok", "yes", "1"):
        return True
    if text in ("false", "fail", "failed", "no", "0"):
        return False
    return None


@dataclass(frozen=True)
class AuditEvent:
    """Immutable audit trail entry carrying the reason for every disposition."""

    event_type: str
    canonical_key: str = ""
    inspection_key: str = ""
    version_epoch: int = 0
    reason: str = ""
    detail: dict[str, Any] = field(default_factory=dict)
    audit_id: int = 0
    created_epoch_s: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "event_type": self.event_type,
            "canonical_key": self.canonical_key,
            "inspection_key": self.inspection_key,
            "version_epoch": self.version_epoch,
            "reason": self.reason,
            "detail": self.detail,
            "created_epoch_s": self.created_epoch_s,
        }


@dataclass(frozen=True)
class PublicationDecision:
    """Deterministic system choice between amending the board and deferring."""

    action: str
    reason_code: str
    safety_driven: bool
    canonical_key: str
    disposition: str
    previous_version: int
    resulting_version: int
    key_in_active_universe: bool
    on_published_board: bool
    board_rank: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.action,
            "action": self.action,
            "reason_code": self.reason_code,
            "safety_driven": self.safety_driven,
            "canonical_key": self.canonical_key,
            "disposition": self.disposition,
            "previous_version": self.previous_version,
            "resulting_version": self.resulting_version,
            "key_in_active_universe": self.key_in_active_universe,
            "on_published_board": self.on_published_board,
            "board_rank": self.board_rank,
        }


@dataclass(frozen=True)
class InspectionReceipt:
    """Outcome of applying one supplementary inspection to the registry."""

    inspection_key: str
    canonical_key: str
    accepted: bool
    disposition: str = DISPOSITION_HEALTHY
    reason: str = "active"
    stale: bool = False
    replayed: bool = False
    failed_attempt: bool = False
    order_key: tuple[int, int, int] = (0, 0, 0)
    inspected_epoch_s: int = 0
    applied_version: int = 0
    decision: str = DECISION_DEFER
    decision_reason: str = ""
    audit_events: tuple[AuditEvent, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "inspection_key": self.inspection_key,
            "canonical_key": self.canonical_key,
            "accepted": self.accepted,
            "replayed": self.replayed,
            "stale": self.stale,
            "failed_attempt": self.failed_attempt,
            "disposition": self.disposition,
            "reason": self.reason,
            "order_key": list(self.order_key),
            "inspected_epoch_s": self.inspected_epoch_s,
            "applied_version": self.applied_version,
            "decision": self.decision,
            "decision_reason": self.decision_reason,
            "audit_events": [event.to_dict() for event in self.audit_events],
        }
