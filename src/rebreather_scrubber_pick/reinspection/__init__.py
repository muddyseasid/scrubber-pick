"""Supplementary inspection (补检) registry, safety disposition, and board decision subpackage."""

from .contracts import (
    DECISION_AMEND,
    DECISION_DEFER,
    DECISION_FAILED,
    DECISION_REPLAY,
    DECISION_STALE,
    DISPOSITION_DAMP,
    DISPOSITION_FAILED,
    DISPOSITION_HEALTHY,
    DISPOSITION_OUT_OF_BOUNDS,
    SAFETY_DISPOSITIONS,
    AuditEvent,
    InspectionKeyConflictError,
    InspectionReceipt,
    InspectionRecord,
    InvalidInspectionError,
    PUBLISH_AMEND,
    PUBLISH_AUTO,
    PUBLISH_DEFER,
    PublicationDecision,
    ReinspectionError,
    ReinspectionPolicy,
    StaleInspectionError,
)
from .service import LatestInspectionState, ReinspectionService

# Common alternative names used by callers/specs.
ReinspectionRecord = InspectionRecord
InspectionService = ReinspectionService

__all__ = [
    "AuditEvent",
    "DECISION_AMEND",
    "DECISION_DEFER",
    "DECISION_FAILED",
    "DECISION_REPLAY",
    "DECISION_STALE",
    "DISPOSITION_DAMP",
    "DISPOSITION_FAILED",
    "DISPOSITION_HEALTHY",
    "DISPOSITION_OUT_OF_BOUNDS",
    "InspectionKeyConflictError",
    "InspectionReceipt",
    "InspectionRecord",
    "InspectionService",
    "InvalidInspectionError",
    "LatestInspectionState",
    "PUBLISH_AMEND",
    "PUBLISH_AUTO",
    "PUBLISH_DEFER",
    "PublicationDecision",
    "ReinspectionError",
    "ReinspectionPolicy",
    "ReinspectionRecord",
    "ReinspectionService",
    "SAFETY_DISPOSITIONS",
    "StaleInspectionError",
]
