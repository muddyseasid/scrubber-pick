"""Compatibility alias module for supplementary inspection (补检).

The canonical implementation lives in :mod:`rebreather_scrubber_pick.reinspection`;
this module re-exports it under the shorter ``inspection`` name for callers that
already import that surface.
"""

from .reinspection import *  # noqa: F401,F403
from .reinspection import (  # noqa: F401
    AuditEvent,
    InspectionKeyConflictError,
    InspectionRecord,
    InspectionReceipt,
    InvalidInspectionError,
    PublicationDecision,
    ReinspectionPolicy,
    ReinspectionService,
    StaleInspectionError,
)
