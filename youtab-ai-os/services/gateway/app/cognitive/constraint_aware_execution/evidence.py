"""Explicit quarantine for the legacy cognitive executor success seam.

The legacy executor, gateway runtime and runtime database role share one trust
domain.  Journal-looking rows from that domain are not independent evidence.
This module therefore performs no journal read and exposes no acceptance path.
"""

from __future__ import annotations

from app.cognitive.constraint_aware_execution.models import ExecutionResult


class LegacyExecutionSuccessQuarantinedError(ValueError):
    """Legacy success cannot cross into ACT or loop completion."""


def refuse_legacy_execution_success(execution: ExecutionResult) -> None:
    """Reject every success claim, including validation-bypassed objects."""

    if execution.succeeded:
        raise LegacyExecutionSuccessQuarantinedError("legacy_execution_success_quarantined")


__all__ = [
    "LegacyExecutionSuccessQuarantinedError",
    "refuse_legacy_execution_success",
]
