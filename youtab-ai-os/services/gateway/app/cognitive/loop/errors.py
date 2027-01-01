"""Errors raised under ``app.cognitive.loop``."""
from __future__ import annotations

from app.cognitive.protocols.errors import CognitiveError


class CognitiveLoopError(CognitiveError):
    error_code: str = "cognitive_loop_error"


class LoopStepFailed(CognitiveLoopError):
    """A specific step of the 9-step loop failed.

    Carries the step name (one of: prepare_context, retrieve, reason,
    plan, act, observe, update_memory, reflect, next_step) so callers
    can decide whether to retry, escalate to approval, or stall the
    loop.
    """

    error_code: str = "cognitive_loop_step_failed"
    http_status: int | None = 500

    def __init__(self, step_name: str, reason: str) -> None:
        super().__init__(f"loop step {step_name!r} failed: {reason}")
        self.step_name = step_name
        self.reason = reason


class LoopCheckpointStale(CognitiveLoopError):
    """Raised when resuming from a stale loop checkpoint."""

    error_code: str = "cognitive_loop_checkpoint_stale"
    http_status: int | None = 409


class LoopBudgetExceeded(CognitiveLoopError):
    """Raised when the loop's per-iteration budget envelope is
    breached during execution."""

    error_code: str = "cognitive_loop_budget_exceeded"
    http_status: int | None = 402


__all__ = [
    "CognitiveLoopError",
    "LoopBudgetExceeded",
    "LoopCheckpointStale",
    "LoopStepFailed",
]
