"""Base CognitiveError + the substrate's RFC 7807 mapping convention.

Every error raised by the cognitive substrate carries an ``error_code``
attribute (machine-readable, snake_case) and an optional ``http_status``
attribute (when the error has a natural HTTP mapping). The gateway's
RFC 7807 problem+json handler in :mod:`app.core.problems` consumes both.

Sibling-specific errors subclass :class:`CognitiveError`. Subclass
boundary discipline: every public exception in ``app/cognitive/`` is a
subclass of ``CognitiveError`` or carries the same attribute shape.
"""
from __future__ import annotations


class CognitiveError(Exception):
    """Base class for every exception raised by the cognitive substrate."""

    error_code: str = "cognitive_error"
    """Machine-readable error code, snake_case, stable across releases."""

    http_status: int | None = None
    """Natural HTTP status, if the error has one. None means
    "handler decides" (typically 500).
    """

    def __init__(
        self,
        message: str = "",
        *,
        error_code: str | None = None,
        http_status: int | None = None,
    ) -> None:
        super().__init__(message or self.error_code)
        if error_code is not None:
            self.error_code = error_code
        if http_status is not None:
            self.http_status = http_status


class NotImplementedYet(CognitiveError):
    """Raised by skeleton protocol methods on unwired siblings.

    Carries an explicit phase pointer (``phase="6.X"``) so a runtime call
    against an unwired sibling produces an actionable error message
    instead of a generic AttributeError. Downstream phases replace the
    skeleton stub with a real implementation.
    """

    error_code: str = "cognitive_not_implemented_yet"
    http_status: int | None = 501

    def __init__(self, message: str = "", *, phase: str) -> None:
        self.phase = phase
        full_message = (
            f"{message} (not implemented in Phase 6.0; wired by Phase {phase})"
            if message
            else f"not implemented in Phase 6.0; wired by Phase {phase}"
        )
        super().__init__(full_message)


__all__ = ["CognitiveError", "NotImplementedYet"]
