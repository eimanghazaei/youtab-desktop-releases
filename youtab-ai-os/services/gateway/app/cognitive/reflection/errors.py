"""Errors raised under ``app.cognitive.reflection``."""
from __future__ import annotations

from app.cognitive.protocols.errors import CognitiveError


class CognitiveReflectionError(CognitiveError):
    """Base for every error raised under ``app.cognitive.reflection``."""

    error_code: str = "cognitive_reflection_error"


class ReflectionRowInvalid(CognitiveReflectionError):
    """Raised when a write is rejected for shape or content reasons.

    Phase 6.0 invariant: the ``lessons_pii_redacted`` field MUST be the
    output of the PII detector. Free-text un-redacted lessons are a
    write-time refusal because reflection rows are retrieved into
    future prompt contexts.
    """

    error_code: str = "cognitive_reflection_row_invalid"
    http_status: int | None = 422


class ReflectionRetrievalFailed(CognitiveReflectionError):
    """Raised when retrieval cannot be served (DB unavailable / vector
    backend down). Distinguished from ``empty result`` which returns
    an empty list, not an exception."""

    error_code: str = "cognitive_reflection_retrieval_failed"
    http_status: int | None = 503


__all__ = [
    "CognitiveReflectionError",
    "ReflectionRetrievalFailed",
    "ReflectionRowInvalid",
]
