"""Brain-layer errors (ADR-0038).

Every error here maps to a :class:`~app.brain.contracts.FailureKind`, so a
failure can never reach a caller as an unclassified exception that some outer
``except Exception`` turns into a plausible-looking answer.

OWASP A09: these carry a taxonomy token and an engine reference, never a
prompt, a response body, an endpoint URL or a credential.
"""

# The public exception taxonomy intentionally mirrors FailureKind names; adding
# an Error suffix would make persisted failure kinds and raised types diverge.
# ruff: noqa: N818

from __future__ import annotations

from app.brain.contracts import FailureKind


class BrainError(RuntimeError):
    """Base class. Carries the failure kind so callers classify, not guess."""

    failure_kind: FailureKind = FailureKind.INTERNAL_ERROR

    def __init__(self, detail: str = "", *, engine_ref: str | None = None) -> None:
        self.detail = detail
        self.engine_ref = engine_ref
        message = f"{self.failure_kind.value}"
        if engine_ref:
            message += f" engine={engine_ref}"
        if detail:
            message += f" detail={detail}"
        super().__init__(message)


class EngineNotExecutable(BrainError):
    """A provider was selected that cannot really perform inference.

    Raised instead of returning a fabricated assistant string. This is the
    error that replaces the ``"Youtab Core processed: ..."`` echo on any
    production path (ADR-0038 §6).
    """

    failure_kind = FailureKind.ENGINE_NOT_EXECUTABLE


class EngineUnreachable(BrainError):
    """Transport failed: the Engine could not be reached at all."""

    failure_kind = FailureKind.ENGINE_UNREACHABLE


class EngineRejected(BrainError):
    """The Engine was reached and refused the request."""

    failure_kind = FailureKind.ENGINE_REJECTED


class EngineEmptyResponse(BrainError):
    """The Engine returned successfully with no usable content.

    Distinct from a completed turn: an empty answer is a failure the user is
    told about, not a short answer they are left to interpret.
    """

    failure_kind = FailureKind.ENGINE_EMPTY_RESPONSE


class ContextAssemblyFailed(BrainError):
    """Simorgh could not build a context for this turn."""

    failure_kind = FailureKind.CONTEXT_ASSEMBLY_FAILED


class BrainPersistenceFailed(BrainError):
    """The Brain could not persist its run or trace."""

    failure_kind = FailureKind.PERSISTENCE_FAILED


__all__ = [
    "BrainError",
    "BrainPersistenceFailed",
    "ContextAssemblyFailed",
    "EngineEmptyResponse",
    "EngineNotExecutable",
    "EngineRejected",
    "EngineUnreachable",
]
