"""Local error → RFC 7807 problem+json mapping.

Per PHASE_07_U_DESIGN §6.1: ``app/main.py:138`` registers exactly one
exception handler (Starlette HTTP → problem+json). There is no global
``CognitiveError``-to-problem handler. Layer-1 therefore maps cognitive
errors **locally** at the route boundary; a Phase 8 backlog item will
add a global handler so future routes can drop their local maps.

The mapping table mirrors PHASE_07_U_DESIGN §6.2 verbatim, with one
deviation pinned in code: Cap 2 ships an
:class:`~app.youtab_chat.executors.registry.ExecutorNotRegistered`
that occupies the same semantic slot as ``NotImplementedYet(phase=
"6.8")`` from the design's prose. Both map to HTTP 501 with the same
``type_slug`` so the embedder sees a stable error contract.

OWASP coverage:

* **A09 Logging Failures.** The error payload carries only
  ``status`` + ``type_slug`` + ``detail`` + (optional) ``phase``.
  No URLs, no request bodies, no internal paths, no stack traces.
* **A05 Security Misconfiguration.** The mapping table is closed —
  unknown exception types are NOT silently re-thrown into the user
  surface; the caller decides what to do with them.
"""
from __future__ import annotations

import logging

from app.cognitive.model_router.errors import (
    BudgetEnvelopeExceeded,
    CloudRouteBlocked,
    CognitiveModelRouterError,
    CostAttributionRefused,
    IncompleteRoutingContext,
    NoEligibleModel,
)
from app.cognitive.protocols.errors import NotImplementedYet
from app.core.brand_lint import GENERIC_USER_FACING_ERROR, scrub_for_user_surface
from app.core.problems import raise_problem

from .executors.registry import ExecutorNotRegistered

log = logging.getLogger(__name__)


def _safe_detail(exc: Exception, *, fallback: str = GENERIC_USER_FACING_ERROR) -> str:
    """Return an exception's message only if it is brand-clean (ADR-0020 L1).

    Several exceptions in this table embed the raw substrate pair in their
    message — ``ExecutorNotRegistered`` renders ``provider='ollama'
    variant='qwen3.5:9b'`` — and ``detail`` is a user surface. The full message
    is kept for ops in the log; the user gets it only when it names no
    substrate, otherwise the branded fallback.
    """
    raw = str(exc)
    detail = scrub_for_user_surface(raw, fallback=fallback)
    if detail != raw:
        # Substitution happened → the original leaked. Log it for triage; the
        # exception type alone is not enough to reconstruct which pair leaked.
        log.warning(
            "brand-leak suppressed in user-facing error detail exc_type=%s",
            type(exc).__name__,
        )
    return detail


def map_router_error_to_problem(exc: CognitiveModelRouterError) -> None:
    """Translate a router-side cognitive error to ``raise_problem``.

    Per §6.2 table:
      * ``CloudRouteBlocked``           → 403 ``routing/cloud-blocked-by-sovereignty``
      * ``NoEligibleModel``             → 503 ``routing/no-eligible-model``
      * ``IncompleteRoutingContext``    → 422 ``routing/incomplete-context``
      * ``BudgetEnvelopeExceeded``      → 402 ``routing/budget-envelope-exceeded``
      * ``CostAttributionRefused``      → 402 ``routing/cost-attribution-refused``
    """
    if isinstance(exc, CloudRouteBlocked):
        raise_problem(
            status=403,
            type_slug="routing/cloud-blocked-by-sovereignty",
            detail=_safe_detail(exc),
        )
    if isinstance(exc, NoEligibleModel):
        raise_problem(
            status=503,
            type_slug="routing/no-eligible-model",
            detail=_safe_detail(exc),
        )
    if isinstance(exc, IncompleteRoutingContext):
        raise_problem(
            status=422,
            type_slug="routing/incomplete-context",
            detail=_safe_detail(exc),
        )
    if isinstance(exc, BudgetEnvelopeExceeded):
        raise_problem(
            status=402,
            type_slug="routing/budget-envelope-exceeded",
            detail=_safe_detail(exc),
        )
    if isinstance(exc, CostAttributionRefused):
        raise_problem(
            status=402,
            type_slug="routing/cost-attribution-refused",
            detail=_safe_detail(exc),
        )
    # Unknown subclass — re-raise so the caller / global handler decides.
    # We deliberately do NOT silently re-raise as 500 here; that hides
    # taxonomy drift in the router layer.
    raise exc


def map_executor_missing_to_problem(exc: ExecutorNotRegistered) -> None:
    """Translate a Cap-2 :class:`ExecutorNotRegistered` to HTTP 501.

    Same slot as the design's ``NotImplementedYet(phase="6.8")``; the
    user-facing ``type_slug`` is identical.
    """
    raise_problem(
        status=501,
        type_slug="youtab_chat/executor-not-implemented",
        detail=_safe_detail(exc),
        phase="6.8",
    )


def map_not_implemented_yet_to_problem(exc: NotImplementedYet) -> None:
    """Translate a substrate :class:`NotImplementedYet` to HTTP 501."""
    raise_problem(
        status=exc.http_status or 501,
        type_slug="youtab_chat/executor-not-implemented",
        detail=_safe_detail(exc),
        phase=getattr(exc, "phase", None) or "6.8",
    )


__all__ = [
    "map_executor_missing_to_problem",
    "map_not_implemented_yet_to_problem",
    "map_router_error_to_problem",
]
