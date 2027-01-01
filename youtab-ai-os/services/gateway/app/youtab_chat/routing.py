"""Pure helper to build a :class:`RoutingContext` from an inbound chat request.

Per PHASE_07_U_DESIGN §5.1 the helper is a thin, side-effect-free
constructor — every input field comes from the request payload + the
authenticated user dict; no DB, no env, no clock. This makes the helper
trivially unit-testable and keeps the endpoint's dispatch logic flat.

Drift footnotes pinned in code:

* **J1** — ``RoutingContext`` is the **six-tuple** documented at
  ``app/cognitive/model_router/models.py:226-256`` (not the five-tuple
  the ROADMAP §13 prose names). The helper builds the real shape; the
  ROADMAP correction is tracked separately in §14 backlog.
* **J3** — ``request`` slot carries the latest user content + a
  ``model_dump()`` of every ``FileRef`` so the selector classifier has
  the file references without the storage layer being involved.
* **J5** — ``BudgetEnvelope`` here is a **permissive placeholder**.
  Phase 5.W wires the real cap-and-spend wallet; until then the
  envelope sets generous upper bounds so the selector never refuses on
  budget in Layer 1.
* **J6** — ``task_class=TaskClass.CHAT`` is **hardcoded** for Layer 1.
  The chat surface is one task class by definition; multi-task
  dispatch is Layer-3 work.

Provider-health precedent: per H4 grep (operator confirmed 2026-06-10),
the empty tuple ``()`` matches the only existing production producer of
``RoutingContext`` at ``app/cognitive/loop/steps/reason.py:109``. The
selector's contract at ``app/cognitive/model_router/protocols.py:289-291``
treats an empty ``provider_health`` as "all providers healthy" — the
caller-responsibility split is documented in that file. Phase 6.8
(task #42) owns the real snapshotter; rebuilding it here would force
an unsuitable fit per the operator's "do not rebuild what exists"
principle.

OWASP coverage:

* **A03 Injection / input validation.** Every Pydantic constructor on
  the call path is type-strict; ``ChatMessageIn``'s caps (Cap 1) bound
  the content/files sizes before this helper runs.
* **A05 Security Misconfiguration.** No env reads, no implicit
  defaults that could surprise operators.
* **A08 Software/Data Integrity.** All downstream wire shapes carry
  ``schema_version="1.0"`` per ADD-2; nothing in this helper widens it.
"""
from __future__ import annotations

from app.cognitive.model_router.models import (
    BudgetEnvelope,
    RoutingContext,
    SovereigntyPreference,
    TaskClass,
)

from .schemas import ChatMessageIn


# Permissive Layer-1 placeholder caps. Phase 5.W wires the real wallet
# at which point this constant disappears in favour of per-tenant
# resolution. The names mirror BudgetEnvelope's Pydantic field names
# (``token_max`` / ``cost_cents_max`` / ``latency_ms_max``).
_J5_LAYER1_TOKEN_MAX: int = 32_768
_J5_LAYER1_LATENCY_MS_MAX: int = 120_000


def build_routing_context(
    *,
    user: dict,
    request: ChatMessageIn,
) -> RoutingContext:
    """Return a fresh :class:`RoutingContext` for the chat dispatch.

    Args:
      user: The dict returned by ``Depends(get_current_user)``. Required
        keys: ``tenant_id`` (from ``user.org_id`` per the locked accessor
        convention pinned at ``app/auth/dependencies.py:68``).
      request: The validated :class:`ChatMessageIn` payload.

    Returns:
      Six-tuple :class:`RoutingContext` ready to hand to
      :meth:`DefaultModelSelector.select`.
    """
    return RoutingContext(
        tenant_id=user["tenant_id"],
        task_class=TaskClass.CHAT,  # J6 — hardcoded for Layer 1.
        sovereignty_preference=SovereigntyPreference.LOCAL_PREFERRED,
        budget_envelope=BudgetEnvelope(  # J5 — permissive placeholder.
            token_max=_J5_LAYER1_TOKEN_MAX,
            latency_ms_max=_J5_LAYER1_LATENCY_MS_MAX,
        ),
        capability_required=("supports_streaming",),
        provider_health=(),  # H4 lock: matches reason.py:109 precedent.
        request={
            "latest_user_content": request.content or "",
            "files": [f.model_dump() for f in request.files],  # J3.
        },
    )


__all__ = ["build_routing_context"]
