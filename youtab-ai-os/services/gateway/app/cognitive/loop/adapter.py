"""Phase 6.4.6 — capability-layer adapter for the Cognitive Loop substrate.

Wraps :class:`DefaultCognitiveLoop` (Phase 6.4.5) behind plain async
functions that take a
:class:`app.cognitive.protocols.tenant_scope.TenantScope` envelope.

**Purpose:** the 6 capability tiers (chatbot / multi-agent /
autonomous-agent / workflow / IDE copilot / code intelligence) and
Phase 6.7 approval workflow consume this adapter rather than
constructing :class:`LoopRunner` or instantiating
:class:`DefaultCognitiveLoop` directly. Mirrors the
:mod:`app.cognitive.timeline.adapter` (Phase 6.2.5) +
:mod:`app.cognitive.memory.adapter` (Phase 6.1.9) discipline.

**Dormant-by-flag rollout preserved:** every adapter function
delegates to :class:`DefaultCognitiveLoop`, which performs the
``cognitive_loop_enabled`` flag check. Flag-off behaviour
(``LoopIterationResult(decision=STALL)``) flows through cleanly.

**Tenancy ironclad:** every adapter function takes
:class:`TenantScope`; no free-form ``tenant_id`` parameter.
:class:`DefaultCognitiveLoop` enforces tenant binding at
iterate-time + resume-time via the existing protocol checks.

**Async wrapper rationale:** capability-tier consumers are async
(FastAPI routes + agent runtimes). The underlying
:meth:`LoopRunner.iterate` is sync but performs DB writes via
session-bound writers; calling it from an async function is the
existing precedent across timeline + memory adapters. Phase 8
backlog (task #59 cluster) tracks the async substrate ratchet
that would make the sync→async bridge unnecessary.

**No new functionality.** This module is a pure wire-through.
After Phase 6.4.6 lands, downstream consumers (chatbot router,
multi-agent orchestrator, autonomous-agent runtime, workflow
engine, IDE copilot bridge, code-intelligence pipeline, Phase 6.7
approval workflow) consume this adapter rather than the protocol
Default* classes directly.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from app.cognitive.loop.models import (
    LoopCheckpoint,
    LoopContext,
    LoopIterationResult,
)
from app.cognitive.protocols.tenant_scope import TenantScope

if TYPE_CHECKING:
    from app.cognitive.loop.protocols import CognitiveLoop


# ---------------------------------------------------------------------------
# Lazy class accessor — keep import-time graph small for tests.
# ---------------------------------------------------------------------------


def _loop() -> "CognitiveLoop":
    """Return a fresh :class:`DefaultCognitiveLoop` instance.

    The default carries the production wiring shipped in Phase 6.4.2
    / 6.4.3 / 6.4.4 / 6.4.5 (LoopRunner + 9 step interceptors). Tests
    inject mocks via ``patch.object(adapter, "_loop")``.
    """
    from app.cognitive.loop.protocols import DefaultCognitiveLoop

    return DefaultCognitiveLoop()


# ---------------------------------------------------------------------------
# 1 — iterate (the primary capability-tier entry point).
# ---------------------------------------------------------------------------


async def iterate(
    *,
    ctx: LoopContext,
    scope: TenantScope,
) -> LoopIterationResult:
    """Drive a single cognitive-loop iteration end-to-end.

    Returns a :class:`LoopIterationResult` with one of four
    decisions: ``COMPLETE`` / ``ESCALATE`` / ``STALL`` / ``CONTINUE``
    (v1 emits only the first three — multi-iteration ``CONTINUE``
    lands Phase 6.5+).

    Flag-off short-circuit: when ``cognitive_loop_enabled`` is False
    for the tenant (default), returns ``LoopIterationResult(
    decision=STALL, summary="cognitive_loop_disabled")`` WITHOUT
    raising. Callers can detect dormant-mode via the summary field.

    **Tenancy invariant:** ``ctx.tenant_id`` must match
    ``scope.tenant_id``; cross-tenant attempts surface as FAILED
    step result + STALL iteration result via the act-step's
    tenancy guard.
    """
    return _loop().iterate(ctx, scope)


# ---------------------------------------------------------------------------
# 2 — resume_from_checkpoint (Phase 6.7 approval workflow entry point).
# ---------------------------------------------------------------------------


async def resume_from_checkpoint(
    *,
    checkpoint: LoopCheckpoint,
    scope: TenantScope,
) -> LoopIterationResult:
    """Resume an iteration captured at the approval-gate.

    Reads the ``loop_checkpoint`` row, asserts tenancy match, and
    re-runs the 9 steps from the captured ``current_step``.

    Phase 6.7 approval workflow polls
    ``loop_checkpoint WHERE awaiting_approval=TRUE`` and, on
    operator decision, calls this function to continue execution
    (approve) or constructs a fresh iteration to abandon (reject).
    """
    return _loop().resume_from_checkpoint(checkpoint, scope)


__all__ = [
    "iterate",
    "resume_from_checkpoint",
]
