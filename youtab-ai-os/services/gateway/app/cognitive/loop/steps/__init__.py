"""``cognitive/loop/steps/`` — production step-interceptor implementations.

After Phase 6.4.5 all 9 step interceptors are production-wired:

* Phase 6.4.3 — :class:`ReasonStepImpl` + :class:`PlanStepImpl`.
* Phase 6.4.4 — :class:`ActStepImpl` + :class:`ObserveStepImpl`.
* Phase 6.4.5 — :class:`PrepareContextStepImpl` +
  :class:`RetrieveStepImpl` + :class:`UpdateMemoryStepImpl` +
  :class:`ReflectStepImpl` + :class:`NextStepStepImpl`.

Per ADR 0010: each step is a small, single-purpose unit. The
``LoopRunner`` (Phase 6.4.2) composes them; no step calls another
step directly.

**v1 substrate scope note:** the `retrieve`, `update_memory`, and
`reflect` step bodies capture INTENT (correct
:class:`MemoryEvent` / :class:`ReflectionRow` / recall-query
shapes) but defer actual async bus.remember / writer.write calls
to Phase 6.5 — the protocol-contract preservation pattern the
ROADMAP architectural-trajectory addition (2026-05-16) calls out
for pluggable cognition runtimes. Phase 6.5 swaps in the bus
calls transparently without changing the step contracts.
"""
from __future__ import annotations

from app.cognitive.loop.steps.act import ActStepImpl
from app.cognitive.loop.steps.next_step import NextStepStepImpl
from app.cognitive.loop.steps.observe import ObserveStepImpl
from app.cognitive.loop.steps.plan import PlanStepImpl
from app.cognitive.loop.steps.prepare_context import PrepareContextStepImpl
from app.cognitive.loop.steps.reason import ReasonStepImpl
from app.cognitive.loop.steps.reflect import ReflectStepImpl
from app.cognitive.loop.steps.retrieve import RetrieveStepImpl
from app.cognitive.loop.steps.update_memory import UpdateMemoryStepImpl

__all__ = [
    "ActStepImpl",
    "NextStepStepImpl",
    "ObserveStepImpl",
    "PlanStepImpl",
    "PrepareContextStepImpl",
    "ReasonStepImpl",
    "ReflectStepImpl",
    "RetrieveStepImpl",
    "UpdateMemoryStepImpl",
]
