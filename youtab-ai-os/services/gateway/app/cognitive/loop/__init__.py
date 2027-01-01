"""``cognitive/loop/`` — 9-step cognitive-loop contract.

Apex of the cognitive substrate dependency graph. Per
:doc:`COGNITION_DIRECTION` §3 + §6 #6:

> Codifies the 9-step loop (input → context → reasoning → plan → act
> → observe → memory update → reflect → next-step). Per-agent
> reflection policy, memory-scope rules, budget caps.

Nine canonical steps (operator-locked at Phase 6.0.8):

1. **prepare_context** — assemble §3.3 contextual-reasoning payload.
2. **retrieve** — recall relevant memory + reflection rows.
3. **reason** — language-model call.
4. **plan** — delegate to :mod:`app.cognitive.planning` for multi-step.
5. **act** — execute under :class:`ConstraintEnvelope` via
   :mod:`app.cognitive.constraint_aware_execution`.
6. **observe** — capture structured outcome.
7. **update_memory** — persist via :mod:`app.cognitive.memory`.
8. **reflect** — write typed reflection row via
   :mod:`app.cognitive.reflection` + :class:`ReflectionSink` in
   :mod:`app.cognitive.learning`.
9. **next_step** — :class:`LoopIterationDecision` (continue /
   complete / escalate / stall).

Phase 6.0.8 ships protocols + skeleton interceptors. Phase 6.4 wires
the production loop that composes the 9 interceptors.

Depends on every sibling at the layer-0/1/2 levels of the capability
graph (memory, reflection, planning, agents, model_router, learning,
semantic_build_graph, architecture_intent, constraint_aware_execution).
"""
from __future__ import annotations

from app.cognitive.loop.errors import (
    CognitiveLoopError,
    LoopBudgetExceeded,
    LoopCheckpointStale,
    LoopStepFailed,
)
from app.cognitive.loop.models import (
    ALL_LOOP_STEPS,
    LoopCheckpoint,
    LoopContext,
    LoopIterationDecision,
    LoopIterationResult,
    LoopStepName,
    LoopStepResult,
    LoopStepStatus,
)
from app.cognitive.loop.protocols import (
    ActStep,
    CognitiveLoop,
    DefaultActStep,
    DefaultCognitiveLoop,
    DefaultNextStepStep,
    DefaultObserveStep,
    DefaultPlanStep,
    DefaultPrepareContextStep,
    DefaultReasonStep,
    DefaultReflectStep,
    DefaultRetrieveStep,
    DefaultUpdateMemoryStep,
    LoopStepInterceptor,
    NextStepStep,
    ObserveStep,
    PlanStep,
    PrepareContextStep,
    ReasonStep,
    ReflectStep,
    RetrieveStep,
    UpdateMemoryStep,
    all_default_step_interceptors,
)


__all__ = [
    "ALL_LOOP_STEPS",
    "ActStep",
    "CognitiveLoop",
    "CognitiveLoopError",
    "DefaultActStep",
    "DefaultCognitiveLoop",
    "DefaultNextStepStep",
    "DefaultObserveStep",
    "DefaultPlanStep",
    "DefaultPrepareContextStep",
    "DefaultReasonStep",
    "DefaultReflectStep",
    "DefaultRetrieveStep",
    "DefaultUpdateMemoryStep",
    "LoopBudgetExceeded",
    "LoopCheckpoint",
    "LoopCheckpointStale",
    "LoopContext",
    "LoopIterationDecision",
    "LoopIterationResult",
    "LoopStepFailed",
    "LoopStepInterceptor",
    "LoopStepName",
    "LoopStepResult",
    "LoopStepStatus",
    "NextStepStep",
    "ObserveStep",
    "PlanStep",
    "PrepareContextStep",
    "ReasonStep",
    "ReflectStep",
    "RetrieveStep",
    "UpdateMemoryStep",
    "all_default_step_interceptors",
]

# ---------------------------------------------------------------------------
# Phase 6.4 Commit 6.4.1 — runner + limits exports.
# ---------------------------------------------------------------------------

from app.cognitive.loop.limits import (
    LoopLimitExceeded,
    LoopReasonTokensExceeded,
    LoopReflectionCountExceeded,
    LoopReflectionHorizonExceeded,
    LoopStepsPerIterationExceeded,
    LoopWallClockExceeded,
    MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS,
    MAX_LOOP_STEPS_PER_ITERATION,
    MAX_REASON_TOKENS_PER_STEP,
    MAX_REFLECTION_CONTEXT_COUNT,
    MAX_REFLECTION_CONTEXT_HORIZON_DAYS,
)
from app.cognitive.loop.runner import LoopRunner

__all__ += [
    "LoopLimitExceeded",
    "LoopReasonTokensExceeded",
    "LoopReflectionCountExceeded",
    "LoopReflectionHorizonExceeded",
    "LoopRunner",
    "LoopStepsPerIterationExceeded",
    "LoopWallClockExceeded",
    "MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS",
    "MAX_LOOP_STEPS_PER_ITERATION",
    "MAX_REASON_TOKENS_PER_STEP",
    "MAX_REFLECTION_CONTEXT_COUNT",
    "MAX_REFLECTION_CONTEXT_HORIZON_DAYS",
]

# ---------------------------------------------------------------------------
# Phase 6.4.6 — capability-layer adapter wire-through.
# ---------------------------------------------------------------------------

from app.cognitive.loop import adapter as _adapter_module
adapter = _adapter_module
__all__ += ["adapter"]
