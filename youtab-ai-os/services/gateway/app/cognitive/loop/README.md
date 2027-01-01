# `cognitive/loop/` — 9-step cognitive-loop contract

**Status:** skeleton-only at Phase 6.0.8. Phase 6.4 (Cognitive Loop
substrate) wires the production driver.

## Apex of the dependency graph

This is the top sibling. Per the capability-graph manifest at Commit
6.0.1, `loop` depends on 9 of the 12 other siblings: `memory`,
`reflection`, `planning`, `agents`, `model_router`, `learning`,
`semantic_build_graph`, `architecture_intent`, `constraint_aware_execution`.

The remaining 3 (`timeline`, `concepts`, `code`) feed the loop
indirectly through the context-retrieval step.

## The 9 canonical steps

Per `COGNITION_DIRECTION.md` §3 + §6 #6, the operator-locked order is:

1. **`prepare_context`** — assemble §3.3 contextual-reasoning payload
   (identity / project / temporal / tool / policy / goal / reflection).
2. **`retrieve`** — recall relevant memory + reflection rows via the
   cognitive memory adapter.
3. **`reason`** — language-model call through the model router.
4. **`plan`** — delegate to `cognitive/planning` when the surface is
   multi-step (deliberative planning).
5. **`act`** — execute under a `ConstraintEnvelope` via
   `cognitive/constraint_aware_execution`.
6. **`observe`** — capture structured outcome.
7. **`update_memory`** — persist via `cognitive/memory`.
8. **`reflect`** — write a typed `ReflectionRow` via
   `cognitive/reflection` (owner) into the `ReflectionSink` in
   `cognitive/learning`.
9. **`next_step`** — `LoopIterationDecision` (continue / complete /
   escalate / stall).

`ALL_LOOP_STEPS` constant exports the canonical order.

## Anti-shrink invariant

Future versions of the loop may **add** steps (e.g. `approval_gate`
between observe and update_memory) but the 9 canonical steps cannot
be removed without a ROADMAP scope-reduction row.

## Two protocols + 9 step-interceptor protocols

* `CognitiveLoop.iterate` — top-level driver.
* `CognitiveLoop.resume_from_checkpoint` — pick up after a
  pause / approval gate.
* Nine `LoopStepInterceptor` sub-protocols (one per step).

Default skeleton implementations raise
`NotImplementedYet(phase="6.4")`. The `all_default_step_interceptors()`
helper returns a map of all 9 — Phase 6.4 replaces with production
implementations.

## Feature flag

`cognitive_loop_enabled` — per-tenant flag, default `false`.
Strategy plumbing (`echo` / `react` / `plan_and_solve`) remains the
production path until 6.4 wires this.

## What this sibling does NOT do

* Run the actual loop (Phase 6.4).
* Execute model calls (Phase 6.4 + 6.8).
* Render loop progress (Phase 7.A agent dashboard).
