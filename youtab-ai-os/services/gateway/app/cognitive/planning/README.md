# `cognitive/planning/` — deliberative planning skeleton

**Status:** skeleton-only at Phase 6.0.8. Phase 6.4 (cognitive loop
substrate) + Phase 6.7 (approval workflow) wire production
implementations.

## Why deliberative

Per `COGNITION_DIRECTION.md` §3.8:

> ReAct is reactive ("think → act → observe → repeat"); cognitive
> planning is deliberative ("design the plan, execute under
> supervision, revise on observed failure").

The planning sibling captures the deliberative shape: plans are DAGs
of typed steps with explicit dependencies, preconditions, expected
outputs, reversibility classifications, per-step constraint envelopes,
and checkpoint capture.

## Five protocols

| Protocol | Responsibility | Wired by |
| --- | --- | --- |
| `PlanRepresentation` | Plan CRUD (create_plan / get_plan / update_step) | Phase 6.4 |
| `PlanStepDependencyResolver` | Topological order + ready-step computation + cycle detection | Phase 6.4 |
| `CheckpointReasoner` | Capture checkpoints + replay-from-checkpoint | Phase 6.4 + 6.7 |
| `RollbackPolicy` | Rollback permission decisions | Phase 6.7 |
| `DegradationStrategy` | Propose alternative paths on observed failure | Phase 6.4 |

## Three reversibility classes

* `REVERSIBLE` — can be undone by an inverse step.
* `IRREVERSIBLE` — deploy-to-prod, outbound message, financial transaction.
  Triggers `AWAITING_APPROVAL` status until Phase 6.7 approval gate.
* `COMPENSATABLE` — saga pattern; not directly reversible but
  compensating action exists.

## Feature flag

`cognitive_planning_enabled` — per-tenant flag, default `false`.

## Depends on

* `cognitive/constraint_aware_execution/` for `ConstraintEnvelope`
  (per-step + plan-level envelopes).
* `cognitive/architecture_intent/` indirectly through the envelope
  resolver wired in Phase 6.7.
