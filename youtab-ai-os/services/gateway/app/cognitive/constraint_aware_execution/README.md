# `cognitive/constraint_aware_execution/` — Amendment §F (addendum 6.0.0.2)

**Status:** **load-bearing**. Full Amendment §F surface ships at Phase
6.0.7 paired with `cognitive/architecture_intent/` (the "operational-
grounding pair").

## Why this sibling is load-bearing

> Without explicit operational constraints, autonomous engineering
> systems become unsafe and non-sovereign.

Every plan + every executable action carries a `ConstraintEnvelope`.
The envelope is composed at planning time from four sources (tenant
policy + role policy + intent registry + operator override), checked
before execution, and observed during execution. Constraint violations
have three severity tiers (soft warning / violation / hard block)
mirroring `IntentViolation`'s gradation.

## 14 ConstraintKind values (day-one)

`latency_budget_ms`, `memory_budget_mb`, `cpu_budget_ms`,
`compute_tier`, `offline_runtime_required`, `determinism_required`,
`tenant_isolation_required`, `sovereignty_only`, `safety_level`,
`local_only_execution`, `no_external_egress`, `audit_required`,
`cost_cap_minor_units`, `wall_clock_max_ms`.

## 5 ConstraintSource values — every constraint traceable

`tenant_policy`, `role_policy`, `intent_registry`, `operator_override`,
`autonomous_workflow_declared`.

Per Amendment §F: **every constraint MUST be traceable**. A constraint
without a `source` is protocol-forbidden. `ConstraintEnvelope.traceable_to`
carries the audit reference for the envelope as a whole.

## Three protocols (see `protocols.py`)

| Protocol | Methods | Wired by |
| --- | --- | --- |
| `EnvelopeResolver` | `resolve_for(action, scope)` | Phase 6.7 (composes envelope from intent registry + tenant/role policy + operator override) |
| `ConstraintChecker` | `check(plan_or_action, envelope, scope)` | Phase 6.7 |
| `ConstraintAwareExecutor` | `execute_with_envelope(action, envelope, scope)` | Phase 6.4 (cognitive loop act-step) |

## Anti-shrink invariant

Removing `Constraint.source`, `ConstraintEnvelope.constraints`,
`ConstraintEnvelope.traceable_to`, `ConstraintCheckResult.violations`,
or any field of `ExecutionResult` requires a ROADMAP scope-reduction
row.

## How this pairs with architecture_intent

The pair forms the surface that makes autonomous workflows safe by
construction:

1. **`architecture_intent`** declares **what matters** (intent
   declarations + violations).
2. **`constraint_aware_execution`** translates intent into **executable
   constraints** (envelopes) and **enforces them at runtime**.

The `EnvelopeResolver` consumes the `IntentEnforcer`. A change that
would breach a `hard_block`-severity `IntentViolation` is encoded as a
`hard_block`-severity `ConstraintViolation` in the resulting envelope.

## Feature flag

`cognitive_constraint_aware_execution_enabled` — per-tenant flag,
default `false`.

## What this sibling does NOT do

* Resolve real envelopes (Phase 6.7).
* Execute real actions (Phase 6.4 cognitive loop act-step).
* Render envelope visibility to humans (Phase 7.K approval queue UI).
* Replace agent runtime budgets — agents continue to carry their own
  `BudgetTracker`; the envelope is the outer wrapper.
