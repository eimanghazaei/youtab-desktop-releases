# `cognitive/architecture_intent/` — Amendment §E (addendum 6.0.0.2)

**Status:** **load-bearing**. Full Amendment §E surface ships at Phase
6.0.7 paired with `cognitive/constraint_aware_execution/` (the
"operational-grounding pair").

## Why this sibling is load-bearing

> The platform must understand **why** structure exists, not only
> **what** the structure is, to prevent technically-correct-but-
> strategically-destructive autonomous modifications.

An autonomous-coding workflow that knows a directory is a
"sovereign-safe boundary" will not propose a change introducing a new
cloud-only dependency. A workflow that knows a migration is "immutable
after release" will not propose editing it. A workflow that knows a
subsystem is "compliance-critical" will route the change to dual-
control review (Phase 5.F.1.3 pattern).

The intent registry is what makes that machine-readable.

## 13 IntentKind values (day-one)

| Kind | Meaning |
| --- | --- |
| `sovereign_safe_boundary` | No new cloud dependencies / no removal of local-runtime fallbacks |
| `air_gap_compatible` | Must work without outbound network |
| `deterministic_only_path` | No randomness / no clock-dependent behaviour |
| `compliance_critical_subsystem` | Changes require dual-control review |
| `latency_priority_component` | Performance regression is a hard block |
| `tenant_isolation_sensitive` | Cross-tenant read/write is a hard block |
| `offline_first_runtime` | Must function offline |
| `safety_critical` | Safety integrity level constraints apply |
| `audit_required` | Every action emits an audit row |
| `no_external_egress` | No outbound network calls |
| `immutable_after_release` | Cannot be edited after first deploy (e.g. migrations) |
| `requires_dual_control` | Four-eye approval required |
| `financially_consequential` | Touches money — wallet / ledger / pricing |

## Three protocols (see `protocols.py`)

| Protocol | Methods | Wired by |
| --- | --- | --- |
| `ArchitectureIntentReader` | `intent_for`, `applicable_constraints`, `boundary_at`, `all_intents_for_project` | Phase 7.6 (Project Edit Mode + cognitive-loop context retrieval) |
| `ArchitectureIntentWriter` | `declare_intent`, `declare_boundary`, `revoke_intent` | Phase 7.6 |
| `IntentEnforcer` | `proposed_change_violates_intent`, `proposed_plan_violates_intent` | Phase 6.7 approval workflow (load-bearing) |

## Three-tier IntentViolationSeverity

* `hard_block` — approval workflow refuses the action. No override.
* `error` — operator override required. Logged + audited.
* `warning` — surfaces in diff context, no gating.

The three-tier gradation is what makes the intent registry usable
without grinding development to a halt. Most violations are warnings;
few are errors; very few are hard_blocks.

## Anti-shrink invariant

Removing `proposed_change_violates_intent`,
`proposed_plan_violates_intent`, `IntentViolation.violation_severity`,
or any field of `ArchitectureBoundary` requires a ROADMAP scope-
reduction row.

## Feature flag

`cognitive_architecture_intent_enabled` — per-tenant flag, default
`false`.

## Operational-grounding pair

This sibling ships paired with `cognitive/constraint_aware_execution/`
in Commit 6.0.7 because the two together form the surface that makes
autonomous workflows safe by construction: intent declares what
matters (`ArchitectureIntent`), the envelope resolver translates intent
into executable constraints (`IntentConstraint` →
`ConstraintEnvelope`), and the executor enforces them at runtime.

## What this sibling does NOT do

* Build the intent registry storage (Phase 7.6).
* Enforce at runtime (Phase 6.7 approval workflow + `cognitive/constraint_aware_execution/`).
* Render intent declarations (Phase 7.K / 7.M dashboards).
