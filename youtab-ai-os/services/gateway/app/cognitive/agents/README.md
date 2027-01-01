# `cognitive/agents/` — declarative role-contract layer

**Status:** skeleton-only at Phase 6.0.8. Phase 6.5 wires production
role registry + canonical roles; Phase 6.6 wires the permission engine.

## Not a runtime fork

The production agent runtime continues to live in `app.agents` (Phase
2). This sibling captures **role contracts** — the declarative shape
of differentiated roles. Existing static 3-agent seed in
`app.agents.registry` remains canonical until Phase 6.5 ships the
expanded role set.

## Canonical role taxonomy (12 kinds, day-one)

Per `COGNITION_DIRECTION.md` §3.9 + `CODING_INTELLIGENCE_DIRECTION.md` §3:

* `planner`, `researcher`
* `proposer`, `reviewer`, `tester`, `debugger`, `refactorer`,
  `understander` (the differentiated coding split)
* `curator` (memory curator)
* `approver`, `safety_reviewer` (Phase 6.7 wiring)

## Three protocols

| Protocol | Wired by |
| --- | --- |
| `RoleRegistry` (declare / get / list) | Phase 6.5 |
| `RoleResolver` (action → preferred role + workflow chain resolution) | Phase 6.5 |
| `AgentRoleContract` (tool ACL / memory scope / reflection policy) | Phase 6.6 (permission engine) |

## Five shape primitives

* `ToolACL` — allow-list + deny-list + sandbox_required +
  network_egress_allowed.
* `MemoryScopePolicy` — recall_kinds + recall_limit + write_kinds +
  cross_user gate.
* `ReflectionPolicy` — 4-tier frequency (never / on_failure /
  on_approval_transition / every_action) + mandatory fields +
  surface-to-next-context flag.
* `AgentRoleDefinition` — the role contract.
* `AgentRoleRef` — lightweight reference for sibling consumption.

## Feature flag

`cognitive_roles_enabled` — per-tenant flag, default `false`.

## Depends on

* `cognitive/code/` — coding roles reference code-cognition shapes.
* `cognitive/constraint_aware_execution/` — per-role
  `ConstraintEnvelope` for budget gating.
* `cognitive/learning/` — `ReflectionPolicy` consumes shapes from
  the learning substrate.
