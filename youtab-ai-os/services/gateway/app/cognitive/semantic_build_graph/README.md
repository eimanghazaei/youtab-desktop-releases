# `cognitive/semantic_build_graph/` — Amendment §D (addendum 6.0.0.2)

**Status:** **load-bearing**. Full Amendment §D surface ships at Phase
6.0.6. All defaults raise `NotImplementedYet(phase="7.6")` — the
protocol surface IS the stability guarantee.

## The core question

> *If this changes, what actually breaks?*

That's the question the four load-bearing query methods on
`SemanticBuildGraphReader` answer:

| Method | Returns | Consumer |
| --- | --- | --- |
| `blast_radius_of` | `BlastRadius` (multi-domain impacts) | Phase 6.7 approval workflow (irreversible-action gating) |
| `ci_test_blast_radius` | `list[SemanticNodeRef]` of test/CI nodes | Phase 6.8 cost-aware router (cost-of-change) |
| `rollback_dependency_chain` | `RollbackChain` with per-step reversibility | Phase 6.7 approval workflow + autonomous-coding workflows |
| `query_what_breaks_if` | `WhatBreaksReport` (3 graded buckets + rationale) | Phase 7.6 Project Edit Mode diff review |

## Why this sibling is load-bearing

Static import graphs answer "what depends on this code?" Semantic
build graphs answer "what depends on this **system change**?" The
difference is the 14 node kinds + 13 edge kinds — the graph captures
relationships between code, deployments, schemas, services,
infrastructure, CI, tests, agent-to-tool wiring, and runtime
dependencies. Autonomous-coding workflows that touch any of these
cannot proceed safely without consulting this surface.

Per Amendment §D, the four "what-breaks" methods + the rich shapes
they return (`BlastRadius`, `WhatBreaksReport`, `RollbackChain`)
cannot be removed or narrowed without a ROADMAP scope-reduction row.

## Two protocols (see `protocols.py`)

* `SemanticBuildGraphReader` — 7 methods (3 graph traversal + 4
  load-bearing "what-breaks" queries).
* `SemanticBuildGraphWriter` — 3 methods (register_node,
  register_edge, invalidate).

## 14 node kinds + 13 edge kinds (see `models.py`)

**Node kinds:** `code_symbol`, `code_module`, `code_package`,
`deployment_unit`, `infrastructure_component`, `schema_table`,
`schema_migration`, `service_endpoint`, `agent_role`, `tool`,
`ci_pipeline_step`, `test_target`, `runtime_service`,
`configuration_artifact`.

**Edge kinds:** `imports`, `calls`, `runtime_depends_on`,
`deploys_alongside`, `schema_modifies`, `schema_referenced_by`,
`service_calls`, `agent_invokes_tool`, `ci_runs`, `test_covers`,
`owns`, `configures`, `supersedes`.

## Anti-shrink invariant

Removing any of `blast_radius_of`, `ci_test_blast_radius`,
`rollback_dependency_chain`, `query_what_breaks_if`, or any field of
`BlastRadius` / `WhatBreaksReport` / `RollbackChain` requires a
ROADMAP scope-reduction row. The anti-shrink sentinel test in
`tests/cognitive/test_semantic_build_graph.py` asserts both the
method count and the shape fields.

## Feature flag

`cognitive_semantic_build_graph_enabled` — per-tenant flag, default
`false`.

## What this sibling does NOT do

* Build the production graph (Phase 7.6).
* Stream graph updates from CI / deploy pipelines (Phase 7.6 + 9).
* Render the graph (Phase 7.K / 7.M dashboards).
* Replace `cognitive/code/`'s symbol-only `BlastRadius` — they are
  semantically different (code is symbol-only; graph is multi-domain)
  and live in different modules.
