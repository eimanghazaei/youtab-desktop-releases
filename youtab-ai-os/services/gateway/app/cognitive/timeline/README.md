# `cognitive/timeline/` — Timeline Intelligence Engine contract layer

**Status:** skeleton-only. Every protocol method raises
`NotImplementedYet(phase="6.2")`. The production schema + retrieval +
causal-link inference lands in Phase 6.2.

## What this sibling is

The contract surface for the Timeline Intelligence Engine. Phase 6.0.2
declares the shapes and protocol interfaces; Phase 6.2 wires the
implementations against an append-only events table + the deadline +
unresolved-item tables.

## Shapes (see `models.py`)

* `TimelineEvent` — one append-only event with kind + occurred_at +
  payload.
* `TimelineEventKind` — open enum (user_action, agent_action,
  system_event, deadline, goal_state_change, approval_decision,
  external_trigger).
* `TimelineDeadline` — future-pointing deadline with severity + status.
* `TimelineUnresolvedItem` — open task with age_score.
* `CausalLink` — inferred directional link between events.
* `TimelineQuery` — retrieval query.

## Protocols (see `protocols.py`)

* `TimelineWriter.{append, declare_deadline, mark_unresolved}` →
  `NotImplementedYet(phase="6.2")`.
* `TimelineReader.{query_events, upcoming_deadlines,
  unresolved_items}` → `NotImplementedYet(phase="6.2")`.
* `CausalLinkResolver.{resolve_for, infer_new_links}` →
  `NotImplementedYet(phase="6.2")`.

## Feature flag

`cognitive_timeline_enabled` — default `false`.

## Wired by

Phase 6.2 (Timeline Intelligence Engine).
