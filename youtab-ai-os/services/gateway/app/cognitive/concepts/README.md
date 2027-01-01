# `cognitive/concepts/` — Human Concept Understanding contract layer

**Status:** skeleton-only. Every protocol method raises
`NotImplementedYet(phase="6.3")`. Phase 6.3 wires the detectors + miner
+ goal-stack store.

## Anti-pattern guard (operator-locked)

Per `COGNITION_DIRECTION.md` §3.5 + §5, **no personification**. The
concept sibling captures patterns (intent shape, urgency signal,
decision style, trust state) — it does **not** simulate emotion or
surface anthropomorphic UI. `StressSignal` is named for the observable
behaviour pattern, not a claim that the agent "feels" anything.

Implementations in Phase 6.3 MUST respect this discipline. A future PR
that introduces anthropomorphic UI elements or emotion-simulation
based on `StressSignal` requires an explicit ROADMAP scope-amendment
row + operator sign-off.

## Shapes (see `models.py`)

* `Goal` + `GoalStatus` + `GoalProvenance` — the goal stack entries.
  `GoalProvenance` distinguishes user-asserted from inferred goals so
  the UI doesn't promote inferences to user truth.
* `IntentSignal` — detected interaction shape (quick_lookup / deep /
  emergency / refactor / strategic / exploration / maintenance).
* `StressSignal` — observable urgency/overload pattern.
* `TrustScore` — per-(user, action_class) autonomy latitude.
* `DecisionPattern` — recurring decision-style observation.

## Protocols (see `protocols.py`)

* `GoalStackReader.{current_goals, get_goal, goal_lineage}`
* `GoalStackWriter.{declare_goal, update_status, link_to_deadline}`
* `IntentSignalDetector.detect`
* `StressSignalDetector.detect`
* `TrustScoreReader.{get, all_for_user}`
* `DecisionPatternMiner.{patterns_for, refresh}`

All raise `NotImplementedYet(phase="6.3")` until Phase 6.3 wires them.

## Feature flag

`cognitive_concepts_enabled` — default `false`.

## Wired by

Phase 6.3 (Human Concept Understanding).
