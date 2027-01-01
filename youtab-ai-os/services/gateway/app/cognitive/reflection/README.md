# `cognitive/reflection/` — typed reflection rows + retrieval policies

**Status:** skeleton with real delegation. Default writer + retriever
delegate to :class:`app.memory.bus.MemoryBus`. Per-role
:class:`ReflectionPolicy` instances raise
`NotImplementedYet(phase="6.5")`.

## Operator-locked ownership

**`ReflectionRow` lives here**, per addendum 6.0.1.1 Option A
(2026-05-15). `cognitive/learning/` (Commit 6.0.3) imports the row from
this module for its `ReflectionSink` protocol — the dependency direction
is **learning → reflection**, not the reverse.

The capability graph manifest carries the corresponding
`learning.depends_on = ("reflection",)` edge. Topology stays acyclic.

## What this sibling is

The reflection sibling is the **producer** of typed reflection rows.
Downstream consumers (the cognitive loop's reflect step in Phase 6.4,
the multi-agent role expansion in Phase 6.5, the learning substrate's
:class:`ReflectionSink` in Phase 6.0.3) all consume rows that originate
here.

Per Operating Principle 7 (Cognitive OS Layer architecture) and the
:doc:`COGNITION_DIRECTION` §3.4 commitment, structured reflection rows
are how the platform improves without human prompt-template edits.
Free-text "I learned X today" notes are an anti-pattern — the typed
row shape is the discipline that makes the lesson queryable + retrievable
by the next similar action.

## Protocols (see `protocols.py`)

* `ReflectionWriter.write(row, scope) -> ReflectionRetrievalKey` —
  default delegates to `MemoryBus.remember(kind=REFLECTIVE, ...)`.
* `ReflectionRetriever.get(query, scope)` — default delegates to
  `MemoryBus.recall(kinds=(REFLECTIVE,))` and rehydrates rows.
* `ReflectionRetriever.get_by_key(key, scope)` — raises
  `NotImplementedYet(phase="6.1")` because direct by-id fetch is 6.1
  territory.
* `ReflectionPolicy.{should_reflect, mandatory_fields,
  surface_to_next_context}` — per-role policy, raises
  `NotImplementedYet(phase="6.5")`.

## Shapes (see `models.py`)

* **`ReflectionRow`** — the canonical typed reflection row.
* `ReflectionOutcome` — coarse outcome bucket enum.
* `ReflectionQuery` — retrieval query shape.
* `ReflectionRetrievalKey` — opaque key returned by the sink.
* `ReflectionRetrievalResult` — retrieval response.

## What this sibling does NOT do

* Build the per-role policy (Phase 6.5).
* Surface rows into the next-action context (Phase 6.4 cognitive loop).
* Carry the tenant-boundary precondition or `forget()` op — those live
  on `cognitive/learning/ReflectionSink` per Amendment §C (Phase 6.0.3).
* Train models on reflection rows (Phase 6.x training tracks).
