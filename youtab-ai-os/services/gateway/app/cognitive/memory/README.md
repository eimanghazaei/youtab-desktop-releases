# `cognitive/memory/` — cognitive-layer memory adapter

**Status:** skeleton with real delegation. Default implementations of the
read/write/reflect protocols delegate to the existing
:class:`app.memory.bus.MemoryBus`. Lineage and decay-admin surfaces raise
`NotImplementedYet(phase="6.1")`.

## What this sibling is

The cognitive-memory adapter is the **contract layer** between the
cognitive substrate and the existing memory bus. Downstream cognitive
phases (loop, reflection-retrieval, agents, the 7.M inspector UI) import
protocols from here instead of importing `app.memory.bus` directly.

This sibling is **not** load-bearing per the addendum 6.0.0.2 amendment
list — the bus continues to be the production data path. The adapter
exists to make the cognitive substrate's memory surface stable across
the 8-category expansion in Phase 6.1.

## Protocols (see `protocols.py`)

* `MemoryReader` — recall / recall-by-kind / get-by-id.
* `MemoryWriter` — remember / forget / pin.
* `MemoryReflector` — trigger a reflection cycle.
* `MemoryInspector` — lineage, list-by-user, GDPR erasure, decay-policy admin.
* `MemoryCategoryRegistry` — what categories exist.

## Shapes (see `models.py`)

* `CognitiveMemoryQuery`, `CognitiveMemoryWriteRequest` — request shapes.
* `MemoryLineageNode` — provenance trail entry.
* `MemoryDecayPolicy` — per-memory decay knobs.

## What wires which methods

| Method | Default in 6.0 | Wired by |
| --- | --- | --- |
| `MemoryReader.recall` | delegates to `MemoryBus.recall` | active in 6.0 |
| `MemoryReader.recall_by_kind` | delegates to `MemoryBus.recall(kinds=...)` | active in 6.0 |
| `MemoryReader.get_by_id` | raises `NotImplementedYet(phase="6.1")` | Phase 6.1 |
| `MemoryWriter.remember` | delegates to `MemoryBus.remember` | active in 6.0 |
| `MemoryWriter.forget` | delegates to `MemoryBus.forget` | active in 6.0 |
| `MemoryWriter.pin` | delegates to `MemoryBus.pin` | active in 6.0 |
| `MemoryReflector.reflect` | delegates to `MemoryBus.reflect` | active in 6.0 |
| `MemoryInspector.*` | raises `NotImplementedYet` | Phase 6.1, 7.M |
| `MemoryCategoryRegistry.*` | reads `MemoryKind` enum | active in 6.0 |

## Feature flag

`cognitive_memory_adapter_enabled` — default `false`. Downstream
cognitive phases consult the flag before routing through the adapter
(today they may still go directly through the bus; the adapter is the
forward direction).

## What this sibling does NOT do

* Define the 8-category schema (Phase 6.1).
* Build the lineage graph (Phase 6.1).
* Apply decay policies at recall time (Phase 6.1).
* Render the inspector UI (Phase 7.M).
* Provide a separate storage path — the bus is the only writer.
