# `cognitive/learning/` — Amendment §C 7-plane learning substrate

**Status:** **load-bearing**. Full Amendment §C surface ships at Phase
6.0.3. No-op default sinks with structural `TenantLearningBoundary`
precondition; `sample_rate=0.0` until downstream phases turn it up.

## Why this sibling is the trajectory mechanism

Per `LEARNING_AND_TRAINING_DIRECTION.md` §0 (operator-locked trajectory
framing at commit `216b8ae`):

> The learning + training substrate is not a quality-of-life
> improvement on top of an LLM gateway. It is the **mechanism through
> which Youtab progressively evolves toward becoming its own
> increasingly capable sovereign intelligence engine**.

The seven sinks are how operational experience becomes structured
signal. External providers are accelerators; the local-model
competence that closes the gap with cloud baselines is measured
run-by-run via `EvaluationRun.local_vs_cloud_delta`.

## The seven sinks

| Sink | Plane | Wired by |
| --- | --- | --- |
| `MemoryLearningSink` | §2.1 memory learning | Phase 6.4 cognitive loop |
| `ReflectionSink` | §2.2 reflection loops | Phase 6.4 cognitive loop |
| `BehaviouralAdaptationSink` | §2.3 behavioural adaptation | Phase 6.7 approval workflow + 6.5 multi-agent roles |
| `RetrievalFeedbackSink` | §2.4 retrieval learning | Phase 6.4 loop + Phase 7.6 Project Edit Mode |
| `EvaluationHarnessHook` | §2.5 evaluation infrastructure | Phase 8 |
| `DatasetGovernanceGate` | §2.6 dataset governance + tenant boundaries | Phase 6.x + Phase 8 |
| `FineTuningPipelineHook` | §2.7 fine-tuning + local-model strategy | Future fine-tuning phases / Stage 4 Youtab-1 |

## Anti-shrink invariants (Amendment §C, operator-locked)

1. **Tenant-boundary precondition is structural.** Every sink call
   carries a `TenantLearningBoundary`. Row-tenant ≠ boundary-tenant
   raises `CrossTenantLearningLeak`. **Cannot be disabled** —
   `_check_boundary` runs structurally inside every sink default.
2. **`BehaviouralTelemetryRow` is typed-only.** No free-text variant.
   Removing typed fields requires a ROADMAP scope-amendment row.
3. **`forget(row_ref)` exists on every sink.** Right-to-erasure carries
   through to downstream fine-tuned models.
4. **`DatasetManifest` provenance fields cannot be removed.**
   `tenant_provenance` / `consent_provenance` / `pii_gate_outcome`
   are required; `DatasetGovernanceGate.assemble` raises
   `UngovernedDatasetAssembly` when any is empty.

## ReflectionRow ownership

Per addendum 6.0.1.1 Option A, **`ReflectionRow` is owned by
`cognitive/reflection/`**, not by this module. The
`ReflectionSink.write(row: ReflectionRow, boundary)` protocol method
imports the row from `app.cognitive.reflection` directly. The
capability graph manifest carries the corresponding
`learning.depends_on = ("reflection",)` edge.

## Day-one shapes for the long-term direction

* `EvaluationRun.local_vs_cloud_delta` — trajectory-tracking field for
  sovereign-native intelligence.
* `TenantAdapter` — per-tenant fine-tuned adapter registry, Stage 5
  inference-cluster ready.
* `ContinualLearningCheckpoint` — auditable fine-tune transitions.
* `PLCEvaluationCase` — specialized PLC eval case shape, declared from
  day one per Amendment §A PLC framing (general SE central, PLC
  specialized extension).

## Feature flag

`cognitive_learning_capture_enabled` — default `false`. Phase B
operator enablement happens per-tenant via the PATCH endpoint that
ships in Commit 6.0.9.

## What this sibling does NOT do

* Provide a sink runtime — defaults are no-ops. The runtime wiring
  lands in Phase 6.4 (loop), 6.7 (approval workflow), 6.8 (cost-aware
  router), and Phase 8 (evaluation infrastructure).
* Train models. Stage 2 of the training plan opens as its own phase
  when the substrate has enough signal.
* Define `ReflectionRow` — that lives in `cognitive/reflection/`.
