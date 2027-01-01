# `cognitive/model_router/` — Amendment §B sovereignty-aware routing

**Status:** **load-bearing**. Full Amendment §B surface ships at Phase
6.0.4. Defaults encode the structural invariants but do NOT implement
production-grade routing — that lands in Phase 6.8.

## Why this sibling encodes the sovereign trajectory

Per `ROADMAP.md` "Strategic clarifications — Clarification B"
(operator-locked at commit `216b8ae`):

> **External models are accelerators and transitional collaborators —
> not the permanent center of the system.**

This sibling's protocol surface is where that direction becomes
machine-enforceable:

* `DEFAULT_ROUTING_POLICY` exports `prefer_local=True`. The only
  default. Cloud routes require an explicit policy.
* `SovereigntyGate` is invoked structurally inside
  `ModelSelector.select`. `sovereignty_only=true` tenants block cloud
  routes by construction.
* `ModelFamily.YOUTAB_1` and `LocalRuntime.VLLM` are registered day-one
  so Stage 4 (Youtab-1) and Phase 9 (vLLM cluster) plug into a registry
  that has been waiting for them.

## Three structural invariants (Amendment §B)

1. **Five-tuple `RoutingContext`.** `task_class` + `sovereignty_preference`
   + `budget_envelope` + `capability_required` + `provider_health`.
   Missing any dimension raises `IncompleteRoutingContext`.
2. **SovereigntyGate by construction.** `DefaultModelSelector.select`
   calls `gate.assert_route_allowed(...)` before returning. Property
   test verifies the call. `sovereignty_only=true` × cloud model →
   `CloudRouteBlocked`.
3. **CostAttributionSink at construction, no silent fallback.** The
   selector accepts a sink at `__init__`. If the sink raises during
   reservation, the selector surfaces `CostAttributionRefused` — never
   proceeds without a reservation.

## Five protocols (see `protocols.py`)

* `TaskClassClassifier.classify` — Phase 6.8 wires the real classifier.
* `ModelSelector.select` — five-tuple → `RoutingDecision`.
* `SovereigntyGate.assert_route_allowed` — refuses cloud for sovereign tenants.
* `RouterTelemetry.record` — Phase 7.R consumes this stream.
* `CostAttributionSink.reserve/commit/refund` — Phase 5.W wires the wallet.

## Capability matrix seed

`seed_capability_matrix()` ships with **11 model rows** spanning:

* Local — Ollama (Llama 3 70B, Qwen Coder 7B, Mistral 7B).
* Local — vLLM (declared day-one for Phase 9; Llama 3 70B, Qwen Coder 7B).
* Cloud — OpenAI (gpt-4o, gpt-4o-mini), Anthropic (Opus 4.6, Sonnet 4.6,
  Haiku 4.5).
* Local — Youtab-1 v0 (placeholder; capabilities filled when the model
  ships per Stage 4).

The matrix is the seed; per-tenant capability overrides are a Phase 6.8
admin surface.

## Defaults

* `DefaultModelSelector` — encodes the three invariants. Picks the
  first matching matrix row. Phase 6.8 replaces with a real
  capability/cost-aware selector.
* `DefaultSovereigntyGate` — refuses cloud for `LOCAL_ONLY` tenants;
  permits `LOCAL_PREFERRED` to fall back to cloud (Phase 6.8 may tighten
  this).
* `DefaultTaskClassClassifier` — returns `CHAT` for everything (real
  classifier lands with the loop in Phase 6.4 / 6.8).
* `NoOpRouterTelemetry`, `NoOpCostAttributionSink` — placeholders for
  Phase 7.R + Phase 5.W respectively.

## Feature flag

`sovereignty_only` — per-tenant flag, default `false`. Defined in
`flags_registry.py` at Phase 6.0.1.

## What this sibling does NOT do

* Real capability/cost-aware selection (Phase 6.8).
* Real classifier (Phase 6.4 + 6.8).
* Wallet / ledger integration (Phase 5.W).
* Router dashboard (Phase 7.R).
* vLLM serving (Phase 9 inference cluster).
* Youtab-1 model wiring (Stage 4 of training plan).
