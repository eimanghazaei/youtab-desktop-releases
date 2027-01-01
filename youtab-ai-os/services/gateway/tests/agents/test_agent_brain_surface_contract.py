"""ADR-0044 surface-contract proofs — the Agent bridge, exercised directly.

These are the offline half of the One-Brain surface connection: they drive the
real surface contracts (:mod:`app.brain.surfaces.contracts`) and the real Agent
and Voice bridges, with no database and no network. They prove the properties
that are about the *shape* of the connection rather than about durable state —
data-driven routing, provider-neutral engine provenance, stub inadmissibility,
a versioned contract, recall that is rendered rather than deleted, and an
engine-independent (therefore reversible) surface binding.

The durable, real-PostgreSQL half lives in ``test_agent_brain_shared_memory_pg``
and ``test_agent_brain_engine_swap_pg``: cross-surface recall, the durable turn,
scope isolation, and engine-swap continuity.
"""

from __future__ import annotations

import pytest
from app.brain.contracts import BRAIN_SCHEMA_VERSION, BrainIdentity, RecalledMemory
from app.brain.surfaces.agent_bridge import (
    AGENT_SELECTION_REASON,
    decision_for_agent,
    untrusted_recall_reference,
)
from app.brain.surfaces.contracts import (
    SurfaceAdmission,
    SurfaceAdmissionRefused,
    SurfaceKind,
    SurfaceScope,
    admit_surface,
)
from app.brain.surfaces.voice_bridge import (
    VOICE_SELECTION_REASON,
    brain_request_for_voice,
    decision_for_voice,
)
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from pydantic import ValidationError

ENGINE_A = ModelIdentity(provider="ollama", family=ModelFamily.QWEN, variant="qwen2.5-coder:14b")
ENGINE_B = ModelIdentity(provider="vllm", family=ModelFamily.LLAMA, variant="llama3_70b")


class _RealEngine:
    """A stand-in that positively declares it performs inference."""

    performs_inference = True
    model_identity = ENGINE_A


class _NonInferenceStub:
    """The production non-inference stub — declares it does NOT reason."""

    performs_inference = False


# ---------------------------------------------------------------------------
# ND-05 — surface routing is data-driven, not a per-surface business branch.
# ---------------------------------------------------------------------------


def test_nd05_surface_routing_is_data_driven_not_branched() -> None:
    """Every surface routes on its ``SurfaceKind`` value and the trusted scope.

    A new surface is a new enum member plus its adapter — never an
    ``if surface == "voice"`` chain. The proof: the *same* scope, projected onto
    each member of the closed surface set, yields a principal whose surface is
    exactly that member's value and whose namespace key differs only by it. No
    surface name is special-cased; the value carries the routing.
    """

    scope = SurfaceScope.for_authenticated(tenant_id="_public", user_id="u_router")

    principals = {kind: scope.principal(surface=kind) for kind in SurfaceKind}

    # One member per declared surface, and each principal's surface is precisely
    # the enum value — the routing key — not a branch chosen elsewhere.
    assert {kind.value for kind in SurfaceKind} == {"chat", "agent", "voice"}
    for kind, principal in principals.items():
        assert principal.surface == kind.value
        assert principal.tenant_id == "_public"
        assert principal.user_id == "u_router"

    # The namespace differs across surfaces only in the surface component; the
    # continuity key (tenant, user) is identical, which is what makes routing a
    # function of data rather than of a hand-written per-surface path.
    from app.brain.contracts import MemoryNamespace

    namespaces = {k: MemoryNamespace.for_principal(p) for k, p in principals.items()}
    tenants_users = {(n.tenant_id, n.user_id) for n in namespaces.values()}
    assert len(tenants_users) == 1
    assert len({n.surface for n in namespaces.values()}) == len(SurfaceKind)


# ---------------------------------------------------------------------------
# ND-07 — the engine decision is provider-neutral provenance.
# ---------------------------------------------------------------------------


def test_nd07_the_engine_decision_is_provider_neutral_provenance() -> None:
    """A swap changes only ``engine_ref`` provenance; nothing branches on it.

    ``decision_for_agent`` and ``decision_for_voice`` record the resolved engine
    as an opaque ``provider:variant`` string with a stable, surface-specific
    reason. Two different providers produce two different refs and the *same*
    reason — so no provider name is a behavioural branch, and the surface is
    identifiable without parsing the engine.
    """

    a = decision_for_agent(identity=ENGINE_A, sovereignty_class="local")
    b = decision_for_agent(identity=ENGINE_B, sovereignty_class="cloud")

    assert a.engine_ref == "ollama:qwen2.5-coder:14b"
    assert b.engine_ref == "vllm:llama3_70b"
    # The reason is stable across the swap — the decision is provenance, not a
    # per-provider code path.
    assert a.selection_reason == b.selection_reason == AGENT_SELECTION_REASON

    # Voice carries its own stable reason, distinct from the agent's, and the
    # same neutral engine_ref shape.
    v = decision_for_voice(identity=ENGINE_A, sovereignty_class="local")
    assert v.selection_reason == VOICE_SELECTION_REASON
    assert v.engine_ref == "ollama:qwen2.5-coder:14b"
    assert v.selection_reason != a.selection_reason


# ---------------------------------------------------------------------------
# ND-08 — a non-inference stub cannot be admitted on a surface path.
# ---------------------------------------------------------------------------


def test_nd08_a_non_inference_stub_is_not_admitted_on_a_surface_path() -> None:
    """Admission is inference-gated; the production stub can never answer.

    A real engine adapter is admitted and its record names the surface and the
    engine as provenance. The non-inference stub — the canned-echo that served
    production before #355 — is refused before it can reason on any surface, so
    a surface can never present a placeholder as if it had thought.
    """

    scope = SurfaceScope.for_authenticated(tenant_id="_public", user_id="u_admit")

    admission = admit_surface(
        surface=SurfaceKind.AGENT,
        scope=scope,
        engine_adapter=_RealEngine(),
        engine_ref="ollama:qwen2.5-coder:14b",
    )
    assert isinstance(admission, SurfaceAdmission)
    assert admission.surface is SurfaceKind.AGENT
    assert admission.engine_ref == "ollama:qwen2.5-coder:14b"

    with pytest.raises(SurfaceAdmissionRefused) as caught:
        admit_surface(
            surface=SurfaceKind.AGENT,
            scope=scope,
            engine_adapter=_NonInferenceStub(),
        )
    assert caught.value.surface == "agent"
    # And the voice surface is gated by the identical rule — the stub is refused
    # there too, so the gate is a property of the boundary, not of one adapter.
    with pytest.raises(SurfaceAdmissionRefused):
        admit_surface(
            surface=SurfaceKind.VOICE,
            scope=scope,
            engine_adapter=_NonInferenceStub(),
        )


# ---------------------------------------------------------------------------
# ND-10 — the surface-request contract is versioned.
# ---------------------------------------------------------------------------


def test_nd10_the_surface_contract_is_versioned() -> None:
    """Every surface shape carries the Brain schema version, so a new surface
    extends the contract instead of forking it.

    ``SurfaceScope`` and ``SurfaceAdmission`` both stamp ``schema_version``, and
    a Brain request built for any surface carries the same version. A consumer
    can gate on it; a new surface is a new ``SurfaceKind`` on the *same* version,
    which is what ``brain_request_for_voice`` — the second surface written
    against this contract — demonstrates without a rewrite.
    """

    scope = SurfaceScope.for_authenticated(tenant_id="_public", user_id="u_ver")
    admission = admit_surface(surface=SurfaceKind.VOICE, scope=scope, engine_adapter=_RealEngine())
    assert scope.schema_version == BRAIN_SCHEMA_VERSION
    assert admission.schema_version == BRAIN_SCHEMA_VERSION

    request = brain_request_for_voice(
        request_id="r-ver", scope=scope, call_id="call-ver", utterance="hello"
    )
    assert request.schema_version == BRAIN_SCHEMA_VERSION
    assert request.principal.surface == SurfaceKind.VOICE.value


# ---------------------------------------------------------------------------
# ND-11 — the bridge renders recalled memory rather than deleting it.
# ---------------------------------------------------------------------------


def test_nd11_the_bridge_renders_recall_without_deleting_it() -> None:
    """``untrusted_recall_reference`` keeps every recalled row, sanitised.

    A surface adapter may reshape recall for its strategy but may not drop it to
    hit a latency target. Given three recalled memories, the reference the agent
    receives has all three, each carrying its id/kind/score/importance and a
    sanitised ``content`` — the memory reaches reasoning, it is not deleted.
    """

    recalled = (
        RecalledMemory(
            memory_id="m1",
            kind="episodic",
            content="the window is Sunday",
            score=0.9,
            importance=0.5,
        ),
        RecalledMemory(
            memory_id="m2", kind="reflective", content="prefers Persian", score=0.8, importance=0.6
        ),
        RecalledMemory(
            memory_id="m3", kind="episodic", content="lives in Tehran", score=0.7, importance=0.4
        ),
    )

    reference = untrusted_recall_reference(recalled)

    assert [row["id"] for row in reference] == ["m1", "m2", "m3"]
    assert all(
        set(row) >= {"id", "kind", "content", "score", "importance", "trusted"} for row in reference
    )
    assert reference[0]["content"] == "the window is Sunday"
    assert reference[1]["kind"] == "reflective"


# ---------------------------------------------------------------------------
# ND-12 — the surface binding carries no engine, so it is reversible.
# ---------------------------------------------------------------------------


def test_nd12_the_agent_surface_carries_no_engine_binding_so_it_is_reversible() -> None:
    """The identity and namespace a surface enters under are engine-independent.

    Reversibility rests on this: because a surface's Brain identity is Simorgh
    and its namespace is a function of the principal — never of the engine — a
    surface can be returned to its prior path (or its engine swapped) without
    corrupting Brain authority or partitioning memory. The ``BrainIdentity``
    contract refuses an engine binding by construction, and the request a
    surface builds carries only the trusted scope, no engine.
    """

    scope = SurfaceScope.for_authenticated(tenant_id="_public", user_id="u_rev")
    request = brain_request_for_voice(
        request_id="r-rev", scope=scope, call_id="call-rev", utterance="anything"
    )

    identity = BrainIdentity()
    assert identity.bound_to_engine is None
    assert identity.bound_to_tier is None
    # The request body a surface hands the Brain names no engine, tier or
    # provider anywhere — only the trusted scope and the utterance.
    dumped = request.model_dump(mode="json")
    assert "engine" not in str(dumped).lower()
    assert dumped["principal"]["tenant_id"] == "_public"

    # And an engine binding is unconstructable, not merely absent.
    with pytest.raises(ValidationError):
        BrainIdentity(bound_to_engine="ollama:qwen")  # type: ignore[arg-type]
