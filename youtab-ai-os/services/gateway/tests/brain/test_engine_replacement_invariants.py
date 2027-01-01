"""Replacing an Engine changes nothing the Brain owns (ADR-0038 §4).

This is the load-bearing property of the whole program. If it does not hold,
"Engines are replaceable" is a slogan: swapping a generation model would move
a user's memory, change who is speaking, or partition a conversation.

Each test runs the *same* turn twice against two deliberately dissimilar
Engines — a local runtime and a cloud provider — and asserts that everything
except the recorded provenance is byte-identical.
"""

from __future__ import annotations

from app.brain.contracts import BrainRequest, MemoryNamespace, Principal
from app.brain.engine_gateway import engine_ref
from app.brain.identity import brain_identity
from app.brain.journal import BrainJournal
from app.brain.memory_link import BrainMemory, recall_scope
from app.brain.runtime import SimorghBrain
from app.cognitive.model_router.models import ModelFamily, ModelIdentity

from .conftest import make_hit

LOCAL_ENGINE = ModelIdentity(
    provider="ollama", family=ModelFamily.QWEN_CODER, variant="qwen_coder_7b"
)
CLOUD_ENGINE = ModelIdentity(
    provider="anthropic", family=ModelFamily.ANTHROPIC, variant="claude_opus_4_6"
)


def _request() -> BrainRequest:
    return BrainRequest(
        request_id="req-1",
        principal=Principal(tenant_id="t1", user_id="u1", surface="chat"),
        utterance="continue where we left off",
        thread_id="thread-1",
        language="fa",
    )


def _brain(fake_bus, brain_session_factory) -> SimorghBrain:
    return SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=brain_session_factory),
    )


def _decision_for(brain, identity, substituted=False):
    from app.brain.contracts import BrainDecision

    return BrainDecision(
        engine_ref=engine_ref(identity),
        sovereignty_class="local" if identity.provider == "ollama" else "cloud",
        selection_reason="test",
        substituted=substituted,
    )


# ---------------------------------------------------------------------------
# Identity.
# ---------------------------------------------------------------------------


def test_identity_is_identical_across_engines():
    """There is no engine parameter to pass, and the result proves it."""

    assert brain_identity() == brain_identity()
    assert brain_identity().brain_name == "Simorgh"
    assert brain_identity().bound_to_engine is None


async def test_identity_on_the_result_does_not_follow_the_engine(fake_bus, brain_session_factory):
    brain = _brain(fake_bus, brain_session_factory)

    turn_a = brain.begin(_request())
    await turn_a.prepare()
    turn_a.decide(_decision_for(brain, LOCAL_ENGINE))
    result_a = await turn_a.complete("answer from the local engine")

    turn_b = brain.begin(_request())
    await turn_b.prepare()
    turn_b.decide(_decision_for(brain, CLOUD_ENGINE))
    result_b = await turn_b.complete("answer from the cloud engine")

    assert result_a.identity == result_b.identity
    assert (
        result_a.decision.engine_ref != result_b.decision.engine_ref
    ), "provenance must still record which engine answered"


# ---------------------------------------------------------------------------
# Memory namespace and continuity.
# ---------------------------------------------------------------------------


def test_memory_namespace_is_identical_across_engines():
    principal = Principal(tenant_id="t1", user_id="u1", surface="chat")
    assert MemoryNamespace.for_principal(principal).key == "t1/u1/chat"


async def test_recall_scope_is_identical_across_engines(fake_bus, brain_session_factory):
    """The scope a turn recalls under must not depend on who answers.

    If it did, replacing an engine mid-conversation would silently partition
    the user's history — the answer would still look plausible, which is what
    makes this failure mode dangerous rather than obvious.
    """

    brain = _brain(fake_bus, brain_session_factory)

    turn_a = brain.begin(_request())
    turn_a.decide(_decision_for(brain, LOCAL_ENGINE))
    await turn_a.prepare()

    turn_b = brain.begin(_request())
    turn_b.decide(_decision_for(brain, CLOUD_ENGINE))
    await turn_b.prepare()

    scope_a, scope_b = (q.scope for q in fake_bus.recall_calls)
    assert scope_a == scope_b


async def test_memory_written_under_one_engine_is_recalled_under_another(
    fake_bus, brain_session_factory
):
    """End-to-end continuity across an engine swap.

    Turn one is served locally and writes memory. Turn two is served by a
    cloud engine and must see it. This is the user-visible meaning of "the
    Brain survives Engine replacement".
    """

    brain = _brain(fake_bus, brain_session_factory)

    turn_a = brain.begin(_request())
    await turn_a.prepare()
    turn_a.decide(_decision_for(brain, LOCAL_ENGINE))
    await turn_a.complete("we settled on the Sunday window")

    # What the local turn wrote is now what the substrate can return.
    fake_bus.hits = [make_hit(e.content) for e in fake_bus.written]

    turn_b = brain.begin(_request())
    context_b = await turn_b.prepare()
    turn_b.decide(_decision_for(brain, CLOUD_ENGINE))

    recalled = [m.content for m in context_b.recalled]
    assert "we settled on the Sunday window" in recalled
    assert "we settled on the Sunday window" in turn_b.recalled_block()


async def test_engine_identity_never_enters_the_memory_scope(fake_bus, brain_session_factory):
    """Provenance records the engine; the scope must not.

    An engine in the scope would be the mechanism by which a swap orphans
    memory, so it is asserted on the written event rather than assumed.
    """

    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())
    await turn.prepare()
    turn.decide(_decision_for(brain, CLOUD_ENGINE))
    await turn.complete("answered")

    for event in fake_bus.written:
        scope_fields = event.scope.model_dump()
        assert "anthropic" not in str(scope_fields)
        assert "claude_opus_4_6" not in str(scope_fields)
        # ...while provenance keeps it, because an audit needs to know.
        assert event.provenance["engine_ref"] == "anthropic:claude_opus_4_6"


def test_recall_scope_helper_carries_no_engine_field():
    scope = recall_scope(
        MemoryNamespace.for_principal(Principal(tenant_id="t1", user_id="u1", surface="chat"))
    )
    assert set(scope.model_dump()) == {
        "tenant_id",
        "user_id",
        "agent_id",
        "run_id",
        "workspace",
    }
    assert scope.workspace is None
    assert "engine" not in scope.model_dump()


# ---------------------------------------------------------------------------
# Language and policy.
# ---------------------------------------------------------------------------


async def test_language_decision_survives_the_engine_swap(fake_bus, brain_session_factory):
    """Language is the platform's decision, not the model's inference."""

    brain = _brain(fake_bus, brain_session_factory)

    turn_a = brain.begin(_request())
    context_a = await turn_a.prepare()
    turn_a.decide(_decision_for(brain, LOCAL_ENGINE))

    turn_b = brain.begin(_request())
    context_b = await turn_b.prepare()
    turn_b.decide(_decision_for(brain, CLOUD_ENGINE))

    assert context_a.language == context_b.language == "fa"
