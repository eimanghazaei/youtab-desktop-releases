"""``SimorghBrain`` drives a complete turn (ADR-0038 §1, §5).

The properties under test are the ones the audit found missing: that recall
happens *before* inference and reaches the engine-visible context, that a
memory outage is a named degradation rather than silence, and that every exit
path closes the turn with one of four outcomes.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from app.brain.contracts import (
    BrainOutcome,
    BrainRequest,
    DegradationReason,
    FailureKind,
    Principal,
)
from app.brain.errors import EngineUnreachable
from app.brain.journal import (
    STEP_ENGINE_SELECTED,
    STEP_MEMORY_RECALL_FAILED,
    STEP_MEMORY_RECALLED,
    STEP_MEMORY_WRITTEN,
    STEP_RUN_CLOSED,
    STEP_RUN_OPENED,
    BrainJournal,
    load_trace,
)
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain
from app.memory.types import RecallContinuation

from .conftest import make_hit


def _request(utterance: str = "remind me what we chose for storage") -> BrainRequest:
    return BrainRequest(
        request_id="req-1",
        principal=Principal(tenant_id="t1", user_id="u1", surface="chat"),
        utterance=utterance,
        thread_id="thread-1",
        language="en",
    )


def _brain(fake_bus, brain_session_factory) -> SimorghBrain:
    return SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=brain_session_factory),
    )


def _decision(brain):
    from app.brain.contracts import BrainDecision

    return BrainDecision(
        engine_ref="ollama:qwen_coder_7b",
        sovereignty_class="local",
        selection_reason="test",
    )


# ---------------------------------------------------------------------------
# Recall reaches inference.
# ---------------------------------------------------------------------------


async def test_recall_runs_before_inference_and_enters_the_context(fake_bus, brain_session_factory):
    fake_bus.hits = [make_hit("we chose Postgres with a Qdrant mirror")]
    turn = _brain(fake_bus, brain_session_factory).begin(_request())

    context = await turn.prepare(directives=("be concise",), history_message_count=4)

    assert fake_bus.recall_calls, "recall must have run"
    assert context.recall_count == 1
    assert "Qdrant mirror" in context.recalled[0].content


async def test_recalled_memory_is_rendered_for_the_engine(fake_bus, brain_session_factory):
    """The audit's central finding: recall that never reaches the model.

    The legacy chat handler assigned ``search_memory(...)`` to a local, echoed
    it in the response body and passed the bare message to the provider. Here
    the recalled text must be in the block that becomes an engine-visible
    message.
    """

    fake_bus.hits = [make_hit("the migration window is Sunday 02:00 UTC")]
    turn = _brain(fake_bus, brain_session_factory).begin(_request())
    await turn.prepare()

    block = turn.recalled_block()
    assert "Sunday 02:00 UTC" in block
    assert block.strip(), "a non-empty recall must produce a non-empty block"


async def test_brain_continuation_reaches_a_later_ranked_page(fake_bus, brain_session_factory):
    first = make_hit("first bounded page")
    later = make_hit("evidence outside the first retrieval window")
    cursor = RecallContinuation(
        query_fingerprint="b" * 64,
        episodic_exhausted=True,
        reflective_exhausted=True,
    )

    async def paged_recall(query):
        fake_bus.recall_calls.append(query)
        if query.continuation is None:
            return SimpleNamespace(hits=[first], continuation=cursor)
        return SimpleNamespace(hits=[later], continuation=None)

    fake_bus.recall = paged_recall
    turn = _brain(fake_bus, brain_session_factory).begin(_request("project history"))

    context = await turn.prepare(recall_limit=1)
    additional = await turn.recall_more()

    assert context.recalled[0].content == "first bounded page"
    assert additional[0].content == "evidence outside the first retrieval window"
    assert turn.context is not None
    assert [memory.content for memory in turn.context.recalled] == [
        "first bounded page",
        "evidence outside the first retrieval window",
    ]
    assert fake_bus.recall_calls[1].continuation == cursor
    assert turn.has_more_recall is False
    assert "outside the first retrieval window" in turn.recalled_block(
        memory_ids=(additional[0].memory_id,)
    )


async def test_brain_content_continuation_preserves_every_large_memory_window(
    fake_bus, brain_session_factory
):
    content = "WINDOW-ONE " + ("x" * 2_100) + " WINDOW-TWO " + ("y" * 2_100) + " WINDOW-THREE"
    fake_bus.hits = [make_hit(content)]
    turn = _brain(fake_bus, brain_session_factory).begin(_request("large memory"))
    context = await turn.prepare(recall_limit=1)
    memory_id = context.recalled[0].memory_id

    windows = [
        turn.continue_recalled_content(memory_id, max_chars=2_000),
        turn.continue_recalled_content(memory_id, max_chars=2_000),
        turn.continue_recalled_content(memory_id, max_chars=2_000),
    ]

    assert "chars=0:2000/" in windows[0]
    assert "chars=2000:4000/" in windows[1]
    assert "chars=4000:" in windows[2]
    assert "WINDOW-ONE" in windows[0]
    assert "WINDOW-TWO" in "".join(windows)
    assert "WINDOW-THREE" in windows[2]
    digests = {block.split("sha256=")[1].split()[0] for block in windows}
    assert len(digests) == 1, "all windows must retain one authoritative source digest"
    assert turn.continue_recalled_content(memory_id, max_chars=2_000) == ""


async def test_no_recall_produces_no_block(fake_bus, brain_session_factory):
    """Nothing stored yet must not cost every engine a wasted system message."""

    turn = _brain(fake_bus, brain_session_factory).begin(_request())
    await turn.prepare()
    assert turn.recalled_block() == ""


async def test_recall_scope_is_not_narrowed_by_the_engine(fake_bus, brain_session_factory):
    """The recall query carries the principal, never an engine or an agent."""

    turn = _brain(fake_bus, brain_session_factory).begin(_request())
    await turn.prepare()

    query = fake_bus.recall_calls[0]
    assert query.scope.tenant_id == "t1"
    assert query.scope.user_id == "u1"
    assert query.scope.agent_id is None, (
        "narrowing recall by actor would stop chat from seeing what the same "
        "user established elsewhere — one brain means one recall pool"
    )


# ---------------------------------------------------------------------------
# Outcomes.
# ---------------------------------------------------------------------------


async def test_a_clean_turn_completes_and_writes_both_sides(fake_bus, brain_session_factory):
    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())
    await turn.prepare()
    turn.decide(_decision(brain))

    result = await turn.complete("Postgres, with a Qdrant mirror.")

    assert result.outcome is BrainOutcome.COMPLETED
    assert result.memory_written is True
    assert result.degradations == ()
    assert len(fake_bus.written) == 2, "the question and the answer are both durable"


async def test_a_failed_recall_degrades_the_turn_with_a_name(fake_bus, brain_session_factory):
    fake_bus.fail_recall = True
    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())

    await turn.prepare()
    turn.decide(_decision(brain))
    result = await turn.complete("an answer without recalled context")

    assert result.outcome is BrainOutcome.DEGRADED
    assert DegradationReason.MEMORY_RECALL_UNAVAILABLE in result.degradations
    assert (
        STEP_MEMORY_RECALL_FAILED
        in load_trace(turn.brain_run_id, session_factory=brain_session_factory).steps()
    )


async def test_a_failed_memory_write_degrades_rather_than_disappearing(
    fake_bus, brain_session_factory
):
    """The precise silent-degradation shape ADR-0038 §5 forbids."""

    fake_bus.fail_write = True
    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())
    await turn.prepare()
    turn.decide(_decision(brain))

    result = await turn.complete("answered, but nothing was remembered")

    assert result.outcome is BrainOutcome.DEGRADED
    assert DegradationReason.MEMORY_WRITE_UNAVAILABLE in result.degradations
    assert result.memory_written is False
    assert result.content, "the user still gets their answer"


async def test_a_policy_drop_never_emits_a_memory_written_step(fake_bus, brain_session_factory):
    fake_bus.drop_writes = True
    turn = _brain(fake_bus, brain_session_factory).begin(_request("ok thanks"))
    await turn.prepare()

    result = await turn.complete("you're welcome")

    trace = load_trace(turn.brain_run_id, session_factory=brain_session_factory)
    assert result.memory_written is False
    assert result.memory_disposition.value == "skipped_by_policy"
    assert STEP_MEMORY_WRITTEN not in trace.steps()


async def test_a_persisted_failed_turn_emits_memory_written(fake_bus, brain_session_factory):
    turn = _brain(fake_bus, brain_session_factory).begin(_request("preserve my failed request"))
    await turn.prepare()

    result = await turn.fail(EngineUnreachable("transport_error"))

    trace = load_trace(turn.brain_run_id, session_factory=brain_session_factory)
    assert result.memory_written is True
    assert STEP_MEMORY_WRITTEN in trace.steps()


async def test_an_engine_failure_closes_the_turn_as_failed(fake_bus, brain_session_factory):
    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())
    await turn.prepare()
    turn.decide(_decision(brain))

    result = await turn.fail(EngineUnreachable("transport_error", engine_ref="ollama:x"))

    assert result.outcome is BrainOutcome.FAILED
    assert result.failure_kind is FailureKind.ENGINE_UNREACHABLE
    assert result.content == ""


async def test_a_failed_turn_still_preserves_the_users_question(fake_bus, brain_session_factory):
    """User data is never coupled to engine success.

    The chat handler already commits the user row before dispatch for this
    reason; durable memory must follow the same rule or the two records
    disagree about what the user said.
    """

    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request("what is our rollback plan?"))
    await turn.prepare()

    await turn.fail(EngineUnreachable("transport_error"))

    contents = [e.content for e in fake_bus.written]
    assert "what is our rollback plan?" in contents


async def test_a_refusal_is_not_a_failure(fake_bus, brain_session_factory):
    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())
    await turn.prepare()

    result = await turn.refuse(
        FailureKind.ENGINE_UNREACHABLE, "youtab_chat/engine-temporarily-unavailable"
    )

    assert result.outcome is BrainOutcome.REFUSED


async def test_a_substituted_engine_is_a_named_degradation(fake_bus, brain_session_factory):
    """The user asked for one engine and another answered. They are told."""

    from app.brain.contracts import BrainDecision

    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())
    await turn.prepare()
    turn.decide(
        BrainDecision(
            engine_ref="ollama:fallback",
            sovereignty_class="local",
            selection_reason="governed_admission",
            substituted=True,
        )
    )

    result = await turn.complete("answered by a substitute")

    assert result.outcome is BrainOutcome.DEGRADED
    assert DegradationReason.ENGINE_SUBSTITUTED in result.degradations


async def test_a_turn_cannot_be_closed_twice(fake_bus, brain_session_factory):
    """Closing twice would let a failure be overwritten by a later success."""

    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())
    await turn.prepare()
    await turn.complete("first")

    with pytest.raises(RuntimeError, match="already closed"):
        await turn.complete("second")


# ---------------------------------------------------------------------------
# Trace.
# ---------------------------------------------------------------------------


async def test_the_full_turn_is_traced_in_order(fake_bus, brain_session_factory):
    fake_bus.hits = [make_hit("prior context")]
    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())
    await turn.prepare()
    turn.decide(_decision(brain))
    turn.note_engine_invoked()
    await turn.complete("done")

    steps = load_trace(turn.brain_run_id, session_factory=brain_session_factory).steps()
    assert steps[0] == STEP_RUN_OPENED
    assert STEP_MEMORY_RECALLED in steps
    assert STEP_ENGINE_SELECTED in steps
    assert steps[-1] == STEP_RUN_CLOSED
