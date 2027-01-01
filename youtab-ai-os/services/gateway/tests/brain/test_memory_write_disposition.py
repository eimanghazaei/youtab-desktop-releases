"""The journal must report what memory actually did, not what it attempted.

``memory_written`` used to be set from control flow: if ``remember_turn``
raised nothing, the turn recorded ``memory_written=true`` and ``completed``.
``MemoryBus.remember`` returns normally when selective-memory policy *drops*
the write at the importance gate, so a turn whose memory was never stored
recorded permanent, immutable success — and because the column is terminal on
``brain_run``, no later process could correct it.

The subject here is that receipt. Writes go through a real
:class:`MemoryBus` over a real :class:`MemoryStore` and real ORM models, with
a controllable — but genuinely real — importance scorer, so the drop under
test is the production gate rather than a mocked branch.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import pytest
from app.brain.contracts import (
    BrainOutcome,
    BrainRequest,
    BrainResult,
    DegradationReason,
    MemoryNamespace,
    MemoryWriteDisposition,
    Principal,
)
from app.brain.journal import BrainJournal
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain
from app.db.brain_models import BrainRun
from app.memory.bus import MemoryBus
from app.memory.embeddings import HashFallbackProvider
from app.memory.models import Base as MemoryBase
from app.memory.models import MemoryEpisodic
from app.memory.store import MemoryStore
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

pytestmark = pytest.mark.asyncio


@dataclass
class TaggedImportance:
    """A real ``ImportanceScorer`` whose verdict a test can steer.

    Real in the sense that matters: it implements the protocol the bus calls
    and its output flows through the production importance gate in
    ``MemoryBus.remember``. What is controlled is the score, not the gate.
    """

    name: str = "tagged"
    default: float = 9.0
    #: Tag → score. ``"user"`` and ``"assistant"`` mark the two sides of a
    #: turn, so a test can persist one and drop the other.
    by_tag: dict[str, float] = field(default_factory=dict)

    def score(self, event) -> float:
        for tag in getattr(event, "tags", ()) or ():
            if tag in self.by_tag:
                return self.by_tag[tag]
        return self.default


@pytest.fixture()
def memory_session_factory():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool, future=True
    )
    # The whole memory schema, not just the episodic table: a dropped write
    # still emits an audit row, and a persisted one still emits an outbox row.
    # Creating a subset would make the production write path fail for a reason
    # that has nothing to do with what is being tested.
    MemoryBase.metadata.create_all(engine)
    return sessionmaker(bind=engine, future=True)


def _bus(memory_session_factory, importance: TaggedImportance) -> MemoryBus:
    return MemoryBus(
        store=MemoryStore(session_factory=memory_session_factory),
        embeddings=HashFallbackProvider(dim=64),
        importance=importance,
    )


def _namespace() -> MemoryNamespace:
    return MemoryNamespace(tenant_id="t1", user_id="u1", surface="chat")


async def _remember(bus, *, utterance="the user asked something", response="the answer"):
    return await BrainMemory(bus=bus).remember_turn(
        namespace=_namespace(),
        brain_run_id=f"run-{uuid.uuid4().hex[:8]}",
        utterance=utterance,
        response=response,
        engine_ref="ollama:qwen",
        outcome="completed",
    )


# ---------------------------------------------------------------------------
# Each disposition, from the real gate.
# ---------------------------------------------------------------------------


async def test_a_fully_persisted_turn_reports_persisted(memory_session_factory):
    bus = _bus(memory_session_factory, TaggedImportance(default=9.0))

    disposition, degradation = await _remember(bus)

    assert disposition is MemoryWriteDisposition.PERSISTED
    assert degradation is None
    assert disposition.is_fully_persisted is True

    with memory_session_factory() as db:
        assert db.query(MemoryEpisodic).count() == 2


async def test_low_importance_does_not_drop_an_authorized_turn(memory_session_factory):
    """Importance ranks recall; it is not durable-write authority."""

    bus = _bus(memory_session_factory, TaggedImportance(default=0.1))

    disposition, degradation = await _remember(bus)

    assert disposition is MemoryWriteDisposition.PERSISTED
    assert disposition.is_fully_persisted is True
    assert degradation is None

    with memory_session_factory() as db:
        rows = db.query(MemoryEpisodic).all()
        assert len(rows) == 2
        assert {row.importance for row in rows} == {0.1}


async def test_mixed_importance_scores_still_persist_the_whole_turn(memory_session_factory):
    bus = _bus(
        memory_session_factory,
        TaggedImportance(default=9.0, by_tag={"assistant": 0.1}),
    )

    disposition, degradation = await _remember(bus)

    assert disposition is MemoryWriteDisposition.PERSISTED
    assert disposition.is_fully_persisted is True
    assert degradation is None

    with memory_session_factory() as db:
        rows = db.query(MemoryEpisodic).all()
        assert len(rows) == 2
        assert {row.importance for row in rows} == {0.1, 9.0}


async def test_an_actual_storage_failure_still_reports_unavailable(memory_session_factory):
    """Policy drops must not have swallowed the genuine outage signal."""

    class Exploding(MemoryStore):
        def insert_episodic(self, **kwargs):
            raise RuntimeError("memory substrate unavailable")

    bus = MemoryBus(
        store=Exploding(session_factory=memory_session_factory),
        embeddings=HashFallbackProvider(dim=64),
        importance=TaggedImportance(default=9.0),
    )

    disposition, degradation = await _remember(bus)

    assert disposition is MemoryWriteDisposition.UNAVAILABLE
    assert degradation is DegradationReason.MEMORY_WRITE_UNAVAILABLE


async def test_second_write_failure_after_first_commit_reports_partial(memory_session_factory):
    """A committed utterance remains durable evidence when the response fails."""

    class SecondInsertFails(MemoryStore):
        calls = 0

        def insert_episodic(self, **kwargs):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("second memory write failed")
            return super().insert_episodic(**kwargs)

    bus = MemoryBus(
        store=SecondInsertFails(session_factory=memory_session_factory),
        embeddings=HashFallbackProvider(dim=64),
        importance=TaggedImportance(default=9.0),
    )

    disposition, degradation = await _remember(bus)

    assert disposition is MemoryWriteDisposition.PARTIAL
    assert degradation is DegradationReason.MEMORY_WRITE_PARTIAL
    with memory_session_factory() as db:
        rows = db.query(MemoryEpisodic).all()
        assert len(rows) == 1
        assert "user" in (rows[0].tags or [])


async def test_an_empty_response_only_intends_the_utterance(memory_session_factory):
    bus = _bus(memory_session_factory, TaggedImportance(default=9.0))

    disposition, degradation = await _remember(bus, response="")

    assert disposition is MemoryWriteDisposition.PERSISTED
    assert degradation is None

    with memory_session_factory() as db:
        assert db.query(MemoryEpisodic).count() == 1


async def test_nothing_to_write_reports_not_attempted(memory_session_factory):
    bus = _bus(memory_session_factory, TaggedImportance(default=9.0))

    disposition, degradation = await _remember(bus, utterance="   ", response="")

    assert disposition is MemoryWriteDisposition.NOT_ATTEMPTED
    assert disposition.is_fully_persisted is False
    assert degradation is None


async def test_a_missing_receipt_is_not_treated_as_persistence(memory_session_factory):
    """Fail closed. An absent receipt proves nothing about durability.

    This is what stops a test double from asserting success it never
    delivered — the exact way the original defect stayed invisible.
    """

    class ReceiptlessBus:
        async def remember(self, event):
            return None

    disposition, degradation = await BrainMemory(bus=ReceiptlessBus()).remember_turn(
        namespace=_namespace(),
        brain_run_id="run-receiptless",
        utterance="hello",
        response="hi",
        engine_ref=None,
        outcome="completed",
    )

    assert disposition is not MemoryWriteDisposition.PERSISTED
    assert disposition.is_fully_persisted is False


async def test_required_workspace_absence_degrades_without_unscoped_bus_work():
    """Chat may continue, but Memory must never fall back to principal-only scope."""

    class ForbiddenBus:
        async def recall(self, _query):
            raise AssertionError("unscoped recall must not reach the Bus")

        async def remember(self, _event):
            raise AssertionError("unscoped write must not reach the Bus")

    memory = BrainMemory(bus=ForbiddenBus())
    namespace = MemoryNamespace(
        tenant_id="t1",
        user_id="u1",
        surface="chat",
        workspace_required=True,
    )

    page = await memory.recall_page(namespace=namespace, query_text="continue my project")
    disposition, degradation = await memory.remember_turn(
        namespace=namespace,
        brain_run_id="run-no-workspace",
        utterance="continue my project",
        response="continuing without memory would be named",
        engine_ref=None,
        outcome="completed",
    )

    assert page.memories == ()
    assert page.degradation is DegradationReason.MEMORY_RECALL_UNAVAILABLE
    assert disposition is MemoryWriteDisposition.UNAVAILABLE
    assert degradation is DegradationReason.MEMORY_WRITE_UNAVAILABLE


# ---------------------------------------------------------------------------
# The immutable row cannot disagree with the receipt.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scorer",
    [
        TaggedImportance(default=9.0),
        TaggedImportance(default=0.1),
        TaggedImportance(default=9.0, by_tag={"assistant": 0.1}),
    ],
    ids=["high-importance", "low-importance", "mixed-importance"],
)
async def test_the_brain_run_row_records_the_true_disposition(
    memory_session_factory, brain_session_factory, scorer
):
    """The terminal journal agrees every authorized write persisted."""

    brain = SimorghBrain(
        memory=BrainMemory(bus=_bus(memory_session_factory, scorer)),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=brain_session_factory),
    )
    request = BrainRequest(
        request_id=f"req-{uuid.uuid4().hex[:8]}",
        principal=Principal(tenant_id="t1", user_id="u1", surface="chat"),
        utterance="remember this exchange",
        thread_id="thread-1",
    )

    turn = brain.begin(request)
    await turn.prepare()
    result = await turn.complete("here is the answer")

    assert result.memory_disposition is MemoryWriteDisposition.PERSISTED
    assert result.memory_written is True

    with brain_session_factory() as db:
        row = db.get(BrainRun, result.brain_run_id)
        assert row is not None
        assert row.memory_disposition == MemoryWriteDisposition.PERSISTED.value
        assert bool(row.memory_written) is True


async def test_small_talk_is_durable_but_can_rank_low(
    memory_session_factory, brain_session_factory
):
    """Low ranking value cannot silently become lifecycle deletion."""

    brain = SimorghBrain(
        memory=BrainMemory(bus=_bus(memory_session_factory, TaggedImportance(default=0.1))),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=brain_session_factory),
    )
    request = BrainRequest(
        request_id="req-smalltalk",
        principal=Principal(tenant_id="t1", user_id="u1", surface="chat"),
        utterance="ok thanks",
        thread_id="thread-1",
    )

    turn = brain.begin(request)
    await turn.prepare()
    result = await turn.complete("you're welcome")

    assert result.outcome is BrainOutcome.COMPLETED
    assert result.memory_disposition is MemoryWriteDisposition.PERSISTED
    assert result.memory_written is True


# ---------------------------------------------------------------------------
# Structural: the contradiction is unconstructable.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "disposition",
    [
        MemoryWriteDisposition.SKIPPED_BY_POLICY,
        MemoryWriteDisposition.PARTIAL,
        MemoryWriteDisposition.UNAVAILABLE,
        MemoryWriteDisposition.NOT_ATTEMPTED,
    ],
)
async def test_memory_written_cannot_be_true_without_full_persistence(disposition):
    """The guard that stops the defect being reintroduced by a future caller.

    Without it, somebody re-deriving the flag from control flow would once
    again write a permanent lie into an immutable row; with it, the object
    refuses to build before anything reaches the database.
    """

    with pytest.raises(ValueError, match="memory_written"):
        BrainResult(
            brain_run_id="run-1",
            outcome=BrainOutcome.COMPLETED,
            memory_written=True,
            memory_disposition=disposition,
        )


async def test_memory_written_cannot_be_false_when_fully_persisted():
    with pytest.raises(ValueError, match="memory_written"):
        BrainResult(
            brain_run_id="run-1",
            outcome=BrainOutcome.COMPLETED,
            memory_written=False,
            memory_disposition=MemoryWriteDisposition.PERSISTED,
        )


async def test_a_write_outage_during_a_failed_turn_is_still_traced(
    memory_session_factory, brain_session_factory
):
    """Two things went wrong; the trace must show both.

    The turn stays FAILED — the engine failure is what it is about — but a
    memory outage on top of it used to be discarded entirely, leaving an
    operator no signal that continuity had also been lost.
    """

    from app.brain.errors import EngineUnreachable
    from app.db.brain_models import BrainTraceEventRow

    class Exploding(MemoryStore):
        def insert_episodic(self, **kwargs):
            raise RuntimeError("memory substrate unavailable")

    brain = SimorghBrain(
        memory=BrainMemory(
            bus=MemoryBus(
                store=Exploding(session_factory=memory_session_factory),
                embeddings=HashFallbackProvider(dim=64),
                importance=TaggedImportance(default=9.0),
            )
        ),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=brain_session_factory),
    )
    request = BrainRequest(
        request_id="req-failed-and-lost",
        principal=Principal(tenant_id="t1", user_id="u1", surface="chat"),
        utterance="this turn fails twice",
        thread_id="thread-1",
    )

    turn = brain.begin(request)
    await turn.prepare()
    result = await turn.fail(EngineUnreachable("engine down"))

    assert result.outcome is BrainOutcome.FAILED
    assert result.memory_disposition is MemoryWriteDisposition.UNAVAILABLE
    assert result.memory_written is False

    with brain_session_factory() as db:
        steps = [
            row.step
            for row in db.query(BrainTraceEventRow)
            .filter(BrainTraceEventRow.brain_run_id == result.brain_run_id)
            .all()
        ]
    assert "memory_write_failed" in steps, f"the memory outage left no trace; steps were {steps}"
