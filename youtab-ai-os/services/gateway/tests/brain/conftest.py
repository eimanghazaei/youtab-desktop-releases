"""Fixtures for the Simorgh Brain suite (ADR-0038).

Two deliberate choices:

* **A real SQLite database, not a mocked session.** The journal's whole claim
  is that a step reaches storage when it is appended rather than at the end of
  the turn. A mock would record the call and prove nothing; the crash tests
  need to read back what actually committed.

* **A fake MemoryBus, not the real one.** The real bus constructs an embedding
  provider and expects the full memory schema. These tests are about the
  Brain's contract with memory — that recall happens before inference, that a
  failure becomes a named degradation — not about retrieval quality, which is
  CP-02/CP-03's subject.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import pytest
from app.db.brain_models import BrainRun, BrainTraceEventRow
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture()
def brain_session_factory():
    """In-memory SQLite carrying only the two Brain tables.

    A file-less database per test keeps runs isolated. ``StaticPool`` +
    ``check_same_thread=False`` for the reason ``app/db/database.py``
    documents: without them every thread gets its own private in-memory
    database, so a table created in the fixture is invisible to anything
    running elsewhere. Nothing in this file crosses threads today, but the
    integration suite does, and a fixture that only works single-threaded is
    the kind of brittleness that fails later and for a confusing reason.
    """

    engine = create_engine(
        "sqlite://",
        future=True,
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    BrainRun.__table__.create(engine)
    BrainTraceEventRow.__table__.create(engine)
    return sessionmaker(bind=engine, future=True)


# ---------------------------------------------------------------------------
# Fake memory substrate.
# ---------------------------------------------------------------------------


@dataclass
class FakeHit:
    id: uuid.UUID
    kind: Any
    content: str
    score: float
    importance: float


@dataclass
class _Kind:
    value: str


@dataclass
class FakeRecallResult:
    hits: list[FakeHit]


@dataclass
class FakeRememberReceipt:
    """The shape ``MemoryBus.remember`` actually returns.

    Mirrors ``app.memory.types.RememberResult`` in the only respect the Brain
    reads: whether the importance gate dropped the write.
    """

    dropped: bool = False


@dataclass
class FakeMemoryBus:
    """Records what the Brain asked for and what it wrote.

    ``fail_recall`` / ``fail_write`` let a test assert that a substrate outage
    becomes a *named* degradation rather than a silent one — the single
    behaviour that separates ADR-0038's memory contract from the previous
    "assign it to a variable and never use it" arrangement.
    """

    hits: list[FakeHit] = field(default_factory=list)
    fail_recall: bool = False
    fail_write: bool = False
    #: Selective-memory policy declines every write (importance below the
    #: threshold, no force_persist). Distinct from ``fail_write``: nothing is
    #: broken, and the Brain must not report an outage.
    drop_writes: bool = False
    #: Decline only writes carrying one of these tags, so a test can persist
    #: one side of the exchange and drop the other.
    drop_tags: tuple[str, ...] = ()
    recall_calls: list[Any] = field(default_factory=list)
    written: list[Any] = field(default_factory=list)

    async def recall(self, query):
        self.recall_calls.append(query)
        if self.fail_recall:
            raise RuntimeError("memory substrate unavailable")
        return FakeRecallResult(hits=list(self.hits))

    async def remember(self, event):
        """Return a receipt shaped like the real bus's ``RememberResult``.

        Returning ``None`` here is what let the Brain infer success from "no
        exception was raised". The real bus always returns a receipt carrying
        ``dropped``, so the double must too — otherwise the fake is weaker
        than production and the tests prove durability nothing provided.

        ``drop_writes`` reproduces the selective-memory gate declining a write
        without failing, which is the case the boolean could not express.
        """

        if self.fail_write:
            raise RuntimeError("memory substrate unavailable")
        dropped = self._should_drop(event)
        if not dropped:
            self.written.append(event)
        return FakeRememberReceipt(dropped=dropped)

    def _should_drop(self, event) -> bool:
        if self.drop_writes:
            return True
        tags = tuple(getattr(event, "tags", ()) or ())
        return any(tag in self.drop_tags for tag in tags)


def make_hit(content: str, *, kind: str = "episodic", score: float = 0.9) -> FakeHit:
    return FakeHit(
        id=uuid.uuid4(),
        kind=_Kind(kind),
        content=content,
        score=score,
        importance=0.5,
    )


@pytest.fixture()
def fake_bus() -> FakeMemoryBus:
    return FakeMemoryBus()
