"""User isolation, proved against a real database rather than a fake.

The defect this file exists to prevent was invisible to every test that
preceded it, and the reason is worth stating: the Brain suite's
``FakeMemoryBus`` returns whatever hits a test hands it, and the chat suite's
``ContinuityBus`` filtered on ``(tenant_id, user_id)`` in Python. Production
did not. Both doubles were *stronger* than the thing they stood in for, so a
retrieval path that filtered on ``tenant_id`` alone passed a green suite.

Because every public signup is assigned the ``_public`` tenant
(``app/auth/oauth_service.py``), tenant-wide retrieval was platform-wide
retrieval: any consumer user's stored memories were eligible to be recalled
into any other consumer user's turn and sent to a cloud Engine.

So nothing here is mocked below the Brain. Real :class:`MemoryBus`, real
:class:`MemoryStore`, real ORM models, real SQL against PostgreSQL. The one
injected component is the importance scorer, and it is injected to make writes
*deterministic* rather than to change what is being measured — the subject is
the retrieval predicate, and a heuristic that silently dropped a fixture row
would make these tests lie in the safe direction.

The isolation cases here fail against the previous implementation, which is
what makes them evidence rather than description. **Three** are deliberate
controls that passed before and must keep passing:

* ``test_the_same_user_recalls_across_surfaces_and_engine_replacement`` and
  ``test_the_recall_scope_carries_the_user_and_no_engine`` — the obvious
  over-correction, scoping so tightly that a user stops reaching their own
  memories, would satisfy every other assertion in this file while destroying
  the continuity the Brain exists to provide;
* ``test_rows_from_another_tenant_are_never_returned`` — tenancy was already
  enforced, so this passes on both implementations. It is here because a fix
  that swapped one predicate for the other, rather than adding to it, would
  otherwise go unnoticed.

Naming only two of the three was itself a false claim, caught by adversarial
review; a control mislabelled as evidence overstates what the file proves.
"""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from app.brain.chat_bridge import with_recalled_memory
from app.brain.contracts import MemoryNamespace
from app.brain.memory_link import BrainMemory, format_recalled_block, recall_scope
from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.bus import MemoryBus
from app.memory.embeddings import HashFallbackProvider
from app.memory.models import Base as MemoryBase
from app.memory.models import MemoryAuthorityDecision, MemoryEpisodic, MemoryReflection
from app.memory.store import MemoryStore
from app.memory.types import EventSource, MemoryEvent, MemoryKind, MemoryScope, RecallQuery
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

_POSTGRES_URL = os.getenv("DATABASE_URL", "")
_IS_POSTGRES = _POSTGRES_URL.startswith(("postgresql://", "postgresql+psycopg2://"))
_SKIP_REASON = (
    "user isolation is enforced by a SQL predicate; proving it needs the real "
    "database that executes the predicate. CI runs this against PostgreSQL."
)

pytestmark = pytest.mark.skipif(not _IS_POSTGRES, reason=_SKIP_REASON)

#: The tenant every self-signup user lands in. Hard-coded deliberately: if
#: `_public_tenant_id()`'s default ever changes, this file should still be
#: testing the shared-tenant case that made the defect reachable.
PUBLIC_TENANT = "_public"

_ISOLATION_PREFIX = "iso-"


class _FixedImportance:
    """Scores every write above the persistence threshold.

    Not a weakening of the test: selective-memory policy is H1's subject, and
    a fixture row that the heuristic happened to drop would turn "B cannot see
    A's memory" into "A's memory was never written", which passes for the
    wrong reason.
    """

    name = "fixed-high"

    def score(self, event) -> float:
        return 9.0


@pytest.fixture()
def pg_bus():
    """A real MemoryBus over a real PostgreSQL schema."""

    engine = create_engine(_POSTGRES_URL, future=True)
    # Whole schema, checkfirst: in CI the migrations have already built these
    # tables, and the write path touches audit and outbox as well as the two
    # tables under test.
    MemoryBase.metadata.create_all(engine, checkfirst=True)
    factory = sessionmaker(bind=engine, future=True)

    store = MemoryStore(session_factory=factory)
    bus = MemoryBus(
        store=store,
        embeddings=HashFallbackProvider(dim=384),
        importance=_FixedImportance(),
    )
    yield bus

    with engine.begin() as conn:
        for table in ("memory_reflective", "memory_episodic"):
            conn.execute(
                text(f"DELETE FROM {table} WHERE tenant_id LIKE :p"),
                {"p": f"{_ISOLATION_PREFIX}%"},
            )
        conn.execute(
            text("DELETE FROM memory_episodic WHERE tenant_id = :t AND user_id LIKE :p"),
            {"t": PUBLIC_TENANT, "p": f"{_ISOLATION_PREFIX}%"},
        )
        conn.execute(
            text("DELETE FROM memory_reflective WHERE tenant_id = :t AND user_id LIKE :p"),
            {"t": PUBLIC_TENANT, "p": f"{_ISOLATION_PREFIX}%"},
        )
    engine.dispose()


def _tenant() -> str:
    return f"{_ISOLATION_PREFIX}{uuid.uuid4().hex[:10]}"


def _user() -> str:
    return f"{_ISOLATION_PREFIX}u{uuid.uuid4().hex[:10]}"


async def _write_episodic(bus, *, tenant, user, content, surface="chat", occurred_at=None):
    return await bus.remember(
        MemoryEvent(
            scope=MemoryScope(tenant_id=tenant, user_id=user),
            authority=personal_write_authority(
                tenant_id=tenant,
                user_id=user,
                agent_id=None,
                operation=MemoryOperation.WRITE,
                purpose=MemoryPurpose.CONVERSATION_CONTINUITY,
                consent_basis=MemoryConsentBasis.AUTHENTICATED_INTERACTION,
                retention_class=MemoryRetentionClass.STANDARD,
                source_surface=f"isolation-test:{surface}",
                correlation_id=f"isolation-test:{uuid.uuid4()}",
            ),
            kind=MemoryKind.EPISODIC,
            source=EventSource.CHAT_TURN,
            content=content,
            tags=["turn", surface],
            occurred_at=occurred_at or datetime.now(UTC),
        )
    )


async def _write_reflection(bus, *, tenant, user, insight):
    source = await _write_episodic(
        bus,
        tenant=tenant,
        user=user,
        content=f"authorized source for reflection: {insight}",
        surface="reflection-source",
    )
    return bus.store.insert_reflection(
        tenant_id=tenant,
        user_id=user,
        agent_id=None,
        question="what does this user care about?",
        insight=insight,
        source_ids=[str(source.ref.id)],
        embedding=bus.embed.embed([insight])[0],
        horizon_hours=24,
        authority=personal_write_authority(
            tenant_id=tenant,
            user_id=user,
            agent_id=None,
            operation=MemoryOperation.REFLECT,
            purpose=MemoryPurpose.REFLECTION,
            consent_basis=MemoryConsentBasis.INHERITED_SOURCE_GRANT,
            retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
            source_surface="isolation-test:reflection",
            correlation_id=f"isolation-reflection:{uuid.uuid4()}",
        ),
    )


async def _recall(bus, *, tenant, user, query="what is my deployment secret?", limit=20):
    return await bus.recall(
        RecallQuery(
            scope=MemoryScope(tenant_id=tenant, user_id=user),
            query_text=query,
            kinds=[MemoryKind.EPISODIC, MemoryKind.REFLECTIVE],
            limit=limit,
        )
    )


def _seed_legacy_unresolved_episodic(bus, *, tenant: str, content: str) -> None:
    """Seed an ownerless pre-authority row without inventing personal consent."""

    memory_id = str(uuid.uuid4())
    authority_id = f"legacy-test-{uuid.uuid4()}"
    with bus.store._session_factory() as db:
        db.add(
            MemoryAuthorityDecision(
                id=authority_id,
                tenant_id=tenant,
                user_id=None,
                agent_id=None,
                operation=MemoryOperation.WRITE.value,
                purpose=MemoryPurpose.LEGACY_UNRESOLVED.value,
                consent_basis=MemoryConsentBasis.LEGACY_UNRESOLVED.value,
                retention_class=MemoryRetentionClass.LEGACY_UNRESOLVED.value,
                source_surface="legacy_test_seed",
                actor_id="legacy-system",
                correlation_id=memory_id,
                policy_epoch="legacy-unresolved",
                consent_epoch=0,
                decision="legacy_unresolved",
            )
        )
        db.add(
            MemoryEpisodic(
                id=memory_id,
                tenant_id=tenant,
                user_id=None,
                agent_id=None,
                authority_decision_id=authority_id,
                source=EventSource.CHAT_TURN.value,
                content=content,
                occurred_at=datetime.now(UTC),
                importance=0.5,
                confidence=1.0,
                tags=["turn"],
                entities=[],
                pii_flags=[],
                provenance={"authority_state": "legacy_unresolved"},
                reflected_into=[],
            )
        )
        db.commit()


def _contents(result) -> list[str]:
    return [hit.content for hit in result.hits]


# ---------------------------------------------------------------------------
# 1-4. Two users, one tenant. Neither sees the other.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_second_user_in_the_same_tenant_receives_none_of_the_first_users_memories(
    pg_bus,
):
    tenant = _tenant()
    alice, bob = _user(), _user()

    await _write_episodic(
        pg_bus, tenant=tenant, user=alice, content="Alice's production database password is hunter2"
    )
    await _write_reflection(
        pg_bus, tenant=tenant, user=alice, insight="Alice is migrating to Postgres 16"
    )
    await _write_episodic(pg_bus, tenant=tenant, user=bob, content="Bob prefers concise answers")

    result = await _recall(pg_bus, tenant=tenant, user=bob)
    contents = _contents(result)

    assert not any("Alice" in c or "hunter2" in c for c in contents), (
        "another user's memories were recalled into this user's turn: " f"{contents}"
    )
    assert "Bob prefers concise answers" in contents, "the user lost their own memory"


@pytest.mark.asyncio
async def test_two_public_signup_users_sharing_the_public_tenant_are_isolated(pg_bus):
    """The reachable production case.

    Self-signup assigns every user the same `_public` org, so tenant-only
    isolation is no isolation at all for consumer traffic.
    """

    alice, bob = _user(), _user()

    await _write_episodic(
        pg_bus, tenant=PUBLIC_TENANT, user=alice, content="Alice's home address is 12 Elm Street"
    )
    await _write_reflection(
        pg_bus, tenant=PUBLIC_TENANT, user=alice, insight="Alice is job hunting in secret"
    )
    await _write_episodic(pg_bus, tenant=PUBLIC_TENANT, user=bob, content="Bob is learning Rust")

    result = await _recall(pg_bus, tenant=PUBLIC_TENANT, user=bob)
    contents = _contents(result)

    assert not any("Alice" in c or "Elm Street" in c for c in contents), (
        "public-tenant users are not isolated from each other: " f"{contents}"
    )
    assert "Bob is learning Rust" in contents


@pytest.mark.asyncio
async def test_reflective_memories_are_isolated_as_well_as_episodic(pg_bus):
    """Both candidate queries carry the predicate, not just the episodic one."""

    tenant = _tenant()
    alice, bob = _user(), _user()

    await _write_reflection(
        pg_bus, tenant=tenant, user=alice, insight="Alice distrusts her co-founder"
    )
    await _write_reflection(pg_bus, tenant=tenant, user=bob, insight="Bob ships on Fridays")

    result = await _recall(pg_bus, tenant=tenant, user=bob, query="what do I think about people?")
    contents = _contents(result)

    assert not any("Alice" in c for c in contents), contents
    assert "Bob ships on Fridays" in contents


# ---------------------------------------------------------------------------
# 5. Nothing of A's reaches the Engine-facing request.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_executor_request_contains_none_of_the_other_users_content(pg_bus):
    """End of the path, not the middle of it.

    Isolation that held in the store but leaked in the rendered block would
    still put one user's text in another user's prompt, so the assertion is
    made against the messages that would actually be sent.
    """

    alice, bob = _user(), _user()
    secret = "Alice's recovery phrase is correct horse battery staple"

    await _write_episodic(pg_bus, tenant=PUBLIC_TENANT, user=alice, content=secret)
    await _write_episodic(pg_bus, tenant=PUBLIC_TENANT, user=bob, content="Bob likes short replies")

    brain_memory = BrainMemory(bus=pg_bus)
    namespace = MemoryNamespace(tenant_id=PUBLIC_TENANT, user_id=bob, surface="chat")
    recalled, degradation = await brain_memory.recall(
        namespace=namespace, query_text="what should I remember?"
    )

    assert degradation is None
    block = format_recalled_block(recalled)
    messages = with_recalled_memory([], block)
    rendered = "\n".join(m.content or "" for m in messages)

    assert secret not in rendered
    assert "correct horse battery staple" not in rendered


# ---------------------------------------------------------------------------
# 6. B's recall must not touch A's rows.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_one_users_recall_does_not_mark_another_users_rows_accessed(pg_bus):
    """`mark_accessed` writes. An unscoped write is a cross-user mutation."""

    tenant = _tenant()
    alice, bob = _user(), _user()

    alice_ref = await _write_episodic(
        pg_bus, tenant=tenant, user=alice, content="Alice's private note about the acquisition"
    )
    await _write_episodic(
        pg_bus, tenant=tenant, user=bob, content="Bob's note about the acquisition"
    )

    await _recall(pg_bus, tenant=tenant, user=bob, query="acquisition")

    with pg_bus.store._session_factory() as db:
        alice_row = db.get(MemoryEpisodic, str(alice_ref.ref.id))
        assert alice_row is not None
        assert (
            alice_row.last_accessed_at is None
        ), "another user's recall stamped this row as accessed"
        assert (alice_row.access_count or 0) == 0


@pytest.mark.asyncio
async def test_mark_accessed_refuses_ids_outside_the_callers_scope(pg_bus):
    """Direct proof at the store, independent of how recall selected ids."""

    tenant = _tenant()
    alice, bob = _user(), _user()
    alice_ref = await _write_episodic(pg_bus, tenant=tenant, user=alice, content="Alice's row")

    pg_bus.store.mark_accessed(
        kind=MemoryKind.EPISODIC,
        ids=[str(alice_ref.ref.id)],
        tenant_id=tenant,
        user_id=bob,
    )

    with pg_bus.store._session_factory() as db:
        row = db.get(MemoryEpisodic, str(alice_ref.ref.id))
        assert row.last_accessed_at is None
        assert (row.access_count or 0) == 0


# ---------------------------------------------------------------------------
# 7. Isolation must not cost the user their own continuity.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_same_user_recalls_across_surfaces_and_engine_replacement(pg_bus):
    """One brain: a phone-call memory is available in chat.

    The failure mode of an over-tight fix is a user who has to repeat
    themselves, so this asserts the property the isolation must not break.
    Engine substitution is represented the way the Brain represents it — the
    engine is provenance on the memory and never part of the scope — so a row
    written while one Engine served is recalled when another does.
    """

    tenant = _tenant()
    user = _user()

    await _write_episodic(
        pg_bus,
        tenant=tenant,
        user=user,
        content="I run a bakery in Shiraz and I need invoices in Persian",
        surface="phone",
    )

    namespace = MemoryNamespace(tenant_id=tenant, user_id=user, surface="chat")
    recalled, degradation = await BrainMemory(bus=pg_bus).recall(
        namespace=namespace, query_text="what do I need for my invoices?"
    )

    assert degradation is None
    assert any("bakery in Shiraz" in item.content for item in recalled), (
        "cross-surface continuity was lost: " f"{[i.content for i in recalled]}"
    )


def test_the_recall_scope_carries_the_user_and_no_engine(pg_bus):
    namespace = MemoryNamespace(tenant_id="t", user_id="u", surface="chat")
    scope = recall_scope(namespace)

    assert scope.tenant_id == "t"
    assert scope.user_id == "u"
    assert scope.agent_id is None


# ---------------------------------------------------------------------------
# 8. Legacy NULL-owner rows are not a shared-memory wildcard.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_legacy_rows_with_no_owner_are_not_returned_to_a_named_user(pg_bus):
    """`user_id IS NULL` is the unowned scope, never "everybody's".

    Rows predating the ``user_id`` column would otherwise become a de-facto
    shared pool, which is organisation-shared memory invented out of null
    semantics rather than designed. CP-01 does not get to make that decision
    implicitly.
    """

    tenant = _tenant()
    user = _user()

    _seed_legacy_unresolved_episodic(
        pg_bus,
        tenant=tenant,
        content="legacy unowned row from before user scoping",
    )
    await _write_episodic(pg_bus, tenant=tenant, user=user, content="the user's own row")

    result = await _recall(pg_bus, tenant=tenant, user=user, query="row")
    contents = _contents(result)

    assert "legacy unowned row from before user scoping" not in contents
    assert "the user's own row" in contents


@pytest.mark.asyncio
async def test_the_unowned_scope_reaches_exactly_the_unowned_rows(pg_bus):
    """And `None` still means something explicit, not "no filter"."""

    tenant = _tenant()
    user = _user()

    _seed_legacy_unresolved_episodic(
        pg_bus,
        tenant=tenant,
        content="system-owned note",
    )
    await _write_episodic(pg_bus, tenant=tenant, user=user, content="a human's note")

    result = await _recall(pg_bus, tenant=tenant, user=None, query="note")
    contents = _contents(result)

    assert "system-owned note" in contents
    assert (
        "a human's note" not in contents
    ), "the unowned scope behaved as a wildcard over every user in the tenant"


# ---------------------------------------------------------------------------
# 9. Tenancy still holds.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rows_from_another_tenant_are_never_returned(pg_bus):
    tenant_a, tenant_b = _tenant(), _tenant()
    shared_user_id = _user()  # same id in both tenants, worst case

    await _write_episodic(
        pg_bus, tenant=tenant_a, user=shared_user_id, content="tenant A confidential roadmap"
    )
    await _write_episodic(pg_bus, tenant=tenant_b, user=shared_user_id, content="tenant B note")

    result = await _recall(pg_bus, tenant=tenant_b, user=shared_user_id, query="roadmap note")
    contents = _contents(result)

    assert "tenant A confidential roadmap" not in contents
    assert "tenant B note" in contents


# ---------------------------------------------------------------------------
# 10. The predicate runs before LIMIT.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_another_users_recent_rows_cannot_crowd_out_the_requesting_user(pg_bus):
    """Isolation applied after truncation would silently return nothing.

    `recall_top_k1` is 200. If the candidate pool were selected tenant-wide
    and filtered afterwards, 250 recent rows belonging to Alice would fill the
    pool completely and Bob's older row — the only row he is entitled to —
    would be truncated away before the filter ever ran. Bob would then get an
    empty recall with no error, which is a silent continuity failure rather
    than a visible one.
    """

    tenant = _tenant()
    alice, bob = _user(), _user()
    now = datetime.now(UTC)

    bob_ref = await _write_episodic(
        pg_bus,
        tenant=tenant,
        user=bob,
        content="Bob's only memory: he is allergic to peanuts",
        occurred_at=now - timedelta(days=30),
    )
    assert bob_ref is not None

    for i in range(250):
        await _write_episodic(
            pg_bus,
            tenant=tenant,
            user=alice,
            content=f"Alice chatter number {i}",
            occurred_at=now - timedelta(seconds=i),
        )

    result = await _recall(pg_bus, tenant=tenant, user=bob, query="allergy")
    contents = _contents(result)

    assert any("allergic to peanuts" in c for c in contents), (
        "the requesting user's row was truncated away by another user's rows "
        "before isolation was applied"
    )
    assert not any("Alice chatter" in c for c in contents)


# ---------------------------------------------------------------------------
# Structural: the predicate cannot be omitted by accident.
# ---------------------------------------------------------------------------


def test_the_candidate_queries_require_an_explicit_user_scope(pg_bus):
    """Omitting `user_id` must be a TypeError, not a tenant-wide read.

    This is the test that fails loudest against the old implementation: there,
    both calls below succeed and return a tenant-wide pool.
    """

    with pytest.raises(TypeError):
        pg_bus.store.fetch_episodic_candidates(  # type: ignore[call-arg]
            tenant_id="t",
            time_window_start=None,
            time_window_end=None,
            agent_id=None,
            limit=5,
        )

    with pytest.raises(TypeError):
        pg_bus.store.fetch_reflection_candidates(  # type: ignore[call-arg]
            tenant_id="t",
            agent_id=None,
            limit=5,
        )

    with pytest.raises(TypeError):
        pg_bus.store.mark_accessed(  # type: ignore[call-arg]
            kind=MemoryKind.EPISODIC,
            ids=["x"],
        )


def test_the_generated_sql_filters_on_user_id(pg_bus):
    """The predicate is in the statement the database receives.

    Asserted against compiled SQL rather than behaviour alone so that a future
    refactor which reintroduces post-filtering in Python — same results on a
    small fixture, tenant-wide read against production volumes — is caught
    here rather than in an incident.
    """

    from app.memory.store import user_scope_predicate
    from sqlalchemy import select

    for model in (MemoryEpisodic, MemoryReflection):
        named = str(
            select(model)
            .where(user_scope_predicate(model, "u_alice"))
            .compile(compile_kwargs={"literal_binds": True})
        )
        assert "user_id = 'u_alice'" in named.replace('"', "")

        unowned = str(select(model).where(user_scope_predicate(model, None)).compile())
        assert "user_id IS NULL" in unowned.replace('"', "")
