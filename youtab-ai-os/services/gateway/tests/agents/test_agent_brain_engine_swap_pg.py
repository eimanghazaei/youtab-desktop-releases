"""ADR-0044 ND-03 — engine-swap continuity on the Agent surface, real PostgreSQL.

The agent analogue of ``tests/youtab_chat/test_brain_engine_swap_integration``:
two real agent runs for the same owner, the first served by Engine A and the
second by Engine B, with a real ``MemoryBus`` over a real PostgreSQL schema and
the Brain journal writing ``brain_run`` rows in between.

The claim under test is the one the whole One-Brain design rests on: switching
the engine/model does **not** reset Simorgh's identity, the memory namespace, or
retrieval continuity. What Engine A established is recalled when Engine B serves
the next turn; the two runs are the same Simorgh at the same identity revision on
the same ``(tenant, user, surface)`` namespace; and the *only* thing that moved
is the ``engine_ref`` provenance — which never enters a memory scope, so a swap
cannot silently partition the conversation.
"""

from __future__ import annotations

import pytest

from tests.agents._agent_brain_pg_harness import (
    ENGINE_A,
    ENGINE_B,
    IS_POSTGRES,
    SKIP_REASON,
    CaptureStrategy,
    build_pg_bus,
    install_verified_goal,
)
from tests.agents._agent_brain_pg_harness import (
    tenant as new_tenant,
)
from tests.agents._agent_brain_pg_harness import (
    user as new_user,
)

pytestmark = pytest.mark.skipif(not IS_POSTGRES, reason=SKIP_REASON)


@pytest.fixture
def swap(monkeypatch):
    bus, engine, factory = build_pg_bus()
    strategy = CaptureStrategy()
    holder = {"identity": ENGINE_A}
    install_verified_goal(
        monkeypatch,
        bus=bus,
        strategy=strategy,
        engine_holder=holder,
        expected_obligation_satisfied=True,
    )
    try:
        yield bus, factory, strategy, holder
    finally:
        engine.dispose()


async def _run(tenant_id, user_id, task):
    import uuid

    from app.agents.runtime import run_agent_async

    return await run_agent_async(
        agent_name="planner",
        user_id=user_id,
        task=task,
        tenant_id=tenant_id,
        goal_profile_id="brain-seam",
        idempotency_key=uuid.uuid4().hex,
    )


def _runs(factory, tenant_id, user_id):
    from app.db.brain_models import BrainRun

    with factory() as db:
        return (
            db.query(BrainRun)
            .filter(BrainRun.tenant_id == tenant_id, BrainRun.user_id == user_id)
            .order_by(BrainRun.started_at.asc())
            .all()
        )


@pytest.mark.asyncio
async def test_engine_swap_preserves_identity_scope_and_memory(swap) -> None:
    bus, factory, strategy, holder = swap
    t, u = new_tenant(), new_user()

    # Turn 1 — Engine A. The strategy's answer becomes durable memory.
    strategy.reply = "Engine A recorded: the window is Sunday 02:00 UTC"
    holder["identity"] = ENGINE_A
    first = await _run(t, u, "when is the migration window?")

    # Turn 2 — swap to Engine B, same owner. Nothing else changes.
    strategy.reply = "Engine B acknowledges"
    holder["identity"] = ENGINE_B
    second = await _run(t, u, "remind me about the window")

    # Continuity: what Engine A established is recalled when Engine B serves.
    turn2_recall = [row["content"] for row in strategy.contexts[-1].recalled]
    assert any("Sunday 02:00 UTC" in c for c in turn2_recall), (
        "memory written under Engine A must be recalled under Engine B — the "
        "swap must not partition the conversation"
    )

    runs = _runs(factory, t, u)
    assert len(runs) == 2
    a_run, b_run = runs

    # Identity is byte-stable across the swap.
    assert {r.brain_name for r in runs} == {"Simorgh"}
    assert {r.identity_revision for r in runs} == {1}

    # The namespace — the continuity key — does not move when the engine does.
    assert {(r.tenant_id, r.user_id, r.surface) for r in runs} == {(t, u, "agent")}

    # ...while provenance records exactly the change that happened.
    assert a_run.engine_ref == "ollama:qwen2.5-coder:14b"
    assert b_run.engine_ref == "vllm:llama3_70b"
    assert first["brain"]["engine_ref"] != second["brain"]["engine_ref"]

    # Both turns closed with a real terminal outcome — no invented completion.
    assert all(r.outcome in {"completed", "degraded"} for r in runs)
    assert all(r.finished_at is not None for r in runs)


@pytest.mark.asyncio
async def test_no_provider_shape_crosses_into_a_memory_scope_across_the_swap(swap) -> None:
    """A provider name is provenance on the run, never inside a memory scope.

    An engine identity leaking into the continuity key is the exact mechanism by
    which a swap would silently split a conversation, so it is asserted on the
    stored memory rows themselves — not assumed from the design.
    """

    bus, _factory, strategy, holder = swap
    t, u = new_tenant(), new_user()

    strategy.reply = "first"
    holder["identity"] = ENGINE_A
    await _run(t, u, "first turn")
    strategy.reply = "second"
    holder["identity"] = ENGINE_B
    await _run(t, u, "second turn")

    # Read the durable memory rows for this owner and prove no engine token is in
    # the scope columns that decide retrieval.
    from sqlalchemy import text

    with bus.store._session_factory() as db:
        rows = db.execute(
            text(
                "SELECT tenant_id, user_id, agent_id FROM memory_episodic "
                "WHERE tenant_id = :t AND user_id = :u"
            ),
            {"t": t, "u": u},
        ).all()

    assert rows, "the runs must have written durable memory"
    for tenant_id, user_id, agent_id in rows:
        blob = f"{tenant_id}|{user_id}|{agent_id}"
        assert "ollama" not in blob
        assert "vllm" not in blob
        assert "llama3_70b" not in blob
        # Owner-scoped, cross-surface: no agent_id narrows the continuity key.
        assert agent_id is None
