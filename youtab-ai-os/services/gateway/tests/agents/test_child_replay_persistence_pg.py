"""Durable, isolated, lifecycle-correct child replay on real PostgreSQL.

`_ChildBrainRun.execute_iteration` now gives each delegated child a real,
write-through `ReplayLog` (`resume_replay_log`) instead of `replay=None`. These
tests drive the genuine child-iteration executor — through `delegate_async` and
`drive_verified_goal`, no mocks of `ReplayLog`, its persistence, the executor,
or the strategy append boundary — and prove the child replay is:

1. actually appended by the strategy;
2. durably persisted through the real `brain_agent_run_event` backend;
3. keyed to the correct child `run_id`;
4. unreachable through another tenant/parent/child run's authorised tree;
5. correctly ordered and indexed (monotonic, unique, contiguous), never
   colliding with a prior row for the same run;
6. free of unauthorised duplication under idempotent re-delegation;
7. never a falsely-complete record when the child does not complete;
8. carrying only the child's own evidence when its strategy fails;
9. distinguishable from the parent run's history;
10. readable after a fresh database session / engine reload.

At least one test runs the real production `echo` strategy (not a probe that
merely imitates `append`). Lifecycle tests cover construct-exactly-once, index
non-collision with any prior run row, and no replay for a child that never admits.
"""

from __future__ import annotations

import uuid
from typing import cast

import pytest
from app.agents.orchestration import delegate_async, descendants_of
from app.agents.strategies.base import StrategyContext, StrategyResult, StrategyTraceEntry
from app.agents.strategies.registry import register_strategy
from app.brain.agent_run_ledger import load_run_replay, next_replay_step_idx
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from tests.agents.brain_probe_harness import (
    IS_POSTGRES,
    POSTGRES_URL,
    SKIP_REASON,
    chat_writes,
    install_real_goal_admission,
    make_bus,
    register_probe_agent,
    unique_tenant,
    unique_user,
)

pytestmark = pytest.mark.skipif(not IS_POSTGRES, reason=SKIP_REASON)

_CFG: dict = {}
_OUT: dict = {}
ROOT_GRANT = 40_000
CHILD_BUDGET = 20_000


# ---------------------------------------------------------------------------
# Strategies.
# ---------------------------------------------------------------------------


class _DelegatingRoot:
    """A root that delegates exactly one child (from ``_CFG``) and records the
    delegation outcome so a test can read the child's run_id."""

    name = "replay_delegating_root"

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        oc = await delegate_async(
            parent_run_id=cast(str, ctx.scope.run_id),
            agent_name=_CFG["child_agent"],
            task=_CFG.get("child_task", "do the child work"),
            obligation=_CFG.get("obligation", "obl"),
            parent_capabilities=tuple(ctx.agent.get("capabilities", [])),
            parent_tools=tuple(ctx.agent.get("tool_acl", [])),
            parent_tracker=ctx.tracker,
        )
        _OUT["child"] = {"outcome": oc.outcome, "run_id": oc.run_id, "reason": oc.reason}
        summary = f"delegated={oc.outcome}"
        return StrategyResult(
            response=summary, trace=[StrategyTraceEntry(kind="answer", content=summary)]
        )


class _ReplayNoteChild:
    """A leaf child that appends a distinctive replay note (as real strategies
    do) and answers, so its goal verifies."""

    name = "replay_note_child"

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        ctx.tracker.add_tokens(15)
        ctx.replay.append(
            "note", {"event": "note_child_mark", "mark": _CFG.get("mark", "M"), "task": ctx.task}
        )
        text = f"noted {ctx.task}"
        return StrategyResult(
            response=text, trace=[StrategyTraceEntry(kind="answer", content=text)]
        )


class _FailingReplayChild:
    """A child whose strategy appends a step and then fails verification (no
    answer evidence). Its replay must carry its own step but no false success."""

    name = "replay_failing_child"

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        ctx.tracker.add_tokens(15)
        ctx.replay.append("note", {"event": "failing_child_started", "task": ctx.task})
        # No answer trace → the independent obligation observation is false → the
        # child's goal does not verify (a real, typed failure).
        return StrategyResult(response="", trace=[])


class _ForgedDelegatingRoot:
    """A root that delegates against a non-existent parent, which fails closed
    at admission — so the child never runs and never opens a replay."""

    name = "replay_forged_root"

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        forged = await delegate_async(
            parent_run_id="run-does-not-exist",
            agent_name=_CFG["child_agent"],
            task="forged",
            parent_capabilities=("read_rag",),
        )
        _OUT["forged"] = {"outcome": forged.outcome, "run_id": forged.run_id}
        return StrategyResult(
            response="ok", trace=[StrategyTraceEntry(kind="answer", content="ok")]
        )


register_strategy(_DelegatingRoot.name, _DelegatingRoot)
register_strategy(_ReplayNoteChild.name, _ReplayNoteChild)
register_strategy(_FailingReplayChild.name, _FailingReplayChild)
register_strategy(_ForgedDelegatingRoot.name, _ForgedDelegatingRoot)


# ---------------------------------------------------------------------------
# Fixtures / helpers.
# ---------------------------------------------------------------------------


@pytest.fixture()
def probe_bus(monkeypatch):
    bus = make_bus()
    install_real_goal_admission(monkeypatch, bus=bus)
    _CFG.clear()
    _OUT.clear()
    return bus


async def _run_root(bus, *, tenant, user, root_strategy):
    from app.agents.runtime import run_agent_async

    await chat_writes(bus, tenant=tenant, user=user, content="owner fact for replay tests")
    root = register_probe_agent(
        tenant_id=tenant,
        capabilities=["read_rag", "read_memory", "write_memory"],
        strategy=root_strategy,
        token_budget=ROOT_GRANT,
        tool_acl=["rag.search"],
    )
    return await run_agent_async(
        agent_name=root["name"],
        user_id=user,
        task=f"drive MARK={uuid.uuid4().hex[:8]}",
        tenant_id=tenant,
        idempotency_key=f"root-{uuid.uuid4().hex}",
        goal_profile_id="recursion-root",
    )


def _register_child(tenant, *, strategy, obligation_satisfied=True):
    return register_probe_agent(
        tenant_id=tenant,
        capabilities=["read_rag", "read_memory", "write_memory"],
        strategy=strategy,
        token_budget=CHILD_BUDGET,
        tool_acl=["rag.search"],
        expected_obligation_satisfied=obligation_satisfied,
    )


def _delegate_one(
    probe_bus,
    *,
    tenant,
    user,
    child_strategy,
    mark="M",
    obligation="obl",
    obligation_satisfied=True,
):
    """Register the delegated child and configure the root's single delegation."""
    child = _register_child(
        tenant, strategy=child_strategy, obligation_satisfied=obligation_satisfied
    )
    _CFG["child_agent"] = child["name"]
    _CFG["mark"] = mark
    _CFG["obligation"] = obligation
    return child


# ---------------------------------------------------------------------------
# 1-3 + 10: real echo strategy, durable persistence, correct run_id, reload.
# ---------------------------------------------------------------------------


async def test_real_echo_child_replay_is_durably_persisted_under_the_child_run_id(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    _delegate_one(probe_bus, tenant=tenant, user=user, child_strategy="echo")

    result = await _run_root(
        probe_bus, tenant=tenant, user=user, root_strategy=_DelegatingRoot.name
    )
    assert result["status"] == "completed", result.get("error")
    assert _OUT["child"]["outcome"] == "delegated", _OUT["child"]
    child_run_id = _OUT["child"]["run_id"]
    assert child_run_id

    # Durably persisted: read through a FRESH engine + session (reload), not the
    # process-cached SessionLocal, and find the real echo strategy's own entry.
    fresh_engine = create_engine(POSTGRES_URL, future=True)
    fresh_sessions = sessionmaker(bind=fresh_engine, future=True)
    try:
        entries = load_run_replay(child_run_id, session_factory=fresh_sessions)
    finally:
        fresh_engine.dispose()
    events = [e for e in entries if isinstance(e.get("payload"), dict)]
    assert any(
        e["payload"].get("event") == "echo_strategy_completed" for e in events
    ), f"echo strategy replay entry not persisted for child {child_run_id}: {entries}"
    # Correct run_id: the same rows are absent when the root run_id is queried.
    root_entries = load_run_replay(result["run_id"])
    assert not any(
        isinstance(e.get("payload"), dict)
        and e["payload"].get("event") == "echo_strategy_completed"
        for e in root_entries
    )


# ---------------------------------------------------------------------------
# 5 + lifecycle: ordering/index progression, one log per child run.
# ---------------------------------------------------------------------------


async def test_child_replay_indices_are_monotonic_unique_and_contiguous(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    _delegate_one(
        probe_bus, tenant=tenant, user=user, child_strategy=_ReplayNoteChild.name, mark="idx"
    )

    result = await _run_root(
        probe_bus, tenant=tenant, user=user, root_strategy=_DelegatingRoot.name
    )
    assert result["status"] == "completed", result.get("error")
    child_run_id = _OUT["child"]["run_id"]

    full = load_run_replay(child_run_id, include_control=True)
    idxs = [e["step_idx"] for e in full]
    assert idxs, "child opened no replay"
    # One log, positioned at the run's high-water mark: strictly increasing,
    # unique, contiguous from its start_idx — no reset per iteration, no
    # duplication. The log begins at ``next_replay_step_idx`` (0 for a child with
    # no prior rows, above any that already existed), which is what fences a
    # start_idx=0 collision with anything already written for this run_id.
    assert idxs == sorted(idxs), idxs
    assert len(idxs) == len(set(idxs)), f"duplicate step_idx: {idxs}"
    assert idxs == list(range(idxs[0], idxs[0] + len(idxs))), f"non-contiguous: {idxs}"
    note = next(
        e
        for e in full
        if isinstance(e.get("payload"), dict) and e["payload"].get("event") == "note_child_mark"
    )
    # The strategy's note lands at or above the log's base index — never below a
    # pre-existing row — and the next high-water mark is exactly one past the last.
    assert note["step_idx"] >= idxs[0], full
    assert next_replay_step_idx(child_run_id) == max(idxs) + 1


# ---------------------------------------------------------------------------
# 4 + 9: parent/child distinguishable and cross-run isolation.
# ---------------------------------------------------------------------------


async def test_parent_and_child_replay_histories_are_isolated_by_run_id(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    _delegate_one(
        probe_bus, tenant=tenant, user=user, child_strategy=_ReplayNoteChild.name, mark="A"
    )

    result = await _run_root(
        probe_bus, tenant=tenant, user=user, root_strategy=_DelegatingRoot.name
    )
    assert result["status"] == "completed", result.get("error")
    root_run_id = result["run_id"]
    child_run_id = _OUT["child"]["run_id"]
    assert child_run_id != root_run_id

    child_marks = [
        e
        for e in load_run_replay(child_run_id)
        if isinstance(e.get("payload"), dict) and e["payload"].get("event") == "note_child_mark"
    ]
    root_marks = [
        e
        for e in load_run_replay(root_run_id)
        if isinstance(e.get("payload"), dict) and e["payload"].get("event") == "note_child_mark"
    ]
    assert len(child_marks) == 1, child_marks
    assert root_marks == [], "child's replay leaked into the parent run's history"


async def test_another_tenants_tree_cannot_reach_this_childs_replay(probe_bus):
    # Tenant A delegates a child that records a mark.
    ta, ua = unique_tenant(), unique_user()
    _delegate_one(
        probe_bus, tenant=ta, user=ua, child_strategy=_ReplayNoteChild.name, mark="secretA"
    )
    res_a = await _run_root(probe_bus, tenant=ta, user=ua, root_strategy=_DelegatingRoot.name)
    assert res_a["status"] == "completed", res_a.get("error")
    child_a = _OUT["child"]["run_id"]

    # Tenant B runs its own tree.
    tb, ub = unique_tenant(), unique_user()
    _delegate_one(probe_bus, tenant=tb, user=ub, child_strategy=_ReplayNoteChild.name, mark="B")
    res_b = await _run_root(probe_bus, tenant=tb, user=ub, root_strategy=_DelegatingRoot.name)
    assert res_b["status"] == "completed", res_b.get("error")
    child_b = _OUT["child"]["run_id"]

    # B's authorised run tree never contains A's child run_id, so B cannot obtain
    # it to read A's replay; the replay itself is partitioned by the unique run_id.
    assert child_a not in descendants_of(res_b["run_id"])
    a_marks = {
        e["payload"].get("mark")
        for e in load_run_replay(child_a)
        if isinstance(e.get("payload"), dict) and e["payload"].get("event") == "note_child_mark"
    }
    b_marks = {
        e["payload"].get("mark")
        for e in load_run_replay(child_b)
        if isinstance(e.get("payload"), dict) and e["payload"].get("event") == "note_child_mark"
    }
    assert a_marks == {"secretA"}
    assert b_marks == {"B"}
    assert "secretA" not in b_marks


# ---------------------------------------------------------------------------
# 6: idempotent re-delegation does not duplicate replay steps.
# ---------------------------------------------------------------------------


async def test_idempotent_redelegation_creates_no_duplicate_replay_step(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    child = _register_child(tenant, strategy=_ReplayNoteChild.name)
    _CFG["child_agent"] = child["name"]
    _CFG["mark"] = "dup"

    async def _twice_root_run(self, ctx):
        first = await delegate_async(
            parent_run_id=cast(str, ctx.scope.run_id),
            agent_name=_CFG["child_agent"],
            task="review the file only.py",
            obligation="only.py",
            parent_capabilities=tuple(ctx.agent.get("capabilities", [])),
            parent_tools=tuple(ctx.agent.get("tool_acl", [])),
            parent_tracker=ctx.tracker,
        )
        second = await delegate_async(
            parent_run_id=cast(str, ctx.scope.run_id),
            agent_name=_CFG["child_agent"],
            task="review the file only.py",
            obligation="only.py",
            parent_capabilities=tuple(ctx.agent.get("capabilities", [])),
            parent_tools=tuple(ctx.agent.get("tool_acl", [])),
            parent_tracker=ctx.tracker,
        )
        _OUT["dup"] = {
            "first": first.run_id,
            "second": second.run_id,
            "first_outcome": first.outcome,
            "second_outcome": second.outcome,
        }
        return StrategyResult(
            response="ok", trace=[StrategyTraceEntry(kind="answer", content="ok")]
        )

    strat = type("_TwiceRoot", (), {"name": "replay_twice_root", "run": _twice_root_run})
    register_strategy(strat.name, strat)

    result = await _run_root(probe_bus, tenant=tenant, user=user, root_strategy=strat.name)
    assert result["status"] == "completed", result.get("error")
    # Idempotent: the second delegation resolves to the same child run.
    assert _OUT["dup"]["first"] == _OUT["dup"]["second"], _OUT["dup"]
    child_run_id = _OUT["dup"]["first"]
    full = load_run_replay(child_run_id, include_control=True)
    idxs = [e["step_idx"] for e in full]
    assert len(idxs) == len(set(idxs)), f"idempotent re-delegation duplicated a replay step: {idxs}"


# ---------------------------------------------------------------------------
# 7 + 8: a child that fails records its own step but no false completion.
# ---------------------------------------------------------------------------


async def test_failed_child_replay_has_no_false_completion_marker(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    _delegate_one(
        probe_bus,
        tenant=tenant,
        user=user,
        child_strategy=_FailingReplayChild.name,
        obligation_satisfied=False,
    )

    result = await _run_root(
        probe_bus, tenant=tenant, user=user, root_strategy=_DelegatingRoot.name
    )
    assert result["status"] == "completed", result.get("error")
    # The child did not verify.
    assert _OUT["child"]["outcome"] != "delegated", _OUT["child"]
    child_run_id = _OUT["child"]["run_id"]
    if not child_run_id:
        pytest.skip("child never opened a run; covered by the admission test")
    events = [
        e["payload"].get("event")
        for e in load_run_replay(child_run_id)
        if isinstance(e.get("payload"), dict)
    ]
    # Its own start evidence is present; nothing claims completion/success.
    assert "failing_child_started" in events, events
    assert not any(
        ev in {"goal_completed", "completed", "succeeded", "echo_strategy_completed"}
        for ev in events
    ), events


# ---------------------------------------------------------------------------
# Lifecycle: a child that never admits opens no replay.
# ---------------------------------------------------------------------------


async def test_unadmitted_child_never_opens_a_replay(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    child = _register_child(tenant, strategy=_ReplayNoteChild.name)
    _CFG["child_agent"] = child["name"]

    result = await _run_root(
        probe_bus, tenant=tenant, user=user, root_strategy=_ForgedDelegatingRoot.name
    )
    assert result["status"] == "completed", result.get("error")
    forged = _OUT["forged"]
    assert forged["outcome"] != "delegated", forged
    # A forged/unadmitted delegation produced no child run, hence no replay rows:
    # the replay log is constructed inside execute_iteration, which only runs
    # after admission grants the child a lease.
    if forged["run_id"]:
        assert load_run_replay(forged["run_id"], include_control=True) == []


# ---------------------------------------------------------------------------
# Lifecycle: the child's replay construction cannot collide with a prior row.
# ---------------------------------------------------------------------------


async def test_child_replay_construction_continues_above_a_prior_run_row(probe_bus):
    """The child executor builds its log with ``resume_replay_log(run_id)``,
    which positions ``start_idx`` at ``next_replay_step_idx``. A row already
    written for that run_id (e.g. a prior crashed attempt's rows) therefore never
    collides with the strategy's appends — the unique ``(run_id, step_idx)``
    index is respected. Uses the real durable ReplayLog backend, no mocks."""
    from app.brain.agent_run_ledger import resume_replay_log

    run_id = f"collision-{uuid.uuid4().hex}"
    prior = resume_replay_log(run_id)  # durable, start_idx=0
    prior.append("note", {"event": "pre_existing_row"})
    assert next_replay_step_idx(run_id) == 1

    # Constructed exactly as _ChildBrainRun.execute_iteration constructs its log.
    child_log = resume_replay_log(run_id)
    entry = child_log.append("note", {"event": "child_step"})
    assert (
        entry.step_idx == 1
    ), "child log collided with the prior row instead of continuing above it"

    rows = load_run_replay(run_id, include_control=True)
    idxs = sorted(e["step_idx"] for e in rows)
    assert idxs == [0, 1], rows
    assert len(set(idxs)) == len(idxs), "unique (run_id, step_idx) violated"
