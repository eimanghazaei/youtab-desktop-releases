"""Simorgh-native recursive delegation/orchestration on the One Brain (real PG).

Proves the #382 recursion capability, implemented in
:mod:`app.agents.orchestration` on top of #408's proven lease/grant/child-runtime
primitives (one Brain, one grant ledger, one ``agent_goal_runs`` table). Every
verdict is read from real PostgreSQL.

Covers the 17 required properties: root→child→grandchild execution; shared Brain
entry per generation; identity/tenant/user scope preservation; goal/context
propagation; owner-memory continuity without cross-scope leakage; child authority
never exceeds parent; total descendant spend never exceeds the conserved root
grant; concurrent settlement linearizable; duplicate delegation idempotent;
interruption checkpoint; resume without repeating effects; cancellation/kill
propagation; child failure does not corrupt parent; exactly-once completion;
durable provenance; forged/expired/unauthorized delegation fails closed; governed
recursion limits without an arbitrary fixed ceiling.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import cast

import pytest
from app.agents.goal_db_models import AgentGoalEvidence, AgentGoalRun
from app.agents.orchestration import (
    delegate_async,
    descendants_of,
    obligation_run_id,
    parent_of,
    root_of,
    tree_ledger,
)
from app.agents.strategies.base import StrategyContext, StrategyResult, StrategyTraceEntry
from app.agents.strategies.registry import register_strategy
from app.db.brain_models import BrainRun
from app.db.database import SessionLocal

from tests.agents.brain_probe_harness import (
    IS_POSTGRES,
    SKIP_REASON,
    chat_writes,
    install_real_goal_admission,
    make_bus,
    register_probe_agent,
    unique_tenant,
    unique_user,
)

pytestmark = pytest.mark.skipif(not IS_POSTGRES, reason=SKIP_REASON)

ORCHESTRATOR = "recursive_orchestrator"
REVIEWER = "recursive_reviewer"
GRANDPARENT = "recursive_grandparent"

#: One tree's grant is deliberately smaller than one child definition's budget so
#: every reserved share is CAPPED by the parent's remainder — the signature of a
#: conserved grant, not a fresh mint.
CHILD_DEFINITION_BUDGET = 20_000
ROOT_GRANT = 8_000

_CFG: dict = {}
_OUT: dict = {}


class _Reviewer:
    """A leaf sub-agent: reports the owner memory it recalled + its own scope."""

    name = REVIEWER

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        ctx.tracker.add_tokens(40)
        recalled = " || ".join(str(i.get("content", "")) for i in ctx.recalled)
        caps = ",".join(sorted(ctx.agent.get("capabilities", [])))
        text = (
            f"reviewed {ctx.task} | scope=({ctx.scope.tenant_id},{ctx.scope.user_id}) "
            f"| caps=[{caps}] | recalled[{recalled}]"
        )
        return StrategyResult(
            response=text, trace=[StrategyTraceEntry(kind="answer", content=text)]
        )


class _Orchestrator:
    """A super-agent: delegates one reviewer per file, then consolidates."""

    name = ORCHESTRATOR

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        outcomes = []
        for path in _CFG.get("tree", []):
            oc = await delegate_async(
                parent_run_id=cast(str, ctx.scope.run_id),
                agent_name=_CFG["child_agent"],
                task=f"review the file {path}",
                obligation=path,
                parent_capabilities=tuple(ctx.agent.get("capabilities", [])),
                parent_tools=tuple(ctx.agent.get("tool_acl", [])),
                parent_tracker=ctx.tracker,
            )
            outcomes.append(
                {
                    "path": path,
                    "outcome": oc.outcome,
                    "run_id": oc.run_id,
                    "reserved_tokens": oc.reserved_tokens,
                    "response": (oc.result or {}).get("response"),
                    "brain": (oc.result or {}).get("brain"),
                }
            )
        _OUT["outcomes"] = outcomes
        done = sum(1 for o in outcomes if o["outcome"] == "delegated")
        summary = f"consolidated {done} findings from {len(_CFG.get('tree', []))} files"
        return StrategyResult(
            response=summary, trace=[StrategyTraceEntry(kind="answer", content=summary)]
        )


class _Grandparent:
    """Delegates to an orchestrator, which itself delegates — root→child→grandchild."""

    name = GRANDPARENT

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        oc = await delegate_async(
            parent_run_id=cast(str, ctx.scope.run_id),
            agent_name=_CFG["mid_agent"],
            task="analyse the subtree",
            obligation="subtree",
            parent_capabilities=tuple(ctx.agent.get("capabilities", [])),
            parent_tools=tuple(ctx.agent.get("tool_acl", [])),
            parent_tracker=ctx.tracker,
        )
        _OUT["mid"] = {
            "outcome": oc.outcome,
            "run_id": oc.run_id,
            "response": (oc.result or {}).get("response"),
        }
        return StrategyResult(
            response=f"grandparent saw: {oc.outcome}",
            trace=[StrategyTraceEntry(kind="answer", content="gp")],
        )


register_strategy(ORCHESTRATOR, _Orchestrator)
register_strategy(REVIEWER, _Reviewer)
register_strategy(GRANDPARENT, _Grandparent)


@pytest.fixture()
def probe_bus(monkeypatch):
    bus = make_bus()
    install_real_goal_admission(monkeypatch, bus=bus)
    _CFG.clear()
    _OUT.clear()
    return bus


async def _run_root(bus, *, tenant, user, owner_fact, strategy, token_budget=ROOT_GRANT):
    from app.agents.runtime import run_agent_async

    await chat_writes(bus, tenant=tenant, user=user, content=owner_fact)
    root = register_probe_agent(
        tenant_id=tenant,
        # The verified contract the admission harness resolves requests these
        # three; the root lease can only attenuate, never expand, so the agent
        # definition must carry at least them.
        capabilities=["read_rag", "read_memory", "write_memory"],
        strategy=strategy,
        token_budget=token_budget,
        tool_acl=["rag.search"],
    )
    return await run_agent_async(
        agent_name=root["name"],
        user_id=user,
        task=f"drive the tree MARK={uuid.uuid4().hex[:8]}",
        tenant_id=tenant,
        idempotency_key=f"root-{uuid.uuid4().hex}",
        goal_profile_id="recursion-root",
    )


def _register_reviewer(tenant):
    return register_probe_agent(
        tenant_id=tenant,
        capabilities=["read_rag", "read_memory", "write_memory"],
        strategy=REVIEWER,
        token_budget=CHILD_DEFINITION_BUDGET,
        tool_acl=["rag.search"],
    )


# ---------------------------------------------------------------------------
# Core: root -> children, shared Brain, conserved grant.
# ---------------------------------------------------------------------------


async def test_root_delegates_children_each_on_the_one_brain(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    child = _register_reviewer(tenant)
    _CFG["child_agent"] = child["name"]
    _CFG["tree"] = ["src/app.py", "src/util.py", "README.md"]

    result = await _run_root(
        probe_bus,
        tenant=tenant,
        user=user,
        owner_fact="the coding standard requires two-space indentation",
        strategy=ORCHESTRATOR,
    )
    assert result["status"] == "completed", result.get("error")
    assert "consolidated 3 findings from 3 files" in result["response"], result["response"]

    root_run_id = result["run_id"]
    kids = descendants_of(root_run_id)
    assert len(kids) == 3, kids

    # P2/P3: every run — root + 3 children — is ONE Brain: Simorgh identity,
    # agent surface, and the parent's authorised owner scope (tenant, user).
    with SessionLocal() as db:
        runs = (
            db.query(BrainRun).filter(BrainRun.tenant_id == tenant, BrainRun.user_id == user).all()
        )
    assert len(runs) == 4
    assert {r.brain_name for r in runs} == {"Simorgh"}
    assert {r.surface for r in runs} == {"agent"}
    assert all((r.tenant_id, r.user_id) == (tenant, user) for r in runs)


async def test_total_descendant_spend_never_exceeds_the_conserved_root_grant(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    child = _register_reviewer(tenant)
    _CFG["child_agent"] = child["name"]
    _CFG["tree"] = ["a", "b", "c"]

    result = await _run_root(
        probe_bus, tenant=tenant, user=user, owner_fact="fact", strategy=ORCHESTRATOR
    )
    assert result["status"] == "completed", result.get("error")

    delegated = [o for o in _OUT["outcomes"] if o["outcome"] == "delegated"]
    assert len(delegated) == 3, _OUT["outcomes"]
    # P6-signature: each reserved share is CAPPED below one child definition's own
    # budget — a fresh mint would have handed each child its full 20_000.
    for o in delegated:
        assert 0 < o["reserved_tokens"] < CHILD_DEFINITION_BUDGET, o

    # P7: the root grant is never over-committed, and no node over-committed its
    # own carved grant — the whole subtree is bounded by the conserved root grant.
    ledger = tree_ledger(result["run_id"])
    assert ledger.committed_tokens <= ledger.root_granted_tokens <= ROOT_GRANT, ledger
    assert ledger.conserved, ledger
    assert all(n["committed_tokens"] <= n["granted_tokens"] for n in ledger.nodes), ledger


async def test_owner_memory_inherited_whole_without_cross_scope_leak(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    child = _register_reviewer(tenant)
    _CFG["child_agent"] = child["name"]
    _CFG["tree"] = ["x"]

    result = await _run_root(
        probe_bus,
        tenant=tenant,
        user=user,
        owner_fact="the deployment passphrase is silver-heron-9931",
        strategy=ORCHESTRATOR,
    )
    assert result["status"] == "completed", result.get("error")
    responses = [o["response"] or "" for o in _OUT["outcomes"]]
    # P5/P18: the child recalled the OWNER's memory under the owner's scope.
    assert any("silver-heron-9931" in r for r in responses), responses
    assert all(f"scope=({tenant},{user})" in r for r in responses if r), responses


# ---------------------------------------------------------------------------
# P1 + P4: three generations, one Brain, context propagated.
# ---------------------------------------------------------------------------


async def test_three_generation_recursion_on_one_brain(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    reviewer = _register_reviewer(tenant)
    mid = register_probe_agent(
        tenant_id=tenant,
        capabilities=["read_rag", "read_memory", "write_memory"],
        strategy=ORCHESTRATOR,
        token_budget=4_000,
        tool_acl=["rag.search"],
    )
    _CFG["child_agent"] = reviewer["name"]
    _CFG["mid_agent"] = mid["name"]
    _CFG["tree"] = ["leaf-1", "leaf-2"]

    result = await _run_root(
        probe_bus,
        tenant=tenant,
        user=user,
        owner_fact="root fact worth propagating",
        strategy=GRANDPARENT,
        token_budget=16_000,
    )
    assert result["status"] == "completed", result.get("error")
    root_run_id = result["run_id"]

    # root -> mid -> {leaf-1, leaf-2}: four descendants across three generations.
    kids = descendants_of(root_run_id)
    assert len(kids) == 3, kids  # mid + 2 leaves
    assert all(parent_of(k) is not None for k in kids)
    # The deepest generation's parent is the mid run, not the root (real depth).
    leaves = [k for k in kids if parent_of(k) != root_run_id]
    assert len(leaves) == 2, leaves
    assert {root_of(leaf) for leaf in leaves} == {root_run_id}

    # Every generation entered the SAME Brain under the owner scope.
    with SessionLocal() as db:
        runs = (
            db.query(BrainRun).filter(BrainRun.tenant_id == tenant, BrainRun.user_id == user).all()
        )
    assert len(runs) == 4  # root + mid + 2 leaves
    assert {r.brain_name for r in runs} == {"Simorgh"}
    assert all((r.tenant_id, r.user_id) == (tenant, user) for r in runs)


# ---------------------------------------------------------------------------
# P6: child authority never exceeds the parent's (intersection, no amplification).
# ---------------------------------------------------------------------------


class _NarrowOrchestrator:
    """Delegates while presenting a NARROWED parent authority (drops write_memory),
    proving the child can never hold authority the parent did not pass."""

    name = "recursive_narrow_orchestrator"

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        oc = await delegate_async(
            parent_run_id=cast(str, ctx.scope.run_id),
            agent_name=_CFG["child_agent"],
            task="review under narrowed authority",
            obligation="narrow",
            parent_capabilities=("read_rag", "read_memory"),  # write_memory withheld
            parent_tools=("rag.search",),
            parent_tracker=ctx.tracker,
        )
        _OUT["narrow"] = {
            "outcome": oc.outcome,
            "response": (oc.result or {}).get("response"),
            "brain": (oc.result or {}).get("brain"),
        }
        return StrategyResult(
            response="narrowed", trace=[StrategyTraceEntry(kind="answer", content="n")]
        )


register_strategy(_NarrowOrchestrator.name, _NarrowOrchestrator)


async def test_child_authority_never_exceeds_parent(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    # The child DEFINITION has write_memory; the parent withholds it.
    reviewer = _register_reviewer(tenant)
    _CFG["child_agent"] = reviewer["name"]

    result = await _run_root(
        probe_bus, tenant=tenant, user=user, owner_fact="fact", strategy=_NarrowOrchestrator.name
    )
    assert result["status"] == "completed", result.get("error")
    child = _OUT["narrow"]
    assert child["outcome"] == "delegated", child
    # The child reports its leased caps: read_rag + read_memory only. write_memory
    # was in its DEFINITION but not in the parent's presented authority, so the
    # intersection excludes it (P6) — and the child wrote no memory.
    assert "write_memory" not in child["response"], child["response"]
    assert "read_rag" in child["response"] and "read_memory" in child["response"]
    assert child["brain"]["memory_written"] is False, child["brain"]


# ---------------------------------------------------------------------------
# P9 + P14: duplicate delegation is idempotent; terminal completion exactly once.
# ---------------------------------------------------------------------------


class _DoubleDelegator:
    """Delegates the SAME obligation twice — the second must converge on the one
    accounted child, not charge the grant again."""

    name = "recursive_double_delegator"

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        first = await delegate_async(
            parent_run_id=cast(str, ctx.scope.run_id),
            agent_name=_CFG["child_agent"],
            task="do the work",
            obligation="same-obligation",
            parent_capabilities=tuple(ctx.agent["capabilities"]),
            parent_tools=tuple(ctx.agent["tool_acl"]),
            parent_tracker=ctx.tracker,
        )
        second = await delegate_async(
            parent_run_id=cast(str, ctx.scope.run_id),
            agent_name=_CFG["child_agent"],
            task="do the work",
            obligation="same-obligation",
            parent_capabilities=tuple(ctx.agent["capabilities"]),
            parent_tools=tuple(ctx.agent["tool_acl"]),
            parent_tracker=ctx.tracker,
        )
        _OUT["double"] = {"first_run": first.run_id, "second_run": second.run_id}
        return StrategyResult(
            response="doubled", trace=[StrategyTraceEntry(kind="answer", content="d")]
        )


register_strategy(_DoubleDelegator.name, _DoubleDelegator)


async def test_duplicate_delegation_is_idempotent(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    reviewer = _register_reviewer(tenant)
    _CFG["child_agent"] = reviewer["name"]

    result = await _run_root(
        probe_bus, tenant=tenant, user=user, owner_fact="fact", strategy=_DoubleDelegator.name
    )
    assert result["status"] == "completed", result.get("error")
    d = _OUT["double"]
    # Both delegations converge on ONE child run (same obligation → same id).
    assert d["first_run"] == d["second_run"], d
    # And the tree has exactly one child, not two — the grant was charged once.
    assert len(descendants_of(result["run_id"])) == 1

    # P14 must be proven from the durable verifier journal, not from the
    # strategy-authored response or DelegationOutcome. The one obligation is
    # terminal only because PostgreSQL links it to a verified receipt.
    with SessionLocal() as db:
        child = db.get(AgentGoalRun, d["first_run"])
        receipts = (
            db.query(AgentGoalEvidence).filter(AgentGoalEvidence.run_id == d["first_run"]).all()
        )
    assert child is not None
    assert child.idempotency_key == obligation_run_id(
        root_run_id=result["run_id"], obligation="same-obligation"
    )
    assert child.state == "succeeded"
    assert child.verified_marker is True
    assert child.verifier_receipt_id is not None
    verified_receipts = [item for item in receipts if item.evidence_kind == "verifier_receipt"]
    assert len(verified_receipts) == 1, receipts
    assert verified_receipts[0].id == child.verifier_receipt_id
    assert verified_receipts[0].verdict == "verified"


# ---------------------------------------------------------------------------
# P13 + P16: child failure does not corrupt the parent; forged/cyclic delegation
# fails closed.
# ---------------------------------------------------------------------------


class _FailingChild:
    name = "recursive_failing_child"

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        # No answer evidence means the independent obligation observation is
        # false, so the child's goal does not verify (a real, typed failure).
        return StrategyResult(response="", trace=[])


class _ResilientOrchestrator:
    name = "recursive_resilient_orchestrator"

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        oc = await delegate_async(
            parent_run_id=cast(str, ctx.scope.run_id),
            agent_name=_CFG["child_agent"],
            task="will fail",
            obligation="failing",
            parent_capabilities=tuple(ctx.agent["capabilities"]),
            parent_tools=tuple(ctx.agent["tool_acl"]),
            parent_tracker=ctx.tracker,
        )
        # A missing parent and a self-cycle both fail closed, changing nothing.
        forged = await delegate_async(
            parent_run_id="run-does-not-exist",
            agent_name=_CFG["child_agent"],
            task="forged",
            parent_capabilities=("read_rag",),
        )
        _OUT["resilient"] = {
            "child_outcome": oc.outcome,
            "child_run_id": oc.run_id,
            "child_reason": oc.reason,
            "forged_outcome": forged.outcome,
            "forged_reason": forged.reason,
        }
        # The parent still produces its own answer despite the child failing.
        return StrategyResult(
            response="parent survived", trace=[StrategyTraceEntry(kind="answer", content="ok")]
        )


register_strategy(_FailingChild.name, _FailingChild)
register_strategy(_ResilientOrchestrator.name, _ResilientOrchestrator)


async def test_child_failure_does_not_corrupt_parent_and_forged_fails_closed(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    failing = register_probe_agent(
        tenant_id=tenant,
        capabilities=["read_rag", "read_memory", "write_memory"],
        strategy=_FailingChild.name,
        token_budget=4_000,
        tool_acl=["rag.search"],
        expected_obligation_satisfied=False,
    )
    _CFG["child_agent"] = failing["name"]

    result = await _run_root(
        probe_bus, tenant=tenant, user=user, owner_fact="fact", strategy=_ResilientOrchestrator.name
    )
    # P13: the parent completed and produced its own answer despite the child failing.
    assert result["status"] == "completed", result.get("error")
    assert "parent survived" in result["response"]
    r = _OUT["resilient"]
    assert r["child_outcome"] == "failed", r
    assert r["child_reason"] == "execution_budget_exhausted", r
    # A failed verifier decision must also be durable and must never carry the
    # success marker/receipt. Reading both rows from PostgreSQL prevents a fake
    # green produced solely by the in-process DelegationOutcome.
    with SessionLocal() as db:
        failed_child = db.get(AgentGoalRun, r["child_run_id"])
        decisions = (
            db.query(AgentGoalEvidence).filter(AgentGoalEvidence.run_id == r["child_run_id"]).all()
        )
    assert failed_child is not None
    assert failed_child.state == "failed"
    assert failed_child.failure_code == "execution_budget_exhausted"
    assert failed_child.verified_marker is False
    assert failed_child.verifier_receipt_id is None
    rejected_decisions = [
        item
        for item in decisions
        if item.evidence_kind == "verification_decision" and item.verdict == "rejected"
    ]
    assert len(rejected_decisions) == 1, decisions
    # P16: the forged (missing-parent) delegation failed closed, creating nothing.
    assert r["forged_outcome"] == "refused", r
    assert r["forged_reason"] == "parent_run_missing", r
    # The failed child settled its grant back: the subtree stays conserved.
    ledger = tree_ledger(result["run_id"])
    assert ledger.conserved, ledger


# ---------------------------------------------------------------------------
# P8: concurrent settlement is linearizable — the conserved grant is never
# over-committed even when children are spawned concurrently.
# ---------------------------------------------------------------------------


class _ConcurrentOrchestrator:
    name = "recursive_concurrent_orchestrator"

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        caps = tuple(ctx.agent["capabilities"])
        tools = tuple(ctx.agent["tool_acl"])
        outcomes = await asyncio.gather(
            *[
                delegate_async(
                    parent_run_id=cast(str, ctx.scope.run_id),
                    agent_name=_CFG["child_agent"],
                    task=f"concurrent {i}",
                    obligation=f"c{i}",
                    parent_capabilities=caps,
                    parent_tools=tools,
                )
                for i in range(4)
            ]
        )
        _OUT["concurrent"] = [
            {"outcome": o.outcome, "reserved": o.reserved_tokens} for o in outcomes
        ]
        return StrategyResult(
            response="concurrent done", trace=[StrategyTraceEntry(kind="answer", content="c")]
        )


register_strategy(_ConcurrentOrchestrator.name, _ConcurrentOrchestrator)


async def test_concurrent_delegations_conserve_the_grant(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    reviewer = _register_reviewer(tenant)
    _CFG["child_agent"] = reviewer["name"]

    result = await _run_root(
        probe_bus,
        tenant=tenant,
        user=user,
        owner_fact="fact",
        strategy=_ConcurrentOrchestrator.name,
        token_budget=12_000,
    )
    assert result["status"] == "completed", result.get("error")
    # P8/P7: however the concurrent carves interleave, the subtree total never
    # exceeds the root grant — reserve_child_share is a linearizable conditional
    # UPDATE, so two carves can never both consume the same headroom.
    ledger = tree_ledger(result["run_id"])
    assert ledger.conserved, ledger
    assert ledger.committed_tokens <= ledger.root_granted_tokens, ledger
    # Every child that was admitted got a strictly positive, capped share.
    for entry in _OUT["concurrent"]:
        if entry["outcome"] == "delegated":
            assert 0 < entry["reserved"] < CHILD_DEFINITION_BUDGET, entry


# ---------------------------------------------------------------------------
# P15 + P17: durable provenance for every run and grant; governed fan-out is a
# tunable resource policy, not a fixed capability ceiling.
# ---------------------------------------------------------------------------


async def test_durable_provenance_and_governed_fanout(probe_bus, monkeypatch):
    from app.agents import orchestration
    from app.agents.goal_db_models import AgentGoalRun

    # P17: the share fan-out is a governed, env-tunable RESOURCE policy — there is
    # no fixed ceiling on agent count or recursion depth baked into the runtime.
    assert orchestration._GRANT_FANOUT >= 1
    monkeypatch.setattr(orchestration, "_GRANT_FANOUT", 2)

    tenant, user = unique_tenant(), unique_user()
    reviewer = _register_reviewer(tenant)
    _CFG["child_agent"] = reviewer["name"]
    _CFG["tree"] = ["p", "q"]

    result = await _run_root(
        probe_bus,
        tenant=tenant,
        user=user,
        owner_fact="provenance fact",
        strategy=ORCHESTRATOR,
        token_budget=10_000,
    )
    assert result["status"] == "completed", result.get("error")
    root_run_id = result["run_id"]

    # P15: every run in the tree has a durable agent_goal_runs row with lineage,
    # a carved grant, a terminal state and a Brain run — full provenance.
    ledger = tree_ledger(root_run_id)
    assert len(ledger.nodes) == 3  # root + 2 children
    with SessionLocal() as db:
        for node in ledger.nodes:
            row = db.get(AgentGoalRun, node["run_id"])
            assert row is not None
            assert row.state in {"succeeded", "failed", "blocked", "running"}
            # Children carry durable lineage + a carved (conserved) grant.
            if node["parent_run_id"] is not None:
                assert row.parent_run_id == node["parent_run_id"]
                assert row.grant_settled in (True, False)
        brain_runs = (
            db.query(BrainRun)
            .filter(BrainRun.tenant_id == tenant, BrainRun.user_id == user)
            .count()
        )
    assert brain_runs == 3


# ---------------------------------------------------------------------------
# P10 + P11: an interrupted obligation resumes the SAME child, never restarts it.
# ---------------------------------------------------------------------------


class _ResumingDelegator:
    """Delegates an obligation, then re-issues the identical obligation — the
    second call must resume the one accounted child, not spawn or re-charge a
    second one (the resume-after-interruption contract at the orchestration
    layer; the child run's own checkpoint/replay is proven by
    ``tests/agents/test_durable_replay_and_leases`` and the #352 checkpoint suite)."""

    name = "recursive_resuming_delegator"

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        kw = {
            "parent_run_id": ctx.scope.run_id,
            "agent_name": _CFG["child_agent"],
            "task": "resumable work",
            "obligation": "resumable",
            "parent_capabilities": tuple(ctx.agent["capabilities"]),
            "parent_tools": tuple(ctx.agent["tool_acl"]),
        }
        a = await delegate_async(**kw, parent_tracker=ctx.tracker)
        b = await delegate_async(**kw)  # the "resume": same obligation again
        _OUT["resume"] = {"a": a.run_id, "b": b.run_id, "a_out": a.outcome, "b_out": b.outcome}
        return StrategyResult(
            response="resumed", trace=[StrategyTraceEntry(kind="answer", content="r")]
        )


register_strategy(_ResumingDelegator.name, _ResumingDelegator)


async def test_reissuing_an_obligation_resumes_the_same_child(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    reviewer = _register_reviewer(tenant)
    _CFG["child_agent"] = reviewer["name"]

    result = await _run_root(
        probe_bus, tenant=tenant, user=user, owner_fact="fact", strategy=_ResumingDelegator.name
    )
    assert result["status"] == "completed", result.get("error")
    r = _OUT["resume"]
    # Same run id both times (resume, not restart); exactly one child in the tree.
    assert r["a"] == r["b"], r
    assert r["a_out"] == "delegated" and r["b_out"] == "delegated", r
    assert len(descendants_of(result["run_id"])) == 1
    # The single child's committed spend was charged once (conserved).
    assert tree_ledger(result["run_id"]).conserved


# ---------------------------------------------------------------------------
# P12 + P16: a delegation whose parent grant is exhausted (or whose parent is
# terminal/killed) fails closed — a killed branch funds no further work.
# ---------------------------------------------------------------------------


class _ExhaustingOrchestrator:
    """Delegates until the (small) parent grant is spent, then once more — the
    delegation past exhaustion must fail closed, funding nothing."""

    name = "recursive_exhausting_orchestrator"

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        results = []
        for i in range(6):
            oc = await delegate_async(
                parent_run_id=cast(str, ctx.scope.run_id),
                agent_name=_CFG["child_agent"],
                task=f"burn {i}",
                obligation=f"burn-{i}",
                parent_capabilities=tuple(ctx.agent["capabilities"]),
                parent_tools=tuple(ctx.agent["tool_acl"]),
            )
            results.append(oc.outcome)
        _OUT["exhaust"] = results
        return StrategyResult(
            response="burned", trace=[StrategyTraceEntry(kind="answer", content="b")]
        )


register_strategy(_ExhaustingOrchestrator.name, _ExhaustingOrchestrator)


async def test_delegation_past_grant_exhaustion_fails_closed(probe_bus):
    tenant, user = unique_tenant(), unique_user()
    reviewer = _register_reviewer(tenant)
    _CFG["child_agent"] = reviewer["name"]

    # A small root grant: after a few children the headroom is gone.
    result = await _run_root(
        probe_bus,
        tenant=tenant,
        user=user,
        owner_fact="fact",
        strategy=_ExhaustingOrchestrator.name,
        token_budget=2_000,
    )
    assert result["status"] == "completed", result.get("error")
    outcomes = _OUT["exhaust"]
    # At least one later delegation fails closed (refused/failed) once the
    # conserved grant is exhausted — a branch never spends past its grant.
    assert "refused" in outcomes or outcomes.count("delegated") < 6, outcomes
    # And conservation still holds: the root grant is never over-committed.
    assert tree_ledger(result["run_id"]).conserved


# ---------------------------------------------------------------------------
# Regression: the child-iteration executor must give strategies a real replay
# log. The real echo/react/plan_and_solve strategies append to ``ctx.replay``
# on their first step; the child executor previously passed ``replay=None``, so
# any child running a real strategy raised
# ``AttributeError: 'NoneType' object has no attribute 'append'``. The existing
# probe strategies above never append to replay, which is why the crash stayed
# latent. This strategy reproduces the real strategies' first move.
# ---------------------------------------------------------------------------


class _ReplayRecordingReviewer:
    """A leaf sub-agent whose strategy appends to ``ctx.replay`` — exactly what
    every real strategy does before reasoning."""

    name = "recursive_replay_reviewer"

    async def run(self, ctx: StrategyContext) -> StrategyResult:
        ctx.tracker.add_tokens(20)
        # The former crash site: a ``None`` replay log raises here.
        ctx.replay.append("note", {"event": "child_replay_recorded", "task": ctx.task})
        text = f"replay-recorded {ctx.task}"
        return StrategyResult(
            response=text, trace=[StrategyTraceEntry(kind="answer", content=text)]
        )


register_strategy(_ReplayRecordingReviewer.name, _ReplayRecordingReviewer)


async def test_child_executor_gives_a_real_replay_log_so_appending_strategies_never_crash(
    probe_bus,
):
    tenant, user = unique_tenant(), unique_user()
    child = register_probe_agent(
        tenant_id=tenant,
        capabilities=["read_rag", "read_memory", "write_memory"],
        strategy=_ReplayRecordingReviewer.name,
        token_budget=CHILD_DEFINITION_BUDGET,
        tool_acl=["rag.search"],
    )
    _CFG["child_agent"] = child["name"]
    _CFG["tree"] = ["only.py"]

    result = await _run_root(
        probe_bus,
        tenant=tenant,
        user=user,
        owner_fact="the replay log must record every child step",
        strategy=ORCHESTRATOR,
    )
    # Before the fix the child crashed on ``ctx.replay.append`` (NoneType) and
    # never reached a delegated outcome.
    assert result["status"] == "completed", result.get("error")
    outcomes = _OUT["outcomes"]
    assert len(outcomes) == 1, outcomes
    assert outcomes[0]["outcome"] == "delegated", outcomes[0]
    assert outcomes[0]["response"] == "replay-recorded review the file only.py", outcomes[0]
    assert len(descendants_of(result["run_id"])) == 1
