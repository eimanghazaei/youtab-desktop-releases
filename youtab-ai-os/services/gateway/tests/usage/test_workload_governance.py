"""Chat and Agent are governed separately, and Agent Call is not governed here.

Before this suite the usage layer could *record* that something was an Agent run
— the ledger has an ``operation`` column — but nothing could *govern* it. The
entitlement document, the resolver, the rolling windows, the concurrency count,
the compute budget and the cost ceiling were all workload-blind, so an Agent
execution spent whatever Chat had been sold. ``EntitlementDocument.agent_limits``
existed as ``dict[str, Any] | None`` and no code read it.

What is proved here
-------------------
* a package may grant Chat and withhold Agent, and the refusal is a distinct,
  public-safe code rather than a profile error;
* the two workloads keep separate rolling windows, separate compute budgets and
  separate concurrency, so neither can draw the other down;
* settlement uses the workload the reservation was admitted under, not one the
  settling caller supplies;
* **Agent Call can never consume a Chat/Agent package allowance** — it is a
  separate product with its own package, and naming it is refused explicitly;
* documents published under schema 1.0 and 1.1 keep their exact bytes, so the
  Free v1 digest pinned in production still recomputes.

The 1.2 documents below are FIXTURES. They are not proposed package
definitions: the Chat and Agent limits for Pro, Team, Business and Enterprise
are the Owner's to approve and Superadmin's to publish, and nothing in this
repository invents them.
"""

from __future__ import annotations

import pytest
from app.entitlements.contracts import (
    ComputeUnitAllowance,
    ConcurrencyAllowance,
    EntitlementDocument,
    ProviderCostCeiling,
    WorkloadAllowance,
    document_digest,
)
from app.entitlements.free_v1 import FREE_V1_DOCUMENT
from app.entitlements.free_v2 import FREE_V2_DOCUMENT
from app.usage.contracts import (
    UsageRefusalCode,
    UsageRefused,
    Workload,
    parse_workload,
)
from app.usage.reservation import reserve, settle

from .harness import (
    AMOUR,
    ECO,
    FLASH,
    POSTGRES_ONLY,
    SUITE_POLICY_VERSION,
    U5,
    U10,
    args,
    new_account,
    publish_variant,
)

pytestmark = POSTGRES_ONLY

#: Digests of the two documents that are already published. Pinned literally:
#: the resolver refuses a row whose stored config no longer recomputes to its
#: stored digest, so an additive schema change that shifted these bytes would
#: take entitlement resolution down for every account.
FREE_V1_DIGEST = "c231dd4c8a4bab22fc91ae9131369f9b82d582f6fb01b0e8c867045dfd85c856"
FREE_V2_DIGEST = "743515a080b3bba6aba5b2b86c3314390dd4583c0d9e1c18a66226fe8a581dcb"


def _allowance(
    *, slots: int, cu: int, profiles: tuple[str, ...] = (AMOUR, ECO)
) -> WorkloadAllowance:
    """One workload's complete grant. Fixture values, deliberately unremarkable."""
    return WorkloadAllowance(
        allowed_profile_ids=profiles,
        unlisted_profile_policy="deny",
        profile_request_limits={p: () for p in profiles},
        compute_units=ComputeUnitAllowance(window_seconds=86_400, max_units=cu, carry_over=False),
        concurrency=ConcurrencyAllowance(max_active_requests=slots),
        provider_cost=ProviderCostCeiling(
            window_seconds=2_592_000,
            target_micro_usd=5_000_000,
            hard_ceiling_micro_usd=10_000_000,
            compute_unit_micro_usd=490,
        ),
        features=("tool_calling",) if slots else (),
    )


def _document(**workloads: WorkloadAllowance) -> EntitlementDocument:
    return FREE_V2_DOCUMENT.model_copy(
        update={
            "schema_version": "1.2",
            "workloads": dict(workloads),
            "pricing_policy_version": SUITE_POLICY_VERSION,
        }
    )


BOTH = _document(chat=_allowance(slots=1, cu=1_000), agent=_allowance(slots=1, cu=1_000))
CHAT_ONLY = _document(chat=_allowance(slots=4, cu=1_000))


# ===========================================================================
# The vocabulary itself
# ===========================================================================
def test_only_chat_and_agent_are_governed_workloads() -> None:
    assert [w.value for w in Workload] == ["chat", "agent"]


def test_agent_call_is_refused_by_name() -> None:
    """A separate product must not be silently absent from an enum."""
    with pytest.raises(UsageRefused) as caught:
        parse_workload("agent_call")
    assert caught.value.code is UsageRefusalCode.WORKLOAD_NOT_GOVERNED_HERE
    assert "separate product" in caught.value.detail


@pytest.mark.parametrize("value", ["file", "voice", "", "CHAT", "chat ", "anything"])
def test_an_unlisted_capability_is_refused(value: str) -> None:
    with pytest.raises(UsageRefused) as caught:
        parse_workload(value)
    assert caught.value.code is UsageRefusalCode.WORKLOAD_NOT_GOVERNED_HERE


# ===========================================================================
# Legacy documents describe Chat and only Chat
# ===========================================================================
def test_a_legacy_document_grants_chat_and_never_agent() -> None:
    for legacy in (FREE_V1_DOCUMENT, FREE_V2_DOCUMENT):
        assert legacy.allows_workload(Workload.CHAT)
        assert not legacy.allows_workload(Workload.AGENT)
        assert legacy.granted_workloads() == ("chat",)
        assert legacy.allowance_for(Workload.AGENT) is None


def test_a_legacy_chat_allowance_matches_the_flat_document() -> None:
    """The synthesized Chat grant must be the document, not a reinterpretation."""
    chat = FREE_V2_DOCUMENT.allowance_for(Workload.CHAT)
    assert chat is not None
    assert chat.allowed_profile_ids == FREE_V2_DOCUMENT.allowed_profile_ids
    assert chat.compute_units == FREE_V2_DOCUMENT.compute_units
    assert chat.concurrency == FREE_V2_DOCUMENT.concurrency
    assert chat.provider_cost == FREE_V2_DOCUMENT.provider_cost
    assert chat.profile_metering == FREE_V2_DOCUMENT.profile_metering


def test_published_digests_are_unchanged_by_the_workload_schema() -> None:
    """The whole additive design rests on this staying true."""
    assert document_digest(FREE_V1_DOCUMENT) == FREE_V1_DIGEST
    assert document_digest(FREE_V2_DOCUMENT) == FREE_V2_DIGEST


def test_a_1_2_document_serializes_its_workloads_and_older_ones_do_not() -> None:
    from app.entitlements.contracts import canonical_document_bytes

    assert b'"workloads"' in canonical_document_bytes(BOTH)
    for legacy in (FREE_V1_DOCUMENT, FREE_V2_DOCUMENT):
        assert b'"workloads"' not in canonical_document_bytes(legacy)


def test_declaring_workloads_makes_absence_a_refusal() -> None:
    assert CHAT_ONLY.allows_workload(Workload.CHAT)
    assert not CHAT_ONLY.allows_workload(Workload.AGENT)
    assert CHAT_ONLY.granted_workloads() == ("chat",)
    assert BOTH.granted_workloads() == ("agent", "chat")


# ===========================================================================
# Resolution and refusal, through the real lifecycle
# ===========================================================================
def test_a_package_that_grants_only_chat_refuses_agent(db) -> None:
    authority = publish_variant(db, CHAT_ONLY)
    account = new_account()

    chat = reserve(db, **args(db, account, authority=authority, operation="chat"))
    assert chat.reservation_id

    with pytest.raises(UsageRefused) as caught:
        reserve(db, **args(db, account, authority=authority, operation="agent"))
    assert caught.value.code is UsageRefusalCode.WORKLOAD_NOT_ENTITLED
    assert caught.value.context["workload"] == "agent"
    assert caught.value.context["granted"] == ["chat"]


def test_a_package_granting_both_admits_each(db) -> None:
    authority = publish_variant(db, BOTH)
    account = new_account()

    chat = reserve(db, **args(db, account, authority=authority, operation="chat"))
    agent = reserve(db, **args(db, account, authority=authority, operation="agent"))
    assert chat.reservation_id != agent.reservation_id


def test_agent_call_never_reaches_a_package_allowance(db) -> None:
    """The separation, at the door of the governed path."""
    authority = publish_variant(db, BOTH)
    account = new_account()
    with pytest.raises(UsageRefused) as caught:
        reserve(db, **args(db, account, authority=authority, operation="agent_call"))
    assert caught.value.code is UsageRefusalCode.WORKLOAD_NOT_GOVERNED_HERE


# ===========================================================================
# The budgets are genuinely separate
# ===========================================================================
def test_concurrency_is_counted_per_workload(db) -> None:
    """One slot each. Chat filling its slot must not close Agent's."""
    authority = publish_variant(db, BOTH)
    account = new_account()

    reserve(db, **args(db, account, authority=authority, operation="chat"))
    # Agent is unaffected by Chat holding its only slot.
    reserve(db, **args(db, account, authority=authority, operation="agent"))

    with pytest.raises(UsageRefused) as caught:
        reserve(db, **args(db, account, authority=authority, operation="chat"))
    assert caught.value.code is UsageRefusalCode.CONCURRENCY_LIMIT

    with pytest.raises(UsageRefused) as second:
        reserve(db, **args(db, account, authority=authority, operation="agent"))
    assert second.value.code is UsageRefusalCode.CONCURRENCY_LIMIT


def test_compute_units_are_counted_per_workload(db) -> None:
    """Chat consumption must not appear in Agent's rolling window."""
    from app.usage.windows import compute_units_used

    authority = publish_variant(db, BOTH)
    account = new_account()
    now = None

    chat = reserve(db, **args(db, account, authority=authority, operation="chat", usage=U10))
    settle(
        db,
        reservation_id=chat.reservation_id,
        billing_account_id=account,
        usage=U10,
        engine_id=FLASH,
    )
    db.commit()

    from .harness import db_now

    now = db_now(db)
    chat_used = compute_units_used(
        db,
        billing_account_id=account,
        product_id="youtab",
        now=now,
        window_seconds=86_400,
        workload="chat",
    )
    agent_used = compute_units_used(
        db,
        billing_account_id=account,
        product_id="youtab",
        now=now,
        window_seconds=86_400,
        workload="agent",
    )
    assert chat_used > 0, "the chat settlement did not land in the chat window"
    assert agent_used == 0, "chat consumption leaked into the agent window"


# ===========================================================================
# Settlement follows the reservation, never the caller
# ===========================================================================
def test_settlement_uses_the_workload_the_reservation_was_admitted_under(db) -> None:
    authority = publish_variant(db, BOTH)
    account = new_account()

    agent = reserve(db, **args(db, account, authority=authority, operation="agent", usage=U5))
    outcome = settle(
        db,
        reservation_id=agent.reservation_id,
        billing_account_id=account,
        usage=U5,
        engine_id=FLASH,
    )
    db.commit()

    from app.usage.windows import compute_units_used

    from .harness import db_now

    now = db_now(db)
    assert outcome.compute_units > 0
    assert (
        compute_units_used(
            db,
            billing_account_id=account,
            product_id="youtab",
            now=now,
            window_seconds=86_400,
            workload="agent",
        )
        == outcome.compute_units
    )
    assert (
        compute_units_used(
            db,
            billing_account_id=account,
            product_id="youtab",
            now=now,
            window_seconds=86_400,
            workload="chat",
        )
        == 0
    )


def test_the_ledger_records_the_workload_it_was_admitted_under(db) -> None:
    import sqlalchemy as sa

    authority = publish_variant(db, BOTH)
    account = new_account()
    agent = reserve(db, **args(db, account, authority=authority, operation="agent"))
    db.commit()

    stored = db.execute(
        sa.text("select operation from usage_reservations where id = :i"),
        {"i": agent.reservation_id},
    ).scalar_one()
    assert stored == "agent"

    events = (
        db.execute(
            sa.text("select distinct operation from usage_ledger_events where reservation_id = :i"),
            {"i": agent.reservation_id},
        )
        .scalars()
        .all()
    )
    assert events == ["agent"]
