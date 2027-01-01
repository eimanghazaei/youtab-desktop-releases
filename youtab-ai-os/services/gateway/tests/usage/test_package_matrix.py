"""Five packages x two workloads: publish, resolve, meter, charge — and isolate.

The matrix the Owner asked to see proved: Free, Pro, Team, Business and
Enterprise, each granting Chat and Agent, each resolving to its own limits, and
each usage recorded and charged against the package that authorized it.

Every tier here is published through the PRODUCTION publication service, into
the real trigger-protected table, and then read back the way the runtime reads
it. Nothing is constructed in memory and asserted about itself.

**The values are fixtures.** Pro, Team, Business and Enterprise limits are the
Owner's to approve and Superadmin's to publish; this repository ships none of
them, and a test below fails if one ever appears. What is proved is that the
mechanism carries whatever Superadmin publishes, correctly and separately, for
all five tiers — not what those numbers should be.

**Agent Call is not in this matrix, and that is the point.** It is a separate
product with its own package. Every tier refuses it by name.
"""

from __future__ import annotations

import uuid

import pytest
import sqlalchemy as sa
from app.entitlements.contracts import document_digest, parse_document
from app.entitlements.free_v2 import FREE_V2_DOCUMENT
from app.entitlements.publication import publish_entitlement_version
from app.usage import binding as B
from app.usage.contracts import UsageRefusalCode, UsageRefused, Workload
from app.usage.reservation import reserve, settle

from .harness import FLASH, POSTGRES_ONLY, SUITE_POLICY_VERSION, U5, args, new_account
from .test_workload_governance import _allowance

pytestmark = POSTGRES_ONLY

PRODUCT = "youtab"

#: The five packages, with deliberately DIFFERENT budgets so an amount charged
#: under one tier could not be mistaken for another. Arbitrary fixture numbers.
TIERS: dict[str, dict[str, int]] = {
    "free": {"chat_cu": 100, "agent_cu": 50, "version": 3},
    "pro": {"chat_cu": 1_000, "agent_cu": 500, "version": 1},
    "team": {"chat_cu": 2_000, "agent_cu": 1_000, "version": 1},
    "business": {"chat_cu": 4_000, "agent_cu": 2_000, "version": 1},
    "enterprise": {"chat_cu": 8_000, "agent_cu": 4_000, "version": 1},
}
PAID = ("pro", "team", "business", "enterprise")


def _tier_document(package_key: str, *, chat_cu: int, agent_cu: int, agent: bool = True):
    workloads = {"chat": _allowance(slots=4, cu=chat_cu)}
    if agent:
        workloads["agent"] = _allowance(slots=2, cu=agent_cu)
    return FREE_V2_DOCUMENT.model_copy(
        update={
            "schema_version": "1.2",
            "package_key": package_key,
            "public_name": package_key.capitalize(),
            "workloads": workloads,
            # The suite's zero-margin policy, so a reserved amount equals the
            # computed one and a budget assertion can be exact rather than
            # approximate. Production's policy carries a safety margin.
            "pricing_policy_version": SUITE_POLICY_VERSION,
        }
    )


def _publish(db, package_key: str, **overrides) -> str:
    spec = TIERS[package_key] | overrides
    document = _tier_document(
        package_key,
        chat_cu=spec["chat_cu"],
        agent_cu=spec["agent_cu"],
        agent=spec.get("agent", True),
    )
    # Effective immediately: `now` is passed so the service and the caller agree
    # on the instant, rather than the service computing one a hair later and
    # reading the request as backdated.
    at = db.execute(sa.text("select now()")).scalar_one()
    version_id = publish_entitlement_version(
        db,
        document=document,
        product_id=PRODUCT,
        version=spec["version"],
        effective_from=at,
        provenance_ref=f"superadmin/test/{package_key}/{uuid.uuid4().hex[:8]}",
        now=at,
    )
    db.commit()
    return version_id


def _restore(engine) -> None:
    """Remove every tier this module publishes; leave the seeded Free rows."""
    with engine.begin() as conn:
        conn.execute(sa.text("SET session_replication_role = replica"))
        conn.execute(
            sa.text("DELETE FROM usage_ledger_events WHERE package_key = ANY(:k)"),
            {"k": list(TIERS)},
        )
        conn.execute(
            sa.text("DELETE FROM usage_reservations WHERE package_key = ANY(:k)"),
            {"k": list(TIERS)},
        )
        conn.execute(
            sa.text(
                "DELETE FROM package_entitlement_versions "
                "WHERE package_key = ANY(:paid) OR (package_key='free' AND version>2)"
            ),
            {"paid": list(PAID)},
        )
        conn.execute(
            sa.text(
                "UPDATE package_entitlement_versions SET effective_until = NULL "
                "WHERE package_key='free' AND version=2"
            )
        )
        conn.execute(sa.text("SET session_replication_role = origin"))


@pytest.fixture(autouse=True)
def tiers_restored(engine):
    _restore(engine)
    yield
    _restore(engine)


def _authority(db, version_id: str):
    return B.authority_for_version(db, entitlement_version_id=version_id, product_id=PRODUCT)


# ===========================================================================
# Publication
# ===========================================================================
def test_every_package_publishes_as_a_versioned_entitlement(db) -> None:
    published = {key: _publish(db, key) for key in TIERS}
    assert len(set(published.values())) == 5

    rows = (
        db.execute(
            sa.text(
                "select package_key, version, config, config_digest "
                "from package_entitlement_versions "
                "where product_id=:p and effective_until is null order by package_key"
            ),
            {"p": PRODUCT},
        )
        .mappings()
        .all()
    )
    by_key = {row["package_key"]: row for row in rows}
    for key, spec in TIERS.items():
        assert key in by_key, f"{key} did not publish"
        assert by_key[key]["version"] == spec["version"]
        # The stored document recomputes to its stored digest — the same tamper
        # check the resolver applies before it will use a row.
        assert (
            document_digest(parse_document(by_key[key]["config"])) == by_key[key]["config_digest"]
        )


# ===========================================================================
# Resolution
# ===========================================================================
def test_every_package_resolves_both_chat_and_agent(db) -> None:
    for key in TIERS:
        version_id = _publish(db, key)
        authority = _authority(db, version_id)
        assert authority.package_key == key
        assert authority.entitlements.allows_workload(Workload.CHAT), key
        assert authority.entitlements.allows_workload(Workload.AGENT), key
        assert authority.entitlements.granted_workloads() == ("agent", "chat"), key


def test_each_package_resolves_its_own_budgets(db) -> None:
    """Distinct budgets must survive publication and come back distinct."""
    seen = {}
    for key, spec in TIERS.items():
        authority = _authority(db, _publish(db, key))
        chat = authority.entitlements.compute_units_for(Workload.CHAT)
        agent = authority.entitlements.compute_units_for(Workload.AGENT)
        assert chat.max_units == spec["chat_cu"], key
        assert agent.max_units == spec["agent_cu"], key
        seen[key] = (chat.max_units, agent.max_units)
    assert len(set(seen.values())) == 5, f"tiers are not distinguishable: {seen}"


def test_a_package_published_without_agent_refuses_it(db) -> None:
    version_id = _publish(db, "pro", agent=False)
    authority = _authority(db, version_id)
    account = new_account()

    reserve(db, **args(db, account, authority=authority, operation="chat"))
    with pytest.raises(UsageRefused) as caught:
        reserve(db, **args(db, account, authority=authority, operation="agent"))
    assert caught.value.code is UsageRefusalCode.WORKLOAD_NOT_ENTITLED
    assert caught.value.context["granted"] == ["chat"]


# ===========================================================================
# Metering and charging
# ===========================================================================
@pytest.mark.parametrize("package_key", list(TIERS))
@pytest.mark.parametrize("workload", ["chat", "agent"])
def test_usage_is_charged_to_the_package_that_authorized_it(
    db, package_key: str, workload: str
) -> None:
    version_id = _publish(db, package_key)
    authority = _authority(db, version_id)
    account = new_account()

    reserved = reserve(db, **args(db, account, authority=authority, operation=workload, usage=U5))
    outcome = settle(
        db,
        reservation_id=reserved.reservation_id,
        billing_account_id=account,
        usage=U5,
        engine_id=FLASH,
    )
    db.commit()

    row = (
        db.execute(
            sa.text(
                "select package_key, entitlement_version_id, operation, metering, "
                "settled_compute_units, state from usage_reservations where id=:i"
            ),
            {"i": reserved.reservation_id},
        )
        .mappings()
        .one()
    )

    assert row["package_key"] == package_key
    assert row["entitlement_version_id"] == version_id
    assert row["operation"] == workload
    assert row["state"] == "settled"
    assert row["metering"] == "metered"
    assert row["settled_compute_units"] == outcome.compute_units > 0

    # Every ledger event carries the same attribution: the package and the
    # workload are on the evidence, not only on the reservation.
    events = (
        db.execute(
            sa.text(
                "select package_key, operation from usage_ledger_events " "where reservation_id=:i"
            ),
            {"i": reserved.reservation_id},
        )
        .mappings()
        .all()
    )
    assert events, "settlement wrote no ledger evidence"
    assert {e["package_key"] for e in events} == {package_key}
    assert {e["operation"] for e in events} == {workload}


def test_chat_and_agent_are_charged_separately_under_one_package(db) -> None:
    from app.usage.windows import compute_units_used

    from .harness import db_now

    authority = _authority(db, _publish(db, "team"))
    account = new_account()

    for workload in ("chat", "agent"):
        reserved = reserve(
            db, **args(db, account, authority=authority, operation=workload, usage=U5)
        )
        settle(
            db,
            reservation_id=reserved.reservation_id,
            billing_account_id=account,
            usage=U5,
            engine_id=FLASH,
        )
    db.commit()

    now = db_now(db)
    chat = compute_units_used(
        db,
        billing_account_id=account,
        product_id=PRODUCT,
        now=now,
        window_seconds=86_400,
        workload="chat",
    )
    agent = compute_units_used(
        db,
        billing_account_id=account,
        product_id=PRODUCT,
        now=now,
        window_seconds=86_400,
        workload="agent",
    )
    both = compute_units_used(
        db,
        billing_account_id=account,
        product_id=PRODUCT,
        now=now,
        window_seconds=86_400,
    )
    assert chat > 0 and agent > 0
    assert chat + agent == both, "the two workloads do not partition the account's usage"


def test_two_accounts_on_different_packages_get_their_own_limits(db) -> None:
    """A tier's budget must follow the package, not the process."""
    # Exactly one U5 request fits (U5 prices at 5 CU with the suite's zero
    # margin); the second must not. A budget below one request would refuse the
    # first and prove nothing about exhaustion.
    tight = _authority(db, _publish(db, "pro", chat_cu=5))
    roomy = _authority(db, _publish(db, "enterprise"))

    tight_account, roomy_account = new_account(), new_account()

    # One settled request under the tight tier exhausts its 1-CU window.
    first = reserve(db, **args(db, tight_account, authority=tight, operation="chat", usage=U5))
    settle(
        db,
        reservation_id=first.reservation_id,
        billing_account_id=tight_account,
        usage=U5,
        engine_id=FLASH,
    )
    db.commit()
    with pytest.raises(UsageRefused) as caught:
        reserve(db, **args(db, tight_account, authority=tight, operation="chat", usage=U5))
    assert caught.value.code is UsageRefusalCode.COMPUTE_UNIT_LIMIT

    # The roomy tier is unaffected by the other account's exhaustion.
    ok = reserve(db, **args(db, roomy_account, authority=roomy, operation="chat", usage=U5))
    assert ok.reservation_id


# ===========================================================================
# Agent Call is a separate product
# ===========================================================================
@pytest.mark.parametrize("package_key", list(TIERS))
def test_no_package_can_absorb_agent_call(db, package_key: str) -> None:
    authority = _authority(db, _publish(db, package_key))
    account = new_account()
    with pytest.raises(UsageRefused) as caught:
        reserve(db, **args(db, account, authority=authority, operation="agent_call"))
    assert caught.value.code is UsageRefusalCode.WORKLOAD_NOT_GOVERNED_HERE
    assert "separate product" in caught.value.detail


def test_agent_call_is_absent_from_every_published_grant(db) -> None:
    for key in TIERS:
        authority = _authority(db, _publish(db, key))
        granted = authority.entitlements.granted_workloads()
        assert "agent_call" not in granted, key
        assert set(granted) <= {"chat", "agent"}, key


def test_agent_call_writes_no_ledger_evidence_against_a_package(db) -> None:
    """A refused separate product must leave no trace on the package's account."""
    authority = _authority(db, _publish(db, "business"))
    account = new_account()
    with pytest.raises(UsageRefused):
        reserve(db, **args(db, account, authority=authority, operation="agent_call"))
    db.rollback()

    count = db.execute(
        sa.text("select count(*) from usage_reservations where billing_account_id=:a"),
        {"a": account},
    ).scalar_one()
    assert count == 0


# ===========================================================================
# The values stay the Owner's
# ===========================================================================
def test_no_paid_tier_entitlement_document_ships_in_this_repository() -> None:
    import pathlib

    entitlements = pathlib.Path(__file__).resolve().parents[2] / "app" / "entitlements"
    shipped = sorted(
        p.stem
        for p in entitlements.glob("*.py")
        if p.stem.startswith(("free", "pro", "team", "business", "enterprise"))
    )
    assert shipped == ["free_v1", "free_v2", "free_v3"], shipped

    source = " ".join(p.read_text() for p in entitlements.glob("*.py"))
    for tier in PAID:
        assert f'package_key="{tier}"' not in source, f"{tier} limits are defined in code"
