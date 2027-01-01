"""The authoritative package resolver.

The behaviour being replaced raised ``403 no_active_subscription`` when an
account had no subscription row — which made "has not paid" indistinguishable
from "may not use the product", for the state almost every account is in. The
obvious patch is worse: treating a missing row as unrestricted turns the most
common state in the system into unlimited access.

So the property under test here is one sentence with a long list attached: an
account without an active, purchased and server-verified paid package is Free,
and every way of not having one resolves the same way. The parametrized case
list below IS the specification — each entry is a state that has, somewhere,
been mistaken for either a 403 or a grant.

Three states deliberately do NOT resolve to Free. A paid subscription whose
package has no published entitlement, two conflicting paid subscriptions, and a
missing Free document all fail closed to 503, because serving Free in the first
two silently downgrades somebody who paid and serving anything in the third is
enforcement theatre.

Clock is injected everywhere. Nothing sleeps.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from app.db.database import Base
from app.db.entitlement_models import PackageEntitlementVersion
from app.db.subscription_models import Subscription
from app.entitlements.contracts import (
    EntitlementContractError,
    EntitlementDocument,
    document_digest,
    parse_document,
)
from app.entitlements.free_v1 import (
    FREE_ENTITLEMENT_VERSION,
    FREE_PACKAGE_KEY,
    FREE_V1_DIGEST,
    FREE_V1_DOCUMENT,
    PENDING_OWNER_DECISIONS,
    PROFILE_ALPHA,
    PROFILE_AMOUR,
    SUPERSEDED_PROFILE_NAMES,
)
from app.entitlements.resolver import (
    UsageGovernanceUnavailable,
    resolve_effective_package,
)
from app.usage.contracts import Workload
from sqlalchemy import create_engine
from sqlalchemy import text as sa_text
from sqlalchemy.orm import sessionmaker

PRODUCT = "youtab"
ACCOUNT = "org-under-test"
OTHER_ACCOUNT = "org-someone-else"

#: A fixed instant. Every rolling-window assertion is relative to this, so the
#: suite behaves identically at 23:59 and at noon — which is the whole point of
#: rolling windows over calendar days.
NOW = datetime(2026, 8, 2, 12, 0, 0, tzinfo=UTC)


#: Point this at a scratch PostgreSQL to run the whole suite on the engine
#: production uses. It matters here: the single-active-version control is a
#: PARTIAL unique index, and partial indexes are exactly the kind of constraint
#: that behaves differently across backends. SQLite is the default so the suite
#: stays hermetic in CI's unit lane.
_TEST_DATABASE_URL = os.environ.get("ENTITLEMENT_TEST_DATABASE_URL", "sqlite://")


@pytest.fixture
def db():
    """An isolated database per test. No shared state, no ordering coupling."""
    engine = create_engine(_TEST_DATABASE_URL, future=True)
    tables = [PackageEntitlementVersion.__table__, Subscription.__table__]
    # Dropping first matters only for a persistent backend; on in-memory SQLite
    # each engine is already a fresh database.
    Base.metadata.drop_all(engine, tables=tables)
    Base.metadata.create_all(engine, tables=tables)
    session = sessionmaker(bind=engine, future=True)()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine, tables=tables)
        engine.dispose()


def _publish(
    db,
    *,
    document: EntitlementDocument = FREE_V1_DOCUMENT,
    package_key: str | None = None,
    version: int = FREE_ENTITLEMENT_VERSION,
    digest: str | None = None,
    status: str = "enabled",
    effective_from: datetime | None = None,
    effective_until: datetime | None = None,
    product_id: str = PRODUCT,
) -> PackageEntitlementVersion:
    row = PackageEntitlementVersion(
        id=f"pev_{uuid.uuid4().hex}",
        package_key=package_key or document.package_key,
        product_id=product_id,
        version=version,
        effective_from=effective_from or (NOW - timedelta(days=1)),
        effective_until=effective_until,
        status=status,
        config=json.loads(json.dumps(document.model_dump(mode="json"), sort_keys=True)),
        config_digest=digest or document_digest(document),
        pricing_policy_version="youtab-pricing-2026-08-02.v1",
        provenance_ref="owner/test",
        created_at=NOW - timedelta(days=1),
    )
    db.add(row)
    db.commit()
    return row


def _subscription(db, **overrides) -> Subscription:
    fields = {
        "id": f"sub_{uuid.uuid4().hex}",
        "org_id": ACCOUNT,
        "product_id": PRODUCT,
        "plan_id": "plan-pro",
        "status": "active",
        "trial": False,
        "active": True,
        "package_key": "pro",
        "payment_verified_at": NOW - timedelta(days=3),
        "current_period_end": NOW + timedelta(days=27),
    }
    fields.update(overrides)
    row = Subscription(**fields)
    db.add(row)
    db.commit()
    return row


def _resolve(db, *, account: str = ACCOUNT, now: datetime = NOW):
    return resolve_effective_package(db, billing_account_id=account, product_id=PRODUCT, now=now)


def _pro_document() -> EntitlementDocument:
    """A minimal paid package, for the paid-path tests only.

    Deliberately not a proposal for what Pro should allow: no Owner-approved
    Pro numbers exist, and inventing some in a fixture is how invented numbers
    end up in production. It exists to prove the resolver treats a verified
    package like any other published version.
    """
    return FREE_V1_DOCUMENT.model_copy(
        update={"package_key": "pro", "public_name": "Pro", "upgrade_available": False}
    )


# ------------------------------------------------------- everything is Free


#: Each entry is a subscription state that has been mistaken for a 403 or a
#: grant. The resolver must answer Free for all of them.
NOT_A_PAID_PACKAGE = [
    pytest.param({}, id="no_subscription_row_at_all"),
    pytest.param({"active": False}, id="inactive_subscription"),
    pytest.param({"status": "cancelled"}, id="cancelled_subscription"),
    pytest.param({"status": "past_due"}, id="past_due_subscription"),
    pytest.param({"current_period_end": NOW - timedelta(seconds=1)}, id="expired_subscription"),
    pytest.param({"status": "pending"}, id="pending_payment"),
    pytest.param({"status": "incomplete"}, id="incomplete_payment"),
    pytest.param({"status": "payment_failed"}, id="failed_payment"),
    pytest.param({"payment_verified_at": None}, id="unverified_payment"),
    pytest.param(
        {"trial": True, "package_key": None, "payment_verified_at": None},
        id="trial_without_entitlement",
    ),
    pytest.param({"package_key": None}, id="subscription_naming_no_package"),
    pytest.param({"package_key": ""}, id="malformed_empty_package_key"),
    pytest.param({"status": "unheard_of_status"}, id="status_this_code_never_saw"),
]


@pytest.mark.parametrize("overrides", NOT_A_PAID_PACKAGE)
def test_every_non_paid_state_resolves_to_free(db, overrides):
    _publish(db)
    if overrides:
        _subscription(db, **overrides)

    package = _resolve(db)

    assert package.package_key == FREE_PACKAGE_KEY
    assert package.public_name == "Free"
    assert package.is_free is True
    assert package.source == "canonical_free"
    assert package.subscription_id is None


def test_free_needs_no_subscription_row_for_a_brand_new_account(db):
    """The floor every account stands on, including one created a second ago."""
    _publish(db)
    assert db.query(Subscription).count() == 0
    assert _resolve(db, account="org-created-just-now").is_free is True
    # ...and resolving did not create one. A resolver that seeded rows would
    # make a read path a write path.
    assert db.query(Subscription).count() == 0


def test_another_accounts_paid_subscription_does_not_leak(db):
    """A01: entitlement is per billing account, with no cross-account bleed."""
    _publish(db)
    _publish(db, document=_pro_document(), package_key="pro")
    _subscription(db, org_id=OTHER_ACCOUNT)

    assert _resolve(db, account=ACCOUNT).is_free is True
    assert _resolve(db, account=OTHER_ACCOUNT).package_key == "pro"


def test_a_subscription_for_a_different_product_does_not_grant_here(db):
    _publish(db)
    _subscription(db, product_id="some-other-product")
    assert _resolve(db).is_free is True


# ------------------------------------------------------------ the paid path


def test_a_verified_active_paid_subscription_resolves_to_its_package(db):
    _publish(db)
    _publish(db, document=_pro_document(), package_key="pro")
    subscription = _subscription(db)

    package = _resolve(db)

    assert package.package_key == "pro"
    assert package.public_name == "Pro"
    assert package.source == "verified_subscription"
    assert package.subscription_id == subscription.id
    assert package.is_free is False


def test_an_open_ended_verified_subscription_is_paid(db):
    """NULL period end means open-ended, not expired."""
    _publish(db)
    _publish(db, document=_pro_document(), package_key="pro")
    _subscription(db, current_period_end=None)
    assert _resolve(db).package_key == "pro"


def test_a_subscription_expiring_later_today_is_still_paid(db):
    _publish(db)
    _publish(db, document=_pro_document(), package_key="pro")
    _subscription(db, current_period_end=NOW + timedelta(seconds=1))
    assert _resolve(db).package_key == "pro"


# ----------------------------------------------------------- fail closed


def test_a_paid_package_without_a_versioned_entitlement_fails_closed(db):
    """503, not Free.

    This is the half-finished-rollout state: somebody paid for a package this
    deployment cannot describe. Serving Free would silently downgrade them and
    look like a working system.
    """
    _publish(db)  # Free exists...
    _subscription(db)  # ...but no Pro entitlement was ever published.

    with pytest.raises(UsageGovernanceUnavailable) as raised:
        _resolve(db)
    assert raised.value.operational_code == "entitlement_version_missing"


def test_conflicting_active_paid_subscriptions_fail_closed(db):
    """Picking one is picking arbitrarily what somebody is charged for."""
    _publish(db)
    _publish(db, document=_pro_document(), package_key="pro")
    _subscription(db)
    _subscription(db)

    with pytest.raises(UsageGovernanceUnavailable) as raised:
        _resolve(db)
    assert raised.value.operational_code == "subscription_conflict"


def test_a_missing_free_document_fails_closed_rather_than_allowing(db):
    """The floor itself is gone. Enforcing nothing would be the worst answer."""
    with pytest.raises(UsageGovernanceUnavailable) as raised:
        _resolve(db)
    assert raised.value.operational_code == "entitlement_version_missing"


def test_the_database_refuses_a_second_active_version(db):
    """The primary control: two in-force versions cannot be written at all.

    The partial unique index makes "which entitlement is in force" unambiguous
    at the storage layer, so the ambiguity never reaches the resolver.
    """
    from sqlalchemy.exc import IntegrityError

    _publish(db, version=1)
    with pytest.raises(IntegrityError):
        _publish(db, version=2)
    db.rollback()


def test_two_active_versions_fail_closed_even_without_the_index(db):
    """Defence in depth: a row that got in another way is still not spent.

    The index is one control on one storage engine. Dropping it here simulates
    a backend without partial-index support, a restore that lost it, or a
    direct write — and proves the resolver refuses rather than taking whichever
    row the query planner returned first.
    """
    db.execute(sa_text("DROP INDEX uq_package_entitlement_single_active"))
    db.commit()

    _publish(db, version=1)
    _publish(db, version=2)

    with pytest.raises(UsageGovernanceUnavailable) as raised:
        _resolve(db)
    assert raised.value.operational_code == "entitlement_version_conflict"


def test_a_document_edited_in_place_is_refused(db):
    """The immutability control doing work, not being asserted.

    A published version edited by a console, a bad migration or a well-meaning
    fix no longer matches the digest published with it.
    """
    row = _publish(db)
    tampered = dict(row.config)
    tampered["compute_units"] = {**tampered["compute_units"], "max_units": 100_000}
    row.config = tampered
    db.commit()

    with pytest.raises(UsageGovernanceUnavailable) as raised:
        _resolve(db)
    assert raised.value.operational_code == "entitlement_document_tampered"


def test_an_unparsable_document_is_refused_rather_than_repaired(db):
    row = _publish(db)
    row.config = {"schema_version": "1.0", "package_key": "free"}  # missing everything
    row.config_digest = "unused"
    db.commit()

    with pytest.raises(UsageGovernanceUnavailable) as raised:
        _resolve(db)
    assert raised.value.operational_code == "entitlement_document_invalid"


def test_a_retired_version_is_not_selected(db):
    _publish(db, status="retired")
    with pytest.raises(UsageGovernanceUnavailable):
        _resolve(db)


def test_a_version_not_yet_effective_is_not_selected(db):
    _publish(db, effective_from=NOW + timedelta(days=1))
    with pytest.raises(UsageGovernanceUnavailable):
        _resolve(db)


def test_a_superseded_version_is_not_selected_but_is_not_deleted(db):
    """Immutable history: the closed version stays readable."""
    _publish(db, version=1, effective_until=NOW - timedelta(hours=1))
    _publish(db, version=2)

    assert _resolve(db).version == 2
    assert db.query(PackageEntitlementVersion).count() == 2


# -------------------------------------------- identity comes from the server


def test_the_resolver_has_no_way_to_read_a_request_supplied_account(db):
    """A05/API1, enforced by signature rather than by a check.

    ``resolve_effective_package`` takes a billing account id and a product id.
    There is no request, payload or claims argument, so a caller who puts
    ``{"org_id": ..., "package": "pro"}`` in a Chat body has nowhere to put it.
    A mass-assignment guard can be forgotten; an absent parameter cannot.
    """
    import inspect

    parameters = inspect.signature(resolve_effective_package).parameters
    assert list(parameters) == ["db", "billing_account_id", "product_id", "now"]
    for forbidden in ("request", "payload", "claims", "token", "package", "plan", "org_id"):
        assert forbidden not in parameters


def test_a_package_key_in_a_payload_shaped_dict_cannot_reach_the_resolver(db):
    """The mass-assignment attempt, spelled out end to end."""
    _publish(db)
    _publish(db, document=_pro_document(), package_key="pro")
    hostile = {"org_id": OTHER_ACCOUNT, "package": "pro", "plan": "enterprise"}
    _subscription(db, org_id=OTHER_ACCOUNT)

    # The authenticated account is the only input. The dict is inert.
    package = resolve_effective_package(db, billing_account_id=ACCOUNT, product_id=PRODUCT, now=NOW)
    assert package.is_free is True
    assert hostile["package"] == "pro"  # unchanged, and unread


# ------------------------------------------------------- the Free v1 document


def test_free_v1_matches_the_owner_approved_policy():
    """Every number traced to the policy document, in one place."""
    doc = FREE_V1_DOCUMENT

    assert doc.compute_units.max_units == 100
    assert doc.compute_units.window_seconds == 24 * 60 * 60
    assert doc.compute_units.carry_over is False

    assert doc.concurrency.max_active_requests == 2
    assert doc.active_context_tokens == 32_768

    amour = doc.request_limits_for(PROFILE_AMOUR, Workload.CHAT)
    assert [(limit.window_seconds, limit.max_requests) for limit in amour] == [(21_600, 12)]

    alpha = doc.request_limits_for(PROFILE_ALPHA, Workload.CHAT)
    assert [(limit.window_seconds, limit.max_requests) for limit in alpha] == [
        (21_600, 3),
        (86_400, 12),
    ]

    cost = doc.provider_cost
    assert cost.window_seconds == 30 * 24 * 60 * 60
    assert cost.target_micro_usd == 2_000_000  # EUR 2.00
    assert cost.hard_ceiling_micro_usd == 3_000_000  # EUR 3.00
    assert cost.compute_unit_micro_usd == 500  # EUR 0.0005


def test_free_v3_matches_the_owner_approved_monthly_ceiling():
    """Free v3 changes ONLY the monthly cost ceiling, to EUR 0.75 / EUR 1.00."""
    from app.entitlements.contracts import document_digest
    from app.entitlements.free_v3 import (
        FREE_V3_DIGEST,
        FREE_V3_DOCUMENT,
    )

    doc = FREE_V3_DOCUMENT

    # The digest recomputes: the published version is immutable and checkable.
    assert document_digest(doc) == FREE_V3_DIGEST

    # The one deliberate change.
    cost = doc.provider_cost
    assert cost.target_micro_usd == 750_000  # EUR 0.75
    assert cost.hard_ceiling_micro_usd == 1_000_000  # EUR 1.00
    assert cost.window_seconds == 30 * 24 * 60 * 60

    # Everything else is unchanged from Free v2.
    assert doc.compute_units.max_units == 100
    assert doc.concurrency.max_active_requests == 2
    assert doc.active_context_tokens == 32_768
    amour = doc.request_limits_for(PROFILE_AMOUR, Workload.CHAT)
    assert [(limit.window_seconds, limit.max_requests) for limit in amour] == [(21_600, 12)]
    alpha = doc.request_limits_for(PROFILE_ALPHA, Workload.CHAT)
    assert [(limit.window_seconds, limit.max_requests) for limit in alpha] == [
        (21_600, 3),
        (86_400, 12),
    ]


def test_free_allows_both_governed_tiers(db):
    _publish(db)
    entitlements = _resolve(db).entitlements
    assert entitlements.allows_profile(PROFILE_AMOUR, Workload.CHAT) is True
    assert entitlements.allows_profile(PROFILE_ALPHA, Workload.CHAT) is True


def test_free_v1_revokes_no_currently_reachable_tier(db):
    """The no-silent-revocation guarantee, checked rather than trusted.

    Free accounts can reach Eco v.01, Homa and Pirouz v2.0 today and no Owner
    decision has withdrawn them. A first governed version that denied every
    unlisted profile would remove them on the day it deployed.
    """
    _publish(db)
    entitlements = _resolve(db).entitlements
    for still_reachable in ("eco.v01", "homa", "pirouz.v20"):
        assert entitlements.allows_profile(still_reachable, Workload.CHAT) is True
    assert entitlements.unlisted_profile_policy == "allow"


def test_free_v1_grants_no_tier_limit_it_was_not_given(db):
    """Ungoverned by tier is not the same as unlimited: CU and cost still bind."""
    _publish(db)
    entitlements = _resolve(db).entitlements
    assert entitlements.request_limits_for("eco.v01", Workload.CHAT) == ()
    assert entitlements.compute_units.max_units == 100
    assert entitlements.provider_cost.hard_ceiling_micro_usd == 3_000_000


def test_the_pending_owner_decisions_are_recorded_as_data(db):
    """A gap the Owner has to close should be greppable, not in a commit message."""
    assert len(PENDING_OWNER_DECISIONS) >= 3
    joined = " ".join(PENDING_OWNER_DECISIONS).lower()
    assert "pirouz vision" in joined
    assert "pro" in joined and "business" in joined and "enterprise" in joined


def test_superseded_policy_names_are_audit_only_and_not_tiers():
    """Aria/Ario are historical references, never a second identity.

    They map to the shipped profile ids for a reader of the 2026-07 policy
    documents, and appear nowhere else — a second name becomes a second
    identity the moment anything resolves by it.
    """
    assert SUPERSEDED_PROFILE_NAMES == {"Aria v0.3": PROFILE_AMOUR, "Ario v0.6": PROFILE_ALPHA}
    assert "Aria v0.3" not in FREE_V1_DOCUMENT.allowed_profile_ids
    assert "Ario v0.6" not in FREE_V1_DOCUMENT.allowed_profile_ids


# ------------------------------------------------- no substrate on this surface


def test_no_provider_model_or_engine_identifier_appears_in_the_document():
    """The public entitlement surface names profiles, never substrate."""
    serialized = json.dumps(FREE_V1_DOCUMENT.model_dump(mode="json")).lower()
    for substrate in (
        "deepseek",
        "v4_flash",
        "v4_pro",
        "moonshot",
        "kimi",
        "zai",
        "glm",
        "ollama",
        "qwen",
        "anthropic",
        "openai",
        "gpt",
        "claude",
        "api.",
        "api_key",
    ):
        assert substrate not in serialized, f"{substrate!r} leaked into the entitlement document"


def test_the_document_carries_no_credential_shaped_field():
    """A02: an entitlement is policy, and policy holds no secrets.

    Matched on whole field names rather than substrings: ``active_context_tokens``
    legitimately contains "token", and a substring check would either fail on it
    forever or be loosened until it stopped catching ``api_token``.
    """
    fields = set(FREE_V1_DOCUMENT.model_dump(mode="json"))
    forbidden = {
        "api_key",
        "apikey",
        "token",
        "access_token",
        "api_token",
        "bearer",
        "secret",
        "client_secret",
        "password",
        "credential",
        "credentials",
        "authorization",
        "private_key",
    }
    assert fields & forbidden == set()
    # ...and no nested field either.
    serialized_keys = set()

    def _walk(value):
        if isinstance(value, dict):
            serialized_keys.update(value)
            for item in value.values():
                _walk(item)
        elif isinstance(value, list):
            for item in value:
                _walk(item)

    _walk(FREE_V1_DOCUMENT.model_dump(mode="json"))
    assert serialized_keys & forbidden == set()


# ---------------------------------------------------------------- money


def test_every_monetary_field_is_an_integer():
    """No binary floating point anywhere a billing decision is made.

    ``0.1 + 0.2 != 0.3``, and a ceiling compared with ``>=`` against an
    accumulated float is a ceiling that drifts in whichever direction the
    rounding happens to go.
    """
    cost = FREE_V1_DOCUMENT.provider_cost
    for value in (
        cost.target_micro_usd,
        cost.hard_ceiling_micro_usd,
        cost.compute_unit_micro_usd,
    ):
        assert isinstance(value, int)
        assert not isinstance(value, bool)


def test_the_ceiling_arithmetic_is_exact():
    """The policy's own worked example, in integers.

    100 CU/day x 30 days x EUR 0.0005 = EUR 1.50, which is what leaves the
    EUR 2.00 target reachable in normal use and the EUR 3.00 ceiling as
    headroom rather than allowance.
    """
    doc = FREE_V1_DOCUMENT
    monthly_micro_usd = doc.compute_units.max_units * 30 * doc.provider_cost.compute_unit_micro_usd
    assert monthly_micro_usd == 1_500_000
    assert monthly_micro_usd < doc.provider_cost.target_micro_usd
    assert doc.provider_cost.target_micro_usd < doc.provider_cost.hard_ceiling_micro_usd


def test_a_ceiling_below_its_target_is_refused():
    from app.entitlements.contracts import ProviderCostCeiling
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="hard_ceiling_micro_usd"):
        ProviderCostCeiling(
            window_seconds=100,
            target_micro_usd=3_000_000,
            hard_ceiling_micro_usd=2_000_000,
            compute_unit_micro_usd=500,
        )


# --------------------------------------------------------- rolling, not calendar


def test_every_limit_is_a_rolling_duration_not_a_calendar_boundary():
    """A midnight counter is spendable twice across one two-minute span.

    It is also a different limit in every timezone. Every window here is a
    duration in seconds, evaluated against a timestamp span.
    """
    doc = FREE_V1_DOCUMENT
    windows = [doc.compute_units.window_seconds, doc.provider_cost.window_seconds]
    for limits in doc.profile_request_limits.values():
        windows.extend(limit.window_seconds for limit in limits)

    assert windows, "no windows to check"
    for window in windows:
        assert isinstance(window, int) and window > 0
    # The approved set, and nothing resembling a calendar day boundary rule.
    assert set(windows) <= {21_600, 86_400, 2_592_000}


def test_windows_are_evaluated_against_an_injected_clock(db):
    """No sleeping, and no hidden dependency on the wall clock."""
    _publish(db)
    _publish(db, document=_pro_document(), package_key="pro")
    _subscription(db, current_period_end=NOW + timedelta(hours=1))

    assert _resolve(db, now=NOW).package_key == "pro"
    assert _resolve(db, now=NOW + timedelta(hours=2)).is_free is True


# -------------------------------------------------- contract-level guarantees


def test_the_document_rejects_an_unknown_field():
    """Mass assignment: an unrecognised key is a refusal, not a silent ignore."""
    payload = FREE_V1_DOCUMENT.model_dump(mode="json")
    payload["max_units"] = 999_999
    with pytest.raises(EntitlementContractError):
        parse_document(payload)


def test_a_limit_on_a_profile_the_package_forbids_is_refused():
    """Almost always a typo'd profile id, enforcing nothing while looking governed."""
    payload = FREE_V1_DOCUMENT.model_dump(mode="json")
    payload["unlisted_profile_policy"] = "deny"
    payload["profile_request_limits"]["amour.v3"] = [  # typo: v3, not v03
        {"window_seconds": 21_600, "max_requests": 12}
    ]
    with pytest.raises(EntitlementContractError, match="does not allow"):
        parse_document(payload)


def test_the_digest_is_stable_across_processes():
    """Same document, same bytes, same digest — or immutability is unfalsifiable."""
    assert document_digest(FREE_V1_DOCUMENT) == FREE_V1_DIGEST
    reparsed = parse_document(FREE_V1_DOCUMENT.model_dump(mode="json"))
    assert document_digest(reparsed) == FREE_V1_DIGEST


def test_the_document_is_immutable_in_memory():
    """Frozen, so a caller cannot widen its own allowance after resolution."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        FREE_V1_DOCUMENT.active_context_tokens = 1_000_000  # type: ignore[misc]


# ------------------------------------------------------------ ledger-free reads


def test_resolving_never_writes(db):
    """A read path must not become a write path.

    The behaviour being replaced created a usage row on read, so merely asking
    what an account was allowed incremented what it had used.
    """
    _publish(db)
    before = db.query(PackageEntitlementVersion).count()
    for _ in range(5):
        _resolve(db)
    assert db.query(PackageEntitlementVersion).count() == before
    assert db.query(Subscription).count() == 0
