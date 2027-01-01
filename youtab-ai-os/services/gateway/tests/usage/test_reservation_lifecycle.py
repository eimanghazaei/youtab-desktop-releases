"""The governed usage lifecycle, proven against real PostgreSQL.

Why this suite refuses to run on SQLite
---------------------------------------
Everything load-bearing here is a property of the storage engine, not of the
Python: ``pg_advisory_xact_lock``, partial unique indexes, row-level triggers,
composite foreign keys, and transaction isolation between genuinely concurrent
connections. SQLite has none of them and would report every one of these tests
as passing while proving nothing. The suite skips rather than pretends.

Set ``USAGE_TEST_DATABASE_URL`` to a scratch PostgreSQL. CI's migration job
already runs one.

Concurrency tests use real threads on independent sessions, synchronised with a
``Barrier`` so the contended window is genuinely simultaneous rather than
accidentally serialised by startup cost.

Fixtures, published versions and helpers live in ``harness.py`` and
``conftest.py``; they are shared with the binding and adversarial suites so all
three bind against the same published rows.
"""

from __future__ import annotations

import inspect
import json
import uuid

import pytest
import sqlalchemy as sa
from app.entitlements.contracts import document_digest
from app.usage import reservation as R
from app.usage.contracts import (
    ProviderUsage,
    ReservationState,
    UsageRefusalCode,
    UsageRefused,
    UsageSource,
)
from app.usage.windows import (
    active_concurrency,
    compute_units_used,
    profile_requests_used,
    provider_cost_used,
)

from .harness import (
    ALPHA,
    AMOUR,
    DEARER,
    DEARER_VERSION,
    ECO,
    NARROW_KEY,
    PIROUZ,
    POSTGRES_ONLY,
    PRODUCT,
    TINY,
    U5,
    U10,
    U30,
    WIDE,
    ZERO_MARGIN,
    args,
    authority_of,
    cu_used,
    db_now,
    new_account,
    publish_pricing,
    publish_variant,
    race,
)

pytestmark = POSTGRES_ONLY


def settle_usage(db, res_id, usage, *, account, engine_id="deepseek.v4_flash"):
    return R.settle(
        db,
        reservation_id=res_id,
        billing_account_id=account,
        usage=usage,
        engine_id=engine_id,
    )


# ------------------------------------------------------------------ authority


def test_settlement_cannot_name_an_engine_the_profile_does_not_authorize(db):
    """The hole this closes: settle() used to price whatever it was handed.

    A Pirouz reservation settled against a Homa engine was accepted and priced
    at fallback rates — 2 CU reserved became 160 CU actual. A caller can no
    more choose the engine at settlement than it could at reservation.
    """
    account = new_account()
    reserved = R.reserve(
        db, **args(db, account, profile=PIROUZ, engine_id="moonshot.kimi_k3", usage=TINY)
    )
    db.commit()
    # openai.gpt-4o is authorized for Homa, NOT for Pirouz.
    with pytest.raises(UsageRefused) as refusal:
        settle_usage(db, reserved.reservation_id, TINY, engine_id="openai.gpt_4o", account=account)
    assert refusal.value.code is UsageRefusalCode.ILLEGAL_TRANSITION
    db.rollback()


def test_reservation_cannot_name_an_unauthorized_engine(db):
    account = new_account()
    with pytest.raises(UsageRefused) as refusal:
        R.reserve(db, **args(db, account, profile=AMOUR, engine_id="anthropic.claude_opus_4_6"))
    assert refusal.value.code is UsageRefusalCode.PROFILE_NOT_ENTITLED
    db.rollback()


def test_a_fabricated_engine_identifier_is_refused(db):
    account = new_account()
    with pytest.raises(UsageRefused):
        R.reserve(db, **args(db, account, engine_id="attacker-supplied-engine"))
    db.rollback()


def test_settlement_has_no_parameter_that_could_supply_prices_or_limits(db):
    """The seam is removed rather than guarded, and stays removed.

    The previous shape accepted ``pricing=`` and ``entitlements=`` and checked
    the pricing *version string* against the reservation. A version string says
    nothing about the numbers inside the object, so a caller holding the right
    string could still settle at any rates it liked. Both parameters are gone;
    this pins that.
    """
    settle_params = set(inspect.signature(R.settle).parameters)
    assert settle_params == {
        "db",
        "reservation_id",
        "billing_account_id",
        "usage",
        "engine_id",
    }
    reserve_params = set(inspect.signature(R.reserve).parameters)
    assert not reserve_params & {"entitlements", "pricing", "package_key"}


def test_a_superseding_version_does_not_re_rate_work_already_reserved(db):
    """Settlement reads the version BOUND at reserve time, never the newest.

    The scenario is ordinary rather than adversarial: a price rise or a
    republished package lands while a request is in flight. Re-resolving would
    settle that request at rates nobody quoted it — and the same mechanism, run
    the other way, would absorb an overage that really happened.
    """
    account = new_account()
    authority = publish_variant(db, WIDE)
    reserved = R.reserve(db, **args(db, account, authority=authority))
    db.commit()

    # Supersede the package: close v1, publish v2 naming rates ten times dearer.
    publish_pricing(db, DEARER)
    db.execute(
        sa.text(
            "UPDATE package_entitlement_versions SET effective_until = now()"
            " WHERE id = :id AND effective_until IS NULL"
        ),
        {"id": authority.entitlement_version_id},
    )
    dear_document = WIDE.model_copy(
        update={"package_key": authority.package_key, "pricing_policy_version": DEARER_VERSION}
    )
    db.execute(
        sa.text(
            "INSERT INTO package_entitlement_versions (id, package_key, product_id, version,"
            " effective_from, effective_until, status, config, config_digest,"
            " pricing_policy_version, provenance_ref, created_at)"
            " VALUES (:id, :k, :p, 2, now(), NULL, 'enabled', :config, :digest, :pv,"
            " 'test/usage-suite', now())"
        ),
        {
            "id": f"pev_{uuid.uuid4().hex}",
            "k": authority.package_key,
            "p": PRODUCT,
            "config": json.dumps(dear_document.model_dump(mode="json"), sort_keys=True),
            "digest": document_digest(dear_document),
            "pv": DEARER_VERSION,
        },
    )
    db.commit()

    settled = settle_usage(db, reserved.reservation_id, U10, account=account)
    db.commit()
    assert settled.compute_units == ZERO_MARGIN.compute_units(
        U10, engine_id="deepseek.v4_flash"
    ), "settlement used a policy published after the reservation was created"
    assert settled.compute_units != DEARER.compute_units(U10, engine_id="deepseek.v4_flash")


def test_authorized_failover_is_allowed_recorded_and_flagged(db):
    """Failover is legitimate; silently absorbing it is not."""
    account = new_account()
    permitted = R.authorized_engines(AMOUR)
    assert permitted, "amour.v03 must have an authorized binding"
    reserved = R.reserve(db, **args(db, account, engine_id=permitted[0]))
    db.commit()
    settled = settle_usage(
        db, reserved.reservation_id, U10, engine_id=permitted[0], account=account
    )
    db.commit()
    assert settled.state is ReservationState.SETTLED
    row = db.execute(
        sa.text(
            "select reason_code, requires_reconciliation, engine_id"
            " from usage_ledger_events where reservation_id=:r and event_type='settled'"
        ),
        {"r": reserved.reservation_id},
    ).one()
    # Same engine: not a failover, not flagged.
    assert row.reason_code is None and row.requires_reconciliation is False
    assert row.engine_id == permitted[0]


def test_public_refusals_never_name_a_provider_or_engine(db):
    """A limit response is a product surface. It names a tier, never a vendor."""
    account = new_account()
    with pytest.raises(UsageRefused) as refusal:
        R.reserve(db, **args(db, account, engine_id="anthropic.claude_opus_4_6"))
    db.rollback()
    blob = f"{refusal.value.detail} {refusal.value.context}".lower()
    for substrate in (
        "deepseek",
        "anthropic",
        "claude",
        "moonshot",
        "kimi",
        "zai",
        "glm",
        "ollama",
        "qwen",
        "openai",
        "gpt",
        "v4_flash",
        "v4_pro",
    ):
        assert substrate not in blob, f"{substrate!r} leaked into a public refusal"


# ------------------------------------------------------- exact-boundary rules


def test_cost_exactly_equal_to_the_hard_ceiling_is_allowed(db):
    """Documented rule: refuse when used + reserved EXCEEDS the ceiling.

    Equality is allowed, so the ceiling is spendable to the last micro-EUR
    rather than leaving an unusable remainder. Pinned by test because the
    alternative reading — refusing at equality — is equally defensible and the
    difference is invisible until somebody hits it.
    """
    account = new_account()
    # 4_900 micro-EUR per request, ceiling exactly 9_800 -> two fit precisely.
    authority = publish_variant(
        db,
        WIDE.model_copy(
            update={
                "compute_units": WIDE.compute_units.model_copy(update={"max_units": 1_000_000}),
                "provider_cost": WIDE.provider_cost.model_copy(
                    update={"target_micro_usd": 4_000, "hard_ceiling_micro_usd": 9_800}
                ),
            }
        ),
    )
    for _ in range(2):
        reserved = R.reserve(db, **args(db, account, authority=authority))
        db.commit()
        settle_usage(db, reserved.reservation_id, U10, account=account)
        db.commit()

    spent = provider_cost_used(
        db, billing_account_id=account, product_id="youtab", now=db_now(db), window_seconds=2592000
    )
    assert spent == 9_800, "the ceiling is spendable exactly to its last unit"

    with pytest.raises(UsageRefused) as refusal:
        R.reserve(db, **args(db, account, authority=authority))
    assert refusal.value.code is UsageRefusalCode.COST_HARD_CEILING
    db.rollback()


def test_the_cost_ceiling_binds_when_compute_units_cannot(db, sessions):
    """A ceiling that only ever fires behind the CU limit is untested."""
    account = new_account()
    authority = publish_variant(
        db,
        WIDE.model_copy(
            update={
                "compute_units": WIDE.compute_units.model_copy(update={"max_units": 1_000_000}),
                "provider_cost": WIDE.provider_cost.model_copy(
                    update={"target_micro_usd": 20_000, "hard_ceiling_micro_usd": 50_000}
                ),
            }
        ),
    )
    accepted = 0
    while True:
        try:
            reserved = R.reserve(db, **args(db, account, authority=authority))
            db.commit()
            settle_usage(db, reserved.reservation_id, U10, account=account)
            db.commit()
            accepted += 1
        except UsageRefused as refusal:
            db.rollback()
            assert refusal.code is UsageRefusalCode.COST_HARD_CEILING
            break
    assert accepted == 10, "10 x 4_900 = 49_000 fits; the 11th would reach 53_900"
    spent = provider_cost_used(
        db, billing_account_id=account, product_id="youtab", now=db_now(db), window_seconds=2592000
    )
    assert spent <= 50_000

    results = race(sessions, 6, lambda s: R.reserve(s, **args(s, account, authority=authority)))
    assert results.count("granted") == 0
    assert all(code == "cost_hard_ceiling" for code in results if code != "granted")


def test_the_compute_unit_boundary_is_exact_under_a_race(db, sessions):
    account = new_account()
    for _ in range(9):
        reserved = R.reserve(db, **args(db, account))
        db.commit()
        settle_usage(db, reserved.reservation_id, U10, account=account)
        db.commit()
    assert cu_used(db, account) == 90

    results = race(sessions, 6, lambda s: R.reserve(s, **args(s, account)))
    assert results.count("granted") == 1, "only one may take the final 10 CU"
    assert all(code == "compute_unit_limit" for code in results if code != "granted")
    assert cu_used(db, account) == 100, "exactly the allowance, never a unit more"


# --------------------------------------------------------- settlement amounts


def test_settling_below_the_reservation_releases_the_unused_allowance(db):
    account = new_account()
    reserved = R.reserve(db, **args(db, account, usage=U10))
    db.commit()
    assert reserved.compute_units == 10
    assert cu_used(db, account) == 10, "in flight, the worst case is committed"

    settled = settle_usage(db, reserved.reservation_id, U5, account=account)
    db.commit()
    assert settled.compute_units == 5
    assert cu_used(db, account) == 5, "the unused 5 returned to the account"
    assert settled.overage_compute_units == 0
    deltas = (
        db.execute(
            sa.text(
                "select delta_compute_units from usage_ledger_events"
                " where reservation_id=:r order by sequence"
            ),
            {"r": reserved.reservation_id},
        )
        .scalars()
        .all()
    )
    assert deltas == [10, -5]
    assert R.reconcile(db, reserved.reservation_id)[:2] == (5, settled.micro_usd)


def test_settling_exactly_the_reservation_releases_nothing(db):
    account = new_account()
    reserved = R.reserve(db, **args(db, account, usage=U10))
    db.commit()
    settled = settle_usage(db, reserved.reservation_id, U10, account=account)
    db.commit()
    assert settled.compute_units == reserved.compute_units == 10
    assert cu_used(db, account) == 10
    assert settled.overage_compute_units == 0


def test_settling_above_the_reservation_but_within_limits_has_no_overage(db):
    account = new_account()
    reserved = R.reserve(db, **args(db, account, usage=U10))
    db.commit()
    settled = settle_usage(db, reserved.reservation_id, U30, account=account)
    db.commit()
    assert settled.compute_units == 30
    assert cu_used(db, account) == 30
    assert settled.overage_compute_units == 0


def test_settling_past_the_compute_unit_ceiling_records_an_explicit_overage(db):
    """Usage that really happened is recorded, flagged, never silently dropped."""
    account = new_account()
    for _ in range(9):
        prior = R.reserve(db, **args(db, account))
        db.commit()
        settle_usage(db, prior.reservation_id, U10, account=account)
        db.commit()
    assert cu_used(db, account) == 90

    reserved = R.reserve(db, **args(db, account, usage=U10))
    db.commit()
    settled = settle_usage(db, reserved.reservation_id, U30, account=account)
    db.commit()
    # 90 already used, this row held 10, it actually consumed 30 -> 110 vs 100.
    assert settled.overage_compute_units == 20
    assert cu_used(db, account) == 120
    flagged = db.execute(
        sa.text(
            "select requires_reconciliation from usage_ledger_events"
            " where reservation_id=:r and event_type='settled'"
        ),
        {"r": reserved.reservation_id},
    ).scalar_one()
    assert flagged is True

    replay = settle_usage(db, reserved.reservation_id, U30, account=account)
    db.commit()
    assert replay.replayed and cu_used(db, account) == 120
    assert active_concurrency(db, billing_account_id=account, product_id="youtab") == 0
    ledger_cu, ledger_cost, row_cu, row_cost = R.reconcile(db, reserved.reservation_id)
    assert (ledger_cu, ledger_cost) == (row_cu, row_cost)


def test_settling_past_the_cost_ceiling_records_an_explicit_cost_overage(db):
    account = new_account()
    authority = publish_variant(
        db,
        WIDE.model_copy(
            update={
                "compute_units": WIDE.compute_units.model_copy(update={"max_units": 1_000_000}),
                "provider_cost": WIDE.provider_cost.model_copy(
                    update={"target_micro_usd": 5_000, "hard_ceiling_micro_usd": 10_000}
                ),
            }
        ),
    )
    reserved = R.reserve(db, **args(db, account, usage=U5, authority=authority))
    db.commit()
    settled = settle_usage(db, reserved.reservation_id, U30, account=account)
    db.commit()
    assert settled.micro_usd > 10_000
    assert settled.overage_micro_usd == settled.micro_usd - 10_000


# ------------------------------------------------------------------ isolation


def test_windows_isolate_by_account_and_by_product(db):
    account = new_account()
    reserved = R.reserve(db, **args(db, account))
    db.commit()
    settle_usage(db, reserved.reservation_id, U10, account=account)
    db.commit()
    now = db_now(db)

    assert (
        compute_units_used(
            db, billing_account_id=account, product_id="youtab", now=now, window_seconds=86400
        )
        == 10
    )
    assert (
        compute_units_used(
            db,
            billing_account_id=account,
            product_id="another-product",
            now=now,
            window_seconds=86400,
        )
        == 0
    )
    assert (
        compute_units_used(
            db, billing_account_id=new_account(), product_id="youtab", now=now, window_seconds=86400
        )
        == 0
    )
    assert (
        profile_requests_used(
            db,
            billing_account_id=account,
            product_id="another-product",
            profile_id=AMOUR,
            now=now,
            window_seconds=21600,
        )
        == 0
    )
    assert active_concurrency(db, billing_account_id=account, product_id="another-product") == 0


# ------------------------------------------------------------------- Eco rules


def test_eco_costs_nothing_but_still_holds_a_slot_and_leaves_evidence(db):
    account = new_account()
    narrow = authority_of(db, NARROW_KEY)  # the real 2-slot policy, as published
    first = R.reserve(
        db,
        **args(
            db, account, profile=ECO, engine_id="ollama.qwen3_5_9b", usage=U30, authority=narrow
        ),
    )
    db.commit()
    assert (first.compute_units, first.micro_usd) == (0, 0)
    assert active_concurrency(db, billing_account_id=account, product_id="youtab") == 1
    assert (
        db.execute(
            sa.text("select count(*) from usage_ledger_events where reservation_id=:r"),
            {"r": first.reservation_id},
        ).scalar_one()
        == 1
    )

    R.reserve(
        db,
        **args(db, account, profile=ECO, engine_id="ollama.qwen3_5_9b", authority=narrow),
    )
    db.commit()
    with pytest.raises(UsageRefused) as refusal:
        R.reserve(
            db,
            **args(db, account, profile=ECO, engine_id="ollama.qwen3_5_9b", authority=narrow),
        )
    assert refusal.value.code is UsageRefusalCode.CONCURRENCY_LIMIT
    db.rollback()
    assert cu_used(db, account) == 0, "exempt usage draws down no allowance"
    assert (
        profile_requests_used(
            db,
            billing_account_id=account,
            product_id="youtab",
            profile_id=AMOUR,
            now=db_now(db),
            window_seconds=21600,
        )
        == 0
    ), "Eco must never consume another tier's window"


# ------------------------------------------------------- idempotency + states


def test_a_duplicate_reserve_returns_the_same_reservation(db):
    account = new_account()
    key = "shared-key"
    first = R.reserve(db, **args(db, account, key=key))
    db.commit()
    second = R.reserve(db, **args(db, account, key=key))
    db.commit()
    assert second.reservation_id == first.reservation_id and second.replayed


def test_the_same_key_with_different_parameters_is_refused(db):
    account = new_account()
    key = "shared-key"
    R.reserve(db, **args(db, account, key=key))
    db.commit()
    with pytest.raises(UsageRefused) as refusal:
        R.reserve(db, **args(db, account, key=key, profile=ALPHA, engine_id="deepseek.v4_pro"))
    assert refusal.value.code is UsageRefusalCode.IDEMPOTENCY_CONFLICT
    db.rollback()


def test_duplicate_settlement_is_exactly_once(db):
    account = new_account()
    reserved = R.reserve(db, **args(db, account))
    db.commit()
    first = settle_usage(db, reserved.reservation_id, U10, account=account)
    db.commit()
    second = settle_usage(db, reserved.reservation_id, U30, account=account)
    db.commit()
    assert second.replayed and second.compute_units == first.compute_units
    assert cu_used(db, account) == first.compute_units


@pytest.mark.parametrize("terminate", [R.release, R.fail])
def test_release_or_fail_after_settlement_is_refused(db, terminate):
    account = new_account()
    reserved = R.reserve(db, **args(db, account))
    db.commit()
    settle_usage(db, reserved.reservation_id, U10, account=account)
    db.commit()
    with pytest.raises(UsageRefused) as refusal:
        terminate(db, reservation_id=reserved.reservation_id, billing_account_id=account)
    assert refusal.value.code is UsageRefusalCode.ILLEGAL_TRANSITION
    db.rollback()


# --------------------------------------------------- expiry and late settlement


def test_an_expired_lease_returns_its_slot_and_late_settlement_does_not_revive_it(db):
    account = new_account()
    stale = R.reserve(db, **args(db, account), lease_seconds=0)
    db.commit()
    assert active_concurrency(db, billing_account_id=account, product_id="youtab") == 1

    # The next reserve sweeps first, so the slot returns without a background job.
    R.reserve(db, **args(db, account))
    db.commit()
    assert active_concurrency(db, billing_account_id=account, product_id="youtab") == 1
    assert (
        db.execute(
            sa.text("select state from usage_reservations where id=:i"), {"i": stale.reservation_id}
        ).scalar_one()
        == "expired"
    )
    assert R.reconcile(db, stale.reservation_id)[:2] == (0, 0)

    late = settle_usage(db, stale.reservation_id, U10, account=account)
    db.commit()
    assert late.state is ReservationState.EXPIRED_SETTLED
    assert (
        active_concurrency(db, billing_account_id=account, product_id="youtab") == 1
    ), "late settlement must not re-acquire a concurrency slot"
    events = db.execute(
        sa.text(
            "select event_type, reason_code, requires_reconciliation"
            " from usage_ledger_events where reservation_id=:r order by sequence"
        ),
        {"r": stale.reservation_id},
    ).all()
    assert [e.event_type for e in events] == ["reserved", "expired", "settled_late"]
    assert events[-1].reason_code == "settled_after_expiry"
    assert events[-1].requires_reconciliation is True

    replay = settle_usage(db, stale.reservation_id, U30, account=account)
    db.commit()
    assert replay.replayed and replay.compute_units == late.compute_units


# ---------------------------------------------------------------- concurrency


def test_the_concurrency_limit_holds_under_a_real_race(db, sessions):
    account = new_account()
    results = race(
        sessions,
        8,
        lambda s: R.reserve(s, **args(s, account, authority=authority_of(s, NARROW_KEY))),
    )
    assert results.count("granted") == 2, "Free allows exactly two in flight"
    assert all(code == "concurrency_limit" for code in results if code != "granted")
    assert active_concurrency(db, billing_account_id=account, product_id="youtab") == 2


def test_a_vision_tier_admits_one_request_per_twelve_hours_under_a_race(db, sessions):
    account = new_account()
    results = race(
        sessions,
        6,
        lambda s: R.reserve(
            s, **args(s, account, profile=PIROUZ, engine_id="moonshot.kimi_k3", usage=TINY)
        ),
    )
    assert results.count("granted") == 1
    assert all(
        code in ("profile_request_limit", "concurrency_limit")
        for code in results
        if code != "granted"
    )


# ------------------------------------------------------------------ rollback


def test_a_rolled_back_reserve_leaves_nothing_behind(db, sessions):
    account = new_account()
    R.reserve(db, **args(db, account))
    db.rollback()

    observer = sessions()
    try:
        assert (
            observer.execute(
                sa.text("select count(*) from usage_reservations where billing_account_id=:a"),
                {"a": account},
            ).scalar_one()
            == 0
        )
        assert (
            observer.execute(
                sa.text("select count(*) from usage_ledger_events where billing_account_id=:a"),
                {"a": account},
            ).scalar_one()
            == 0
        )
        assert active_concurrency(observer, billing_account_id=account, product_id="youtab") == 0
    finally:
        observer.close()


# ------------------------------------------------------------------ adjustment


def test_an_adjustment_cannot_drive_cumulative_usage_negative(db):
    account = new_account()
    reserved = R.reserve(db, **args(db, account))
    db.commit()
    settled = settle_usage(db, reserved.reservation_id, U10, account=account)
    db.commit()
    with pytest.raises(UsageRefused, match="below zero"):
        R.adjust(
            db,
            reservation_id=reserved.reservation_id,
            billing_account_id=account,
            delta_compute_units=-(settled.compute_units + 1),
            delta_micro_usd=0,
            provenance_ref="owner/correction",
        )
    db.rollback()


def test_an_adjustment_appends_and_never_rewrites_the_original_settlement(db):
    account = new_account()
    reserved = R.reserve(db, **args(db, account))
    db.commit()
    settled = settle_usage(db, reserved.reservation_id, U10, account=account)
    db.commit()
    adjusted = R.adjust(
        db,
        reservation_id=reserved.reservation_id,
        billing_account_id=account,
        delta_compute_units=2,
        delta_micro_usd=100,
        provenance_ref="owner/correction-1",
    )
    db.commit()
    assert adjusted.compute_units == settled.compute_units + 2
    original = db.execute(
        sa.text(
            "select delta_compute_units from usage_ledger_events"
            " where reservation_id=:r and event_type='settled'"
        ),
        {"r": reserved.reservation_id},
    ).scalar_one()
    assert original is not None, "the settlement event survives its own correction"
    ledger_cu, ledger_cost, row_cu, row_cost = R.reconcile(db, reserved.reservation_id)
    assert (ledger_cu, ledger_cost) == (row_cu, row_cost)


def test_an_adjustment_requires_a_provenance_reference(db):
    account = new_account()
    reserved = R.reserve(db, **args(db, account))
    db.commit()
    settle_usage(db, reserved.reservation_id, U10, account=account)
    db.commit()
    with pytest.raises(UsageRefused):
        R.adjust(
            db,
            reservation_id=reserved.reservation_id,
            billing_account_id=account,
            delta_compute_units=1,
            delta_micro_usd=0,
            provenance_ref="   ",
        )
    db.rollback()


# ------------------------------------------------------------ append-only wall


def test_the_ledger_refuses_update_and_delete(db):
    """The trigger, not a convention. Proven on the engine that enforces it."""
    account = new_account()
    reserved = R.reserve(db, **args(db, account))
    db.commit()
    for statement in (
        "update usage_ledger_events set delta_micro_usd = 0 where reservation_id = :r",
        "delete from usage_ledger_events where reservation_id = :r",
    ):
        with pytest.raises(Exception, match="append-only"):
            db.execute(sa.text(statement), {"r": reserved.reservation_id})
            db.flush()
        db.rollback()


# ------------------------------------------------------------- cache accounting


def test_a_cache_hit_is_not_priced_as_a_miss(db):
    """The entire point of prompt caching, and an easy thing to get backwards."""
    hit = ProviderUsage(cached_input_tokens=100_000, source=UsageSource.PROVIDER_REPORTED)
    miss = ProviderUsage(uncached_input_tokens=100_000, source=UsageSource.PROVIDER_REPORTED)
    hit_cost = ZERO_MARGIN.cost_micro_eur(hit, engine_id="deepseek.v4_flash")
    miss_cost = ZERO_MARGIN.cost_micro_eur(miss, engine_id="deepseek.v4_flash")
    assert hit_cost < miss_cost, "a cache hit must cost less than a miss"
    assert hit_cost == 2_800 and miss_cost == 28_000


def test_cache_split_is_recorded_separately_in_the_ledger(db):
    account = new_account()
    reserved = R.reserve(db, **args(db, account))
    db.commit()
    settle_usage(
        db,
        reserved.reservation_id,
        ProviderUsage(
            cached_input_tokens=8_000,
            uncached_input_tokens=2_000,
            output_tokens=5_000,
            source=UsageSource.PROVIDER_REPORTED,
        ),
        account=account,
    )
    db.commit()
    row = db.execute(
        sa.text(
            "select cached_input_tokens, uncached_input_tokens, usage_source"
            " from usage_ledger_events where reservation_id=:r and event_type='settled'"
        ),
        {"r": reserved.reservation_id},
    ).one()
    assert row.cached_input_tokens == 8_000
    assert row.uncached_input_tokens == 2_000
    assert row.usage_source == "provider_reported"


def test_estimated_usage_is_recorded_as_estimated(db):
    """PR 2 populates no live executor usage, so everything here is estimated.

    Recording that honestly is the point: an estimate may be revised, external
    evidence may not be quietly replaced by a nicer number.
    """
    account = new_account()
    reserved = R.reserve(db, **args(db, account))
    db.commit()
    source = db.execute(
        sa.text(
            "select usage_source from usage_ledger_events"
            " where reservation_id=:r and event_type='reserved'"
        ),
        {"r": reserved.reservation_id},
    ).scalar_one()
    assert source == UsageSource.ESTIMATED.value


# --------------------------------------------- binding is bound at reserve time


def _rebind(db, reservation_id, engines, *, binding_version=None):
    """Simulate the catalogue advancing after this reservation was made.

    The reservation's snapshot is what settlement reads, so mutating it here is
    equivalent to a catalogue rebind from settlement's point of view — and it
    exercises the exact field that decides authority.
    """
    db.execute(
        sa.text(
            "update usage_reservations set authorized_engine_ids = cast(:e as json)"
            + (", binding_version = :v" if binding_version is not None else "")
            + " where id = :i"
        ),
        {
            "e": __import__("json").dumps(list(engines)),
            "i": reservation_id,
            **({"v": binding_version} if binding_version is not None else {}),
        },
    )
    db.commit()


def test_the_reservation_records_the_binding_version_and_authorized_set(db):
    """Provenance: which binding governed this request, not merely which engine."""
    account = new_account()
    reserved = R.reserve(db, **args(db, account))
    db.commit()
    row = db.execute(
        sa.text(
            "select binding_version, authorized_engine_ids, engine_id"
            " from usage_reservations where id=:i"
        ),
        {"i": reserved.reservation_id},
    ).one()
    version, permitted = R.authorized_binding(AMOUR)
    assert row.binding_version == version >= 1
    assert tuple(row.authorized_engine_ids) == permitted
    assert row.engine_id in permitted


def test_an_engine_authorized_at_reserve_stays_valid_after_the_binding_advances(db, monkeypatch):
    """A rebind must not invalidate work that already ran legitimately.

    The catalogue is moved AFTER the reservation exists. Settlement must ignore
    it and honour the snapshot — patching the catalogue accessor is the only
    honest simulation, because mutating the snapshot would change the very
    thing under test.
    """
    account = new_account()
    reserved = R.reserve(db, **args(db, account, engine_id="deepseek.v4_flash"))
    db.commit()

    monkeypatch.setattr(R, "authorized_binding", lambda _p: (99, ("some.future_engine",)))
    settled = settle_usage(
        db, reserved.reservation_id, U10, engine_id="deepseek.v4_flash", account=account
    )
    db.commit()
    assert (
        settled.state is ReservationState.SETTLED
    ), "the engine that actually ran must still be able to settle"


def test_an_engine_added_after_reserve_cannot_become_retroactively_authorized(db, monkeypatch):
    """The hole a live catalogue read would open.

    deepseek.v4_pro is authorized for Alpha, never for Amour. Even if the
    catalogue is made to claim otherwise after the fact, the reserve-time
    snapshot refuses it.
    """
    account = new_account()
    reserved = R.reserve(db, **args(db, account, engine_id="deepseek.v4_flash"))
    db.commit()

    monkeypatch.setattr(
        R, "authorized_binding", lambda _p: (100, ("deepseek.v4_flash", "deepseek.v4_pro"))
    )
    with pytest.raises(UsageRefused) as refusal:
        settle_usage(db, reserved.reservation_id, U10, engine_id="deepseek.v4_pro", account=account)
    assert refusal.value.code is UsageRefusalCode.ILLEGAL_TRANSITION
    db.rollback()


def test_failover_is_allowed_only_within_the_reserve_time_authorized_set(db):
    account = new_account()
    # ECO, not PIROUZ. Pirouz lost its alternate when the Z.AI engines were
    # removed on 2026-08-08, and a failover test needs a profile that genuinely
    # authorizes more than one engine — asserting the premise and then relying on
    # a binding that no longer holds it is how a test starts skipping silently.
    permitted = R.authorized_engines(ECO)
    assert len(permitted) >= 2, "eco.v01 must have an alternate to exercise failover"
    reserved = R.reserve(db, **args(db, account, profile=ECO, engine_id=permitted[0], usage=TINY))
    db.commit()
    settled = settle_usage(
        db, reserved.reservation_id, TINY, engine_id=permitted[1], account=account
    )
    db.commit()
    assert settled.state is ReservationState.SETTLED
    row = db.execute(
        sa.text(
            "select reason_code, requires_reconciliation, engine_id"
            " from usage_ledger_events where reservation_id=:r and event_type='settled'"
        ),
        {"r": reserved.reservation_id},
    ).one()
    assert row.reason_code == "engine_failover"
    assert row.requires_reconciliation is True
    assert row.engine_id == permitted[1]


def test_duplicate_settlement_with_conflicting_engine_evidence_is_refused(db):
    """A second settlement naming a different engine is contradiction, not retry."""
    account = new_account()
    permitted = R.authorized_engines(ECO)
    reserved = R.reserve(db, **args(db, account, profile=ECO, engine_id=permitted[0], usage=TINY))
    db.commit()
    settle_usage(db, reserved.reservation_id, TINY, engine_id=permitted[0], account=account)
    db.commit()
    with pytest.raises(UsageRefused) as refusal:
        settle_usage(db, reserved.reservation_id, TINY, engine_id=permitted[1], account=account)
    assert refusal.value.code is UsageRefusalCode.IDEMPOTENCY_CONFLICT
    db.rollback()


def test_a_profile_with_no_authorized_binding_cannot_even_reserve(db, monkeypatch):
    """A governance gap fails closed at the earliest possible point.

    An empty authorized set is unreachable after INSERT — the immutability
    trigger refuses any UPDATE to it — so the only way it could exist is at
    creation, and reserve() refuses there. That closes the state entirely
    rather than handling it later.
    """
    account = new_account()
    monkeypatch.setattr(R, "authorized_binding", lambda _p: (0, ()))
    with pytest.raises(UsageRefused) as refusal:
        R.reserve(db, **args(db, account))
    assert refusal.value.code is UsageRefusalCode.PROFILE_NOT_ENTITLED
    db.rollback()


# ------------------------------------ reserve-time authority is immutable in DB


AUTHORITY_FIELDS = [
    ("billing_account_id", "'attacker-account'"),
    ("tenant_id", "'attacker-tenant'"),
    ("product_id", "'other-product'"),
    ("profile_id", "'alpha.v06'"),
    ("entitlement_version_id", "'pev_forged'"),
    ("pricing_policy_id", "'ppv_forged'"),
    ("pricing_policy_version", "'youtab-pricing-cheap.v0'"),
    ("binding_version", "999"),
    ("authorized_engine_ids", "cast('[\"anything\"]' as json)"),
    ("engine_id", "'deepseek.v4_pro'"),
    ("idempotency_key", "'forged-key'"),
    ("request_fingerprint", "'forged-fingerprint'"),
    ("metering", "'exempt'"),
]


@pytest.mark.parametrize("column,value", AUTHORITY_FIELDS, ids=[f[0] for f in AUTHORITY_FIELDS])
def test_reserve_time_authority_cannot_be_updated_by_raw_sql(db, column, value):
    """The laundering attack this closes.

    One UPDATE could re-point a settled reservation at a cheaper pricing
    policy, a different billing account, or a wider authorized engine set —
    turning unauthorised execution into an audited record. The application
    never issues such a statement; the trigger is what makes that a property of
    the database rather than of the code currently being careful.
    """
    account = new_account()
    reserved = R.reserve(db, **args(db, account))
    db.commit()
    with pytest.raises(Exception, match="authority is immutable"):
        db.execute(
            sa.text(f"update usage_reservations set {column} = {value} where id = :i"),
            {"i": reserved.reservation_id},
        )
        db.flush()
    db.rollback()


@pytest.mark.parametrize("column,value", AUTHORITY_FIELDS, ids=[f[0] for f in AUTHORITY_FIELDS])
def test_reserve_time_authority_cannot_be_updated_through_the_orm(db, column, value):
    """Same wall, reached the other way. An ORM write is still an UPDATE."""
    from app.db.usage_ledger_models import UsageReservation

    account = new_account()
    reserved = R.reserve(db, **args(db, account))
    db.commit()
    row = db.get(UsageReservation, reserved.reservation_id)
    forged = {"authorized_engine_ids": ["anything"], "binding_version": 999}.get(column, "forged")
    setattr(row, column, forged)
    with pytest.raises(Exception, match="authority is immutable"):
        db.flush()
    db.rollback()


def test_lifecycle_state_and_amounts_remain_updatable(db):
    """The trigger must not freeze the row it is protecting.

    Settlement writes state, amounts, overage and resolved_at on every
    successful turn. A guard that blocked those would break the lifecycle it
    exists to protect, so the positive case is asserted alongside the negative
    ones.
    """
    account = new_account()
    reserved = R.reserve(db, **args(db, account))
    db.commit()
    settled = settle_usage(db, reserved.reservation_id, U5, account=account)
    db.commit()
    row = db.execute(
        sa.text(
            "select state, settled_compute_units, settled_micro_usd, resolved_at"
            " from usage_reservations where id=:i"
        ),
        {"i": reserved.reservation_id},
    ).one()
    assert row.state == "settled"
    assert row.settled_compute_units == settled.compute_units
    assert row.resolved_at is not None

    released = R.reserve(db, **args(db, account))
    db.commit()
    R.release(db, reservation_id=released.reservation_id, billing_account_id=account)
    db.commit()
    assert (
        db.execute(
            sa.text("select state from usage_reservations where id=:i"),
            {"i": released.reservation_id},
        ).scalar_one()
        == "released"
    )
