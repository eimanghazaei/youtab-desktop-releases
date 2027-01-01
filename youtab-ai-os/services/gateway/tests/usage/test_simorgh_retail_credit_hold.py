"""Retail holds must be account-bound, exact, and atomic on PostgreSQL."""

import uuid
from datetime import UTC, datetime, timedelta
from threading import Lock

import pytest
import sqlalchemy as sa
from app.db.usage_ledger_models import UsageCreditFunding, UsageLedgerEvent, UsageReservation
from app.usage import reservation as lifecycle
from app.usage.contracts import ProviderUsage, UsageRefusalCode, UsageRefused

from .harness import (
    POSTGRES_ONLY,
    PRODUCT,
    WIDE,
    args,
    authority_of,
    new_account,
    publish_variant,
    race,
)
from .test_simorgh_retail_binding import _publish

pytestmark = POSTGRES_ONLY


def _fund(db, account, amount, *, currency="EUR", precision=1_000_000):
    db.add(UsageCreditFunding(
        id=f"fund-{uuid.uuid4().hex}", billing_account_id=account, product_id=PRODUCT,
        currency=currency, units_per_major=precision, amount_units=amount,
        source_kind="owner_grant", source_ref=f"owner-{uuid.uuid4().hex}",
        authorized_by="owner", created_at=datetime.now(UTC),
    ))
    db.flush()


def _request(db, account, authority, *, key=None, code=True):
    return args(
        db, account, authority=authority, key=key,
        usage=ProviderUsage() if code else ProviderUsage(
            uncached_input_tokens=1000, output_tokens=1000,
        ),
    ) | {"correlation_id": f"run-{uuid.uuid4().hex}"}


def test_credit_absent_foreign_and_wrong_precision_refuse_without_ledger(db):
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    request = _request(db, account, authority)
    _fund(db, new_account(), 60_000)
    _fund(db, account, 60_000, precision=100)
    with pytest.raises(UsageRefused) as refusal:
        lifecycle.reserve(db, **request, retail_required=True, retail_code_only=True)
    assert refusal.value.code is UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageReservation)) == 0
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageLedgerEvent)) == 0


def test_exact_boundary_replay_release_and_bound_conflict(db):
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    _fund(db, account, 60_000)
    request = _request(db, account, authority)
    first = lifecycle.reserve(db, **request, retail_required=True, retail_code_only=True)
    assert db.get(UsageReservation, first.reservation_id).retail_reserved_units == 60_000
    assert lifecycle.reserve(db, **request, retail_required=True, retail_code_only=True).replayed
    with pytest.raises(UsageRefused) as other_run:
        lifecycle.reserve(
            db, **(request | {"correlation_id": f"run-{uuid.uuid4().hex}"}),
            retail_required=True, retail_code_only=True,
        )
    assert other_run.value.code is UsageRefusalCode.IDEMPOTENCY_CONFLICT
    with pytest.raises(UsageRefused) as conflict:
        lifecycle.reserve(
            db, **(request | {"estimated_usage": ProviderUsage(output_tokens=1)}),
            retail_required=True, retail_code_only=False,
        )
    assert conflict.value.code is UsageRefusalCode.IDEMPOTENCY_CONFLICT
    with pytest.raises(UsageRefused) as insufficient:
        lifecycle.reserve(
            db, **_request(db, account, authority), retail_required=True,
            retail_code_only=True,
        )
    assert insufficient.value.code is UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT
    lifecycle.release(db, reservation_id=first.reservation_id, billing_account_id=account)
    second = lifecycle.reserve(
        db, **_request(db, account, authority), retail_required=True, retail_code_only=True,
    )
    assert not second.replayed
    assert list(db.scalars(sa.select(UsageLedgerEvent.retail_delta_units).where(
        UsageLedgerEvent.reservation_id == first.reservation_id,
    ).order_by(UsageLedgerEvent.sequence))) == [60_000, -60_000]


def test_code_only_hold_needs_no_physical_engine_binding(db, monkeypatch):
    authority = publish_variant(db, WIDE.model_copy(update={
        "allowed_profile_ids": (*WIDE.allowed_profile_ids, lifecycle.CODE_FIRST_ROUTE_ID),
    }))
    _publish(db, authority.entitlement_version_id, package_key=authority.package_key)
    account = new_account()
    _fund(db, account, 60_000)
    monkeypatch.setattr(lifecycle, "authorized_binding", lambda profile_id: (0, ()))
    def code_request(account_id, *, code=True):
        return _request(db, account_id, authority, code=code) | {
            "engine_id": lifecycle.CODE_FIRST_ROUTE_ID,
            "profile_id": lifecycle.CODE_FIRST_ROUTE_ID,
        }
    with pytest.raises(UsageRefused) as wrong_profile:
        lifecycle.reserve(
            db, **(code_request(account) | {"profile_id": "amour.v03"}),
            retail_required=True, retail_code_only=True,
        )
    assert wrong_profile.value.code is UsageRefusalCode.PROFILE_NOT_ENTITLED
    with pytest.raises(UsageRefused) as foreign:
        lifecycle.reserve(
            db, **code_request(new_account()),
            retail_required=True, retail_code_only=True,
        )
    assert foreign.value.code is UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT
    request = code_request(account)
    hold = lifecycle.reserve(db, **request, retail_required=True, retail_code_only=True)
    row = db.get(UsageReservation, hold.reservation_id)
    assert row.engine_id == "simorgh.code_first" and row.reserved_micro_usd == 0
    assert row.binding_version == 0 and row.authorized_engine_ids == ["simorgh.code_first"]
    assert row.retail_reserved_units == 60_000
    with pytest.raises(UsageRefused):
        lifecycle.reserve(
            db, **code_request(account, code=False),
            retail_required=True, retail_code_only=True,
        )
    for retail_required, code_only in ((True, False), (False, None)):
        with pytest.raises(UsageRefused):
            lifecycle.reserve(
                db, **code_request(account),
                retail_required=retail_required, retail_code_only=code_only,
            )


def test_code_route_refuses_when_owner_has_not_published_its_profile(db):
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    _fund(db, account, 60_000)
    with pytest.raises(UsageRefused) as refusal:
        lifecycle.reserve(
            db, **(_request(db, account, authority) | {
                "engine_id": lifecycle.CODE_FIRST_ROUTE_ID,
                "profile_id": lifecycle.CODE_FIRST_ROUTE_ID,
            }), retail_required=True, retail_code_only=True,
        )
    assert refusal.value.code is UsageRefusalCode.PROFILE_NOT_ENTITLED
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageReservation)) == 0


def test_model_estimate_uses_published_rates_and_refuses_unbounded_usage(db):
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    _fund(db, account, 11_999)
    request = _request(db, account, authority, code=False)
    with pytest.raises(UsageRefused) as refusal:
        lifecycle.reserve(db, **request, retail_required=True, retail_code_only=False)
    assert refusal.value.code is UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT
    _fund(db, account, 1)
    outcome = lifecycle.reserve(db, **request, retail_required=True, retail_code_only=False)
    assert db.get(UsageReservation, outcome.reservation_id).retail_reserved_units == 12_000
    with pytest.raises(UsageRefused) as unbounded:
        lifecycle.reserve(db, **_request(db, new_account(), authority),
                          retail_required=True, retail_code_only=False)
    assert unbounded.value.code is UsageRefusalCode.GOVERNANCE_UNAVAILABLE


def test_two_connections_cannot_spend_one_grant_twice(db, sessions):
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    _fund(db, account, 60_000)
    db.commit()
    def take(session):
        lifecycle.reserve(
            session, **_request(session, account, authority),
            retail_required=True, retail_code_only=True,
        )
    assert sorted(race(sessions, 2, take)) == [
        "granted", UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT.value,
    ]


def test_expiry_and_failure_return_hold_with_immutable_deltas(db):
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    _fund(db, account, 60_000)
    first = lifecycle.reserve(
        db, **_request(db, account, authority), retail_required=True,
        retail_code_only=True, lease_seconds=1,
    )
    now = db.scalar(sa.text("SELECT now()"))
    assert lifecycle.sweep_expired(
        db, billing_account_id=account, product_id=PRODUCT, now=now + timedelta(seconds=2)
    ) == 1
    second = lifecycle.reserve(
        db, **_request(db, account, authority), retail_required=True, retail_code_only=True,
    )
    lifecycle.fail(db, reservation_id=second.reservation_id, billing_account_id=account)
    for reservation_id in (first.reservation_id, second.reservation_id):
        assert list(db.scalars(sa.select(UsageLedgerEvent.retail_delta_units).where(
            UsageLedgerEvent.reservation_id == reservation_id,
        ).order_by(UsageLedgerEvent.sequence))) == [60_000, -60_000]


def test_ledger_insert_cannot_fake_retail_release(db):
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    _fund(db, account, 60_000)
    outcome = lifecycle.reserve(
        db, **_request(db, account, authority), retail_required=True, retail_code_only=True,
    )
    original = db.scalar(sa.select(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == outcome.reservation_id,
    ))
    clone = {column.name: getattr(original, column.name) for column in UsageLedgerEvent.__table__.columns}
    clone.update(id=f"led-{uuid.uuid4().hex}", sequence=2, event_type="released",
                 state_before="reserved", state_after="released", retail_delta_units=0)
    with pytest.raises(sa.exc.DBAPIError), db.begin_nested():
        db.execute(sa.insert(UsageLedgerEvent).values(**clone))
    with pytest.raises(sa.exc.DBAPIError), db.begin_nested():
        db.execute(sa.update(UsageReservation).where(
            UsageReservation.id == outcome.reservation_id,
        ).values(retail_reserved_units=1))


def test_earned_event_consumes_credit_once_and_rejects_forged_amount(db):
    """Ledger-only accounting fixture; task-proof admission is a separate gate."""
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    _fund(db, account, 60_000)
    first = lifecycle.reserve(
        db, **_request(db, account, authority), retail_required=True, retail_code_only=True,
    )
    original = db.scalar(sa.select(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == first.reservation_id,
    ))
    row = {column.name: getattr(original, column.name) for column in UsageLedgerEvent.__table__.columns}
    row.update(id=f"led-{uuid.uuid4().hex}", sequence=2, event_type="settled",
               state_before="reserved", state_after="settled", retail_delta_units=60_000)
    for invalid in (0, 60_001):
        with pytest.raises(sa.exc.DBAPIError), db.begin_nested():
            db.execute(sa.insert(UsageLedgerEvent).values(**(row | {"retail_delta_units": invalid})))
    db.execute(sa.insert(UsageLedgerEvent).values(**row))
    with pytest.raises(sa.exc.DBAPIError), db.begin_nested():
        db.execute(sa.insert(UsageLedgerEvent).values(**(row | {"id": f"led-{uuid.uuid4().hex}", "sequence": 3})))
    reservation = db.get(UsageReservation, first.reservation_id)
    reservation.state = "settled"
    reservation.settled_compute_units = 0
    reservation.settled_micro_usd = 0
    db.flush()
    with pytest.raises(UsageRefused) as refusal:
        lifecycle.reserve(
            db, **_request(db, account, authority), retail_required=True, retail_code_only=True,
        )
    assert refusal.value.code is UsageRefusalCode.RETAIL_CREDIT_INSUFFICIENT
    other_account = new_account()
    _fund(db, other_account, 60_000)
    assert lifecycle.reserve(
        db, **_request(db, other_account, authority), retail_required=True,
        retail_code_only=True,
    ).state.value == "reserved"


def test_retail_run_is_required_unique_and_immutable_across_accounts(db, sessions):
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    first_account, second_account = new_account(), new_account()
    _fund(db, first_account, 60_000)
    _fund(db, second_account, 60_000)
    request = _request(db, first_account, authority)
    with pytest.raises(UsageRefused) as missing:
        lifecycle.reserve(
            db, **(request | {"correlation_id": None}),
            retail_required=True, retail_code_only=True,
        )
    assert missing.value.code is UsageRefusalCode.GOVERNANCE_UNAVAILABLE
    with pytest.raises(UsageRefused) as anonymous:
        lifecycle.reserve(
            db, **(request | {"principal_user_id": None}),
            retail_required=True, retail_code_only=True,
        )
    assert anonymous.value.code is UsageRefusalCode.GOVERNANCE_UNAVAILABLE
    first = lifecycle.reserve(db, **request, retail_required=True, retail_code_only=True)
    reservation = db.get(UsageReservation, first.reservation_id)
    clone = {column.name: getattr(reservation, column.name)
             for column in UsageReservation.__table__.columns}
    clone.update(id=f"res-{uuid.uuid4().hex}", billing_account_id=second_account,
                 tenant_id=second_account, idempotency_key=f"k-{uuid.uuid4().hex}")
    with pytest.raises(sa.exc.DBAPIError), db.begin_nested():
        db.execute(sa.insert(UsageReservation).values(**clone))
    with pytest.raises(sa.exc.DBAPIError), db.begin_nested():
        db.execute(sa.insert(UsageReservation).values(**(clone | {
            "id": f"res-{uuid.uuid4().hex}", "correlation_id": None,
        })))
    with pytest.raises(sa.exc.DBAPIError), db.begin_nested():
        db.execute(sa.insert(UsageReservation).values(**(clone | {
            "id": f"res-{uuid.uuid4().hex}", "correlation_id": f"run-{uuid.uuid4().hex}",
            "principal_user_id": None,
        })))
    for changed in ({"correlation_id": "another-run"}, {"principal_user_id": "other-user"}):
        with pytest.raises(sa.exc.DBAPIError), db.begin_nested():
            db.execute(sa.update(UsageReservation).where(
                UsageReservation.id == first.reservation_id,
            ).values(**changed))
    db.commit()
    with sessions() as second:
        with pytest.raises(UsageRefused) as duplicate:
            lifecycle.reserve(
                second, **(_request(second, second_account, authority) | {
                    "correlation_id": request["correlation_id"],
                }), retail_required=True, retail_code_only=True,
            )
        assert duplicate.value.code is UsageRefusalCode.IDEMPOTENCY_CONFLICT
        second.rollback()
    assert db.get(UsageReservation, first.reservation_id).correlation_id == request["correlation_id"]


def test_two_accounts_racing_for_one_run_cannot_both_reserve(db, sessions):
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    accounts = (new_account(), new_account())
    for account in accounts:
        _fund(db, account, 60_000)
    db.commit()
    gate = Lock()
    pending = list(accounts)
    run_id = f"run-{uuid.uuid4().hex}"

    def take(session):
        with gate:
            account = pending.pop()
        lifecycle.reserve(
            session, **(_request(session, account, authority) | {"correlation_id": run_id}),
            retail_required=True, retail_code_only=True,
        )

    assert sorted(race(sessions, 2, take)) == [
        "granted", UsageRefusalCode.IDEMPOTENCY_CONFLICT.value,
    ]
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageReservation).where(
        UsageReservation.correlation_id == run_id,
    )) == 1
