"""One earned code charge requires a durable Brain proof and one account hold."""

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier

import pytest
import sqlalchemy as sa
from app.brain.contracts import BrainRequest, Principal
from app.brain.journal import BrainJournal
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain
from app.commerce.tax_policy import (
    SIMORGH_API_TAX_PRODUCT_ID,
    TaxPolicyError,
    active_policy,
    publish_policy,
)
from app.db.usage_ledger_models import UsageLedgerEvent, UsageReservation
from app.usage import purchases
from app.usage import reservation as lifecycle
from app.usage.contracts import UsageRefused

from .harness import POSTGRES_ONLY, PRODUCT, WIDE, authority_of, new_account, publish_variant
from .test_simorgh_owner_credit_grants import _customer
from .test_simorgh_purchase_intent import IDENTITIES, _payment
from .test_simorgh_retail_binding import _publish
from .test_simorgh_retail_credit_hold import _fund, _request

pytestmark = POSTGRES_ONLY


async def _turn(sessions, account):
    brain = SimorghBrain(
        memory=BrainMemory(),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=sessions),
    )
    request = BrainRequest(
        request_id=f"retail-{uuid.uuid4().hex}",
        principal=Principal(tenant_id=account, user_id="user-1", surface="inference"),
        utterance="19*23",
    )
    turn = brain.begin(request)
    await turn.prepare(recall_memory=False)
    turn.note_code_verified(capability="arithmetic.exact", response="437")
    return request, await turn.complete("437", persist_memory=False)


async def _hold(db, sessions, *, code=True):
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    _fund(db, account, 60_000)
    request, result = await _turn(sessions, account)
    reserve = _request(db, account, authority, code=code) | {
        "correlation_id": result.brain_run_id,
    }
    outcome = lifecycle.reserve(
        db, **reserve, retail_required=True, retail_code_only=code,
    )
    db.commit()
    return account, request, result, outcome


async def test_code_only_route_can_earn_without_a_physical_engine(db, sessions, monkeypatch):
    authority = publish_variant(db, WIDE.model_copy(update={
        "allowed_profile_ids": (*WIDE.allowed_profile_ids, lifecycle.CODE_FIRST_ROUTE_ID),
    }))
    _publish(db, authority.entitlement_version_id, package_key=authority.package_key)
    account = new_account()
    _fund(db, account, 60_000)
    request, result = await _turn(sessions, account)
    monkeypatch.setattr(lifecycle, "authorized_binding", lambda profile_id: (0, ()))
    hold = lifecycle.reserve(
        db, **(_request(db, account, authority) | {
            "engine_id": lifecycle.CODE_FIRST_ROUTE_ID,
            "profile_id": lifecycle.CODE_FIRST_ROUTE_ID,
            "correlation_id": result.brain_run_id,
        }), retail_required=True, retail_code_only=True,
    )
    db.commit()
    earned = lifecycle.settle_verified_code(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, result=result,
    )
    assert earned.earned_retail_units == 60_000 and earned.state.value == "settled"


def _reverse_payment(db, monkeypatch, account):
    payer = _customer(db, account)
    try:
        active_policy(db, product_id=SIMORGH_API_TAX_PRODUCT_ID)
    except TaxPolicyError:
        publish_policy(
            db, product_id=SIMORGH_API_TAX_PRODUCT_ID,
            vat_basis_points=2100, actor_user_id="owner", reason="settlement reversal test",
        )
    monkeypatch.setattr(purchases, "resolve_authority", lambda db, **kwargs: authority_of(db))
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=100, idempotency_key=f"attempt:{uuid.uuid4().hex}", **IDENTITIES,
    )
    purchases.apply_verified_payment(db, payment=_payment(row))
    reversed_row, _ = purchases.apply_verified_payment(
        db, payment=_payment(row, refunded_cents=100),
    )
    assert reversed_row.state == "refunded"


async def test_refund_after_hold_refuses_settlement_and_replay(db, sessions, monkeypatch):
    account, request, result, hold = await _hold(db, sessions)
    _reverse_payment(db, monkeypatch, account)
    for _ in range(2):
        with pytest.raises(UsageRefused, match="payment reversal requires reconciliation"):
            lifecycle.settle_verified_code(
                db, reservation_id=hold.reservation_id, billing_account_id=account,
                request=request, result=result,
            )
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.reservation_id,
        UsageLedgerEvent.event_type == "settled",
    )) == 0
    assert db.get(UsageReservation, hold.reservation_id).state == "reserved"


async def test_refund_after_hold_refuses_reservation_replay_and_new_key(
    db, sessions, monkeypatch,
):
    account, _, result, hold = await _hold(db, sessions)
    original = db.get(UsageReservation, hold.reservation_id)
    retry = _request(
        db, account, authority_of(db), key=original.idempotency_key,
    ) | {"correlation_id": result.brain_run_id}
    _reverse_payment(db, monkeypatch, account)
    for attempt in (retry, retry | {"idempotency_key": f"k-{uuid.uuid4().hex}"}):
        with pytest.raises(UsageRefused, match="payment reversal requires reconciliation"):
            lifecycle.reserve(db, **attempt, retail_required=True, retail_code_only=True)
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.reservation_id,
    )) == 1


async def test_foreign_refund_does_not_block_reservation_replay(db, sessions, monkeypatch):
    account, _, result, hold = await _hold(db, sessions)
    original = db.get(UsageReservation, hold.reservation_id)
    _reverse_payment(db, monkeypatch, new_account())
    retry = _request(
        db, account, authority_of(db), key=original.idempotency_key,
    ) | {"correlation_id": result.brain_run_id}
    assert lifecycle.reserve(
        db, **retry, retail_required=True, retail_code_only=True,
    ).replayed


async def test_refund_does_not_change_internal_reservation_replay(db, sessions, monkeypatch):
    account, _, _, _ = await _hold(db, sessions)
    _reverse_payment(db, monkeypatch, account)
    internal = _request(db, account, authority_of(db))
    first = lifecycle.reserve(db, **internal)
    assert not first.replayed
    assert lifecycle.reserve(db, **internal).replayed


async def test_foreign_refund_does_not_block_settlement(db, sessions, monkeypatch):
    account, request, result, hold = await _hold(db, sessions)
    _reverse_payment(db, monkeypatch, new_account())
    outcome = lifecycle.settle_verified_code(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, result=result,
    )
    assert outcome.state.value == "settled"


async def test_refund_after_settlement_refuses_answer_replay(db, sessions, monkeypatch):
    account, request, result, hold = await _hold(db, sessions)
    lifecycle.settle_verified_code(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, result=result,
    )
    db.commit()
    _reverse_payment(db, monkeypatch, account)
    with pytest.raises(UsageRefused, match="payment reversal requires reconciliation"):
        lifecycle.settle_verified_code(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, result=result,
        )
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.reservation_id,
        UsageLedgerEvent.event_type == "settled",
    )) == 1


async def test_verified_code_charge_is_durable_once_and_consumes_credit(db, sessions):
    account, request, result, hold = await _hold(db, sessions)
    first = lifecycle.settle_verified_code(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, result=result,
    )
    assert first.state.value == "settled" and not first.replayed
    assert first.earned_retail_units == 60_000
    db.commit()
    replay = lifecycle.settle_verified_code(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, result=result,
    )
    assert replay.replayed and replay.earned_retail_units == 60_000
    with pytest.raises(UsageRefused):
        lifecycle.settle_verified_code(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, result=result.model_copy(update={"content": "438"}),
        )
    db.commit()
    with sessions() as inspect:
        events = list(inspect.scalars(sa.select(UsageLedgerEvent).where(
            UsageLedgerEvent.reservation_id == hold.reservation_id,
        ).order_by(UsageLedgerEvent.sequence)))
        assert [event.event_type for event in events] == ["reserved", "settled"]
        assert [event.retail_delta_units for event in events] == [60_000, 60_000]
        assert events[1].engine_id is None
        assert events[1].reason_code == "verified_code_task"
        assert events[1].uncached_input_tokens == events[1].output_tokens == 0
        assert inspect.get(UsageReservation, hold.reservation_id).state == "settled"
        with pytest.raises(UsageRefused, match="credit is insufficient"):
            lifecycle.reserve(
                inspect, **_request(inspect, account, authority_of(inspect)),
                retail_required=True, retail_code_only=True,
            )


async def test_foreign_changed_result_and_model_mode_cannot_earn(db, sessions):
    account, request, result, hold = await _hold(db, sessions)
    for owner, candidate in (
        (new_account(), result),
        (account, result.model_copy(update={"content": "438"})),
    ):
        with pytest.raises(UsageRefused):
            lifecycle.settle_verified_code(
                db, reservation_id=hold.reservation_id, billing_account_id=owner,
                request=request, result=candidate,
            )
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.reservation_id,
        UsageLedgerEvent.event_type == "settled",
    )) == 0
    lifecycle.release(db, reservation_id=hold.reservation_id, billing_account_id=account)
    with pytest.raises(UsageRefused):
        lifecycle.settle_verified_code(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, result=result,
        )
    db.commit()


async def test_model_mode_cannot_be_relabelled_as_code(db, sessions):
    other, model_request, model_result, model_hold = await _hold(db, sessions, code=False)
    with pytest.raises(UsageRefused, match="code-only hold unavailable"):
        lifecycle.settle_verified_code(
            db, reservation_id=model_hold.reservation_id, billing_account_id=other,
            request=model_request, result=model_result,
        )


async def test_rolled_back_or_expired_work_never_earns(db, sessions):
    account, request, result, hold = await _hold(db, sessions)
    lifecycle.settle_verified_code(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, result=result,
    )
    db.rollback()
    with sessions() as inspect:
        assert inspect.get(UsageReservation, hold.reservation_id).state == "reserved"
        assert inspect.scalar(sa.select(sa.func.count()).select_from(UsageLedgerEvent).where(
            UsageLedgerEvent.reservation_id == hold.reservation_id,
            UsageLedgerEvent.event_type == "settled",
        )) == 0
    lifecycle.sweep_expired(
        db, billing_account_id=account, product_id=PRODUCT,
        now=lifecycle._db_now(db) + timedelta(hours=1),
    )
    with pytest.raises(UsageRefused):
        lifecycle.settle_verified_code(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, result=result,
        )
    db.commit()
    assert db.get(UsageReservation, hold.reservation_id).state == "expired"


async def test_elapsed_unswept_code_hold_never_earns(db, sessions, monkeypatch):
    account, request, result, hold = await _hold(db, sessions)
    expiry = db.get(UsageReservation, hold.reservation_id).lease_expires_at
    monkeypatch.setattr(lifecycle, "_db_now", lambda db: expiry + timedelta(seconds=1))
    with pytest.raises(UsageRefused, match="code hold has expired"):
        lifecycle.settle_verified_code(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, result=result,
        )
    assert db.get(UsageReservation, hold.reservation_id).state == "reserved"
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.reservation_id,
        UsageLedgerEvent.event_type == "settled",
    )) == 0


async def test_already_earned_code_replay_survives_lease_expiry(db, sessions, monkeypatch):
    account, request, result, hold = await _hold(db, sessions)
    original = lifecycle.settle_verified_code(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, result=result,
    )
    db.commit()
    expiry = db.get(UsageReservation, hold.reservation_id).lease_expires_at
    monkeypatch.setattr(lifecycle, "_db_now", lambda db: expiry + timedelta(seconds=1))
    replay = lifecycle.settle_verified_code(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, result=result,
    )
    assert replay.replayed and replay.earned_retail_units == original.earned_retail_units
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.reservation_id,
        UsageLedgerEvent.event_type == "settled",
    )) == 1


async def test_tampered_frozen_tariff_refuses_without_earned_event(db, sessions):
    account, request, result, hold = await _hold(db, sessions)
    db.execute(sa.text("SET session_replication_role = replica"))
    db.execute(sa.text(
        "UPDATE commercial_package_versions SET config_digest = :digest "
        "WHERE id = :id"
    ), {
        "digest": "0" * 64,
        "id": db.get(UsageReservation, hold.reservation_id).retail_commercial_version_id,
    })
    db.execute(sa.text("SET session_replication_role = origin"))
    with pytest.raises(UsageRefused, match="frozen retail tariff unavailable"):
        lifecycle.settle_verified_code(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, result=result,
        )
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.reservation_id,
        UsageLedgerEvent.event_type == "settled",
    )) == 0


async def test_concurrent_retries_append_only_one_earned_event(db, sessions):
    account, request, result, hold = await _hold(db, sessions)
    barrier = Barrier(2)

    def settle():
        with sessions() as session:
            barrier.wait()
            outcome = lifecycle.settle_verified_code(
                session, reservation_id=hold.reservation_id, billing_account_id=account,
                request=request, result=result,
            )
            session.commit()
            return outcome.replayed

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _: settle(), range(2)))
    assert sorted(outcomes) == [False, True]
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.reservation_id,
        UsageLedgerEvent.event_type == "settled",
    )) == 1
