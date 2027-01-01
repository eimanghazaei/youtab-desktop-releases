"""Exact model calculations earn only measured, independently verified usage."""

from datetime import timedelta

import pytest
import sqlalchemy as sa
from app.db.usage_ledger_models import UsageLedgerEvent, UsageReservation
from app.usage import reservation as lifecycle
from app.usage import routes
from app.usage.contracts import ProviderUsage, UsageRefused

from .harness import POSTGRES_ONLY, new_account
from .test_simorgh_retail_code_settlement import _reverse_payment
from .test_simorgh_retail_model_evidence import _held
from .test_simorgh_retail_statement import _identity

pytestmark = POSTGRES_ONLY


async def test_measured_calculation_settles_once_and_statement_shows_tokens(
    db, sessions, monkeypatch,
):
    account, request, hold, estimate = await _held(
        db, sessions, utterance="19*23", response="437",
    )
    first = lifecycle.settle_verified_model_calculation(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, estimated_usage=estimate, candidate_response="437",
    )
    assert first.earned_retail_units == 660 and not first.replayed
    assert first.compute_units > 0 and first.micro_usd > 0
    db.commit()
    replay = lifecycle.settle_verified_model_calculation(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, estimated_usage=estimate, candidate_response="437",
    )
    assert replay.replayed and replay.earned_retail_units == 660
    with pytest.raises(UsageRefused):
        lifecycle.settle_verified_model_calculation(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, estimated_usage=estimate, candidate_response="438",
        )
    events = list(db.scalars(sa.select(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.reservation_id,
    ).order_by(UsageLedgerEvent.sequence)))
    assert [event.event_type for event in events] == ["reserved", "settled"]
    assert events[1].retail_delta_units == 660
    assert events[1].reason_code == "verified_model_calculation"
    assert events[1].usage_source == "provider_reported"
    assert events[1].delta_compute_units == first.compute_units - events[0].delta_compute_units
    assert events[1].delta_micro_usd == first.micro_usd - events[0].delta_micro_usd
    assert (events[1].cached_input_tokens, events[1].uncached_input_tokens,
            events[1].output_tokens, events[1].reasoning_tokens) == (10, 90, 25, 15)
    assert db.get(UsageReservation, hold.reservation_id).state == "settled"
    db.commit()

    monkeypatch.setattr(routes, "SessionLocal", sessions)
    monkeypatch.setattr(routes, "require_active_account_session", lambda db, *, user: "active")
    from .harness import authority_of
    monkeypatch.setattr(routes, "resolve_authority", lambda db, **kwargs: authority_of(db))
    statement = routes._retail_statement(_identity(account))
    assert statement["credit"] == {
        "funded_units": "60000", "held_units": "0",
        "settled_units": "660", "available_units": "59340",
    }
    assert statement["settlements"][0]["kind"] == "verified_model_calculation"
    assert statement["settlements"][0]["input_tokens"] == "100"
    assert statement["settlements"][0]["output_tokens"] == "40"
    assert routes._retail_statement(_identity(new_account()))["settlements"] == []


async def test_wrong_calculation_cannot_earn_or_release(db, sessions):
    account, request, hold, estimate = await _held(
        db, sessions, utterance="19*23", response="438",
    )
    with pytest.raises(UsageRefused, match="calculation unverified"):
        lifecycle.settle_verified_model_calculation(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, estimated_usage=estimate, candidate_response="438",
        )
    assert db.get(UsageReservation, hold.reservation_id).state == "reserved"
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.reservation_id,
        UsageLedgerEvent.event_type == "settled",
    )) == 0


async def test_relabeling_original_request_cannot_make_model_answer_verified(db, sessions):
    account, request, hold, estimate = await _held(
        db, sessions, utterance="What is 437?", response="437",
    )
    changed = request.model_copy(update={"utterance": "19*23"})
    with pytest.raises(UsageRefused, match="retail model receipt unavailable"):
        lifecycle.settle_verified_model_calculation(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=changed, estimated_usage=estimate, candidate_response="437",
        )
    assert db.get(UsageReservation, hold.reservation_id).state == "reserved"


async def test_removing_original_attachment_flag_cannot_make_answer_verified(db, sessions):
    account, request, hold, estimate = await _held(
        db, sessions, utterance="19*23", response="437", has_attachments=True,
    )
    changed = request.model_copy(update={"has_attachments": False})
    with pytest.raises(UsageRefused, match="retail model receipt unavailable"):
        lifecycle.settle_verified_model_calculation(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=changed, estimated_usage=estimate, candidate_response="437",
        )
    assert db.get(UsageReservation, hold.reservation_id).state == "reserved"


async def test_over_estimate_usage_refuses_without_charge(db, sessions):
    estimate = ProviderUsage(uncached_input_tokens=50, output_tokens=40)
    account, request, hold, estimate = await _held(
        db, sessions, utterance="19*23", response="437", estimate=estimate,
    )
    with pytest.raises(UsageRefused, match="model usage exceeds hold"):
        lifecycle.settle_verified_model_calculation(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, estimated_usage=estimate, candidate_response="437",
        )
    assert db.get(UsageReservation, hold.reservation_id).state == "reserved"


async def test_foreign_account_and_reversal_refuse(db, sessions, monkeypatch):
    account, request, hold, estimate = await _held(
        db, sessions, utterance="19*23", response="437",
    )
    with pytest.raises(UsageRefused):
        lifecycle.settle_verified_model_calculation(
            db, reservation_id=hold.reservation_id, billing_account_id=new_account(),
            request=request, estimated_usage=estimate, candidate_response="437",
        )
    _reverse_payment(db, monkeypatch, account)
    with pytest.raises(UsageRefused, match="payment reversal"):
        lifecycle.settle_verified_model_calculation(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, estimated_usage=estimate, candidate_response="437",
        )
    assert db.get(UsageReservation, hold.reservation_id).state == "reserved"


async def test_elapsed_unswept_hold_cannot_earn(db, sessions, monkeypatch):
    account, request, hold, estimate = await _held(
        db, sessions, utterance="19*23", response="437",
    )
    expiry = db.get(UsageReservation, hold.reservation_id).lease_expires_at
    monkeypatch.setattr(lifecycle, "_db_now", lambda db: expiry + timedelta(seconds=1))
    with pytest.raises(UsageRefused, match="model hold has expired"):
        lifecycle.settle_verified_model_calculation(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, estimated_usage=estimate, candidate_response="437",
        )
    assert db.get(UsageReservation, hold.reservation_id).state == "reserved"
