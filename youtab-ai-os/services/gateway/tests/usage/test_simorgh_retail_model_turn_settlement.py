"""Non-arithmetic single-turn model responses earn measured retail usage via settle_retail_model_turn."""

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


async def test_semantic_response_settles_once_and_statement_shows_tokens(
    db, sessions, monkeypatch,
):
    account, request, hold, estimate = await _held(
        db, sessions,
        utterance="List the top three customers by revenue.",
        response="Based on the data: 1. Acme Corp, 2. Global Ltd, 3. Pinnacle Inc.",
    )
    first = lifecycle.settle_retail_model_turn(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, estimated_usage=estimate,
        candidate_response="Based on the data: 1. Acme Corp, 2. Global Ltd, 3. Pinnacle Inc.",
    )
    assert first.earned_retail_units > 0 and not first.replayed
    assert first.compute_units > 0 and first.micro_usd > 0
    db.commit()

    # Idempotency: same inputs replay the settled state without double-charging.
    replay = lifecycle.settle_retail_model_turn(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, estimated_usage=estimate,
        candidate_response="Based on the data: 1. Acme Corp, 2. Global Ltd, 3. Pinnacle Inc.",
    )
    assert replay.replayed and replay.earned_retail_units == first.earned_retail_units

    # Idempotency guard: different candidate on settled reservation is rejected.
    with pytest.raises(UsageRefused):
        lifecycle.settle_retail_model_turn(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, estimated_usage=estimate,
            candidate_response="Different response.",
        )

    events = list(db.scalars(sa.select(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.reservation_id,
    ).order_by(UsageLedgerEvent.sequence)))
    assert [e.event_type for e in events] == ["reserved", "settled"]
    assert events[1].reason_code == "retail_model_turn"
    assert events[1].usage_source == "provider_reported"
    assert events[1].retail_delta_units == first.earned_retail_units
    assert (events[1].cached_input_tokens, events[1].uncached_input_tokens,
            events[1].output_tokens, events[1].reasoning_tokens) == (10, 90, 25, 15)
    assert db.get(UsageReservation, hold.reservation_id).state == "settled"
    db.commit()

    monkeypatch.setattr(routes, "SessionLocal", sessions)
    monkeypatch.setattr(routes, "require_active_account_session", lambda db, *, user: "active")
    from .harness import authority_of
    monkeypatch.setattr(routes, "resolve_authority", lambda db, **kwargs: authority_of(db))
    statement = routes._retail_statement(_identity(account))
    assert int(statement["credit"]["settled_units"]) == first.earned_retail_units
    assert statement["settlements"][0]["kind"] == "retail_model_turn"
    assert int(statement["settlements"][0]["input_tokens"]) == 100
    assert int(statement["settlements"][0]["output_tokens"]) == 40


@pytest.mark.parametrize("utterance,response", [
    ("19*23", "The answer is approximately 437."),
    ("List customers.", "Acme, Beta, Gamma."),
    ("Write a report.", "Here is the summary report."),
])
async def test_non_arithmetic_response_can_settle(db, sessions, utterance, response):
    """settle_retail_model_turn does NOT require arithmetic equality — unlike settle_verified_model_calculation."""
    account, request, hold, estimate = await _held(
        db, sessions, utterance=utterance, response=response,
    )
    result = lifecycle.settle_retail_model_turn(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=request, estimated_usage=estimate,
        candidate_response=response,
    )
    assert result.earned_retail_units > 0 and not result.replayed
    db.commit()


async def test_over_estimate_usage_refuses_without_charge(db, sessions):
    estimate = ProviderUsage(uncached_input_tokens=50, output_tokens=40)
    account, request, hold, _ = await _held(
        db, sessions, utterance="Write a report.", response="Here is the report.",
        estimate=estimate,
    )
    with pytest.raises(UsageRefused, match="model usage exceeds hold"):
        lifecycle.settle_retail_model_turn(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, estimated_usage=estimate,
            candidate_response="Here is the report.",
        )
    assert db.get(UsageReservation, hold.reservation_id).state == "reserved"
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.reservation_id,
        UsageLedgerEvent.event_type == "settled",
    )) == 0


async def test_foreign_account_and_reversal_refuse(db, sessions, monkeypatch):
    account, request, hold, estimate = await _held(
        db, sessions,
        utterance="Write a report.", response="Here is the report.",
    )
    with pytest.raises(UsageRefused):
        lifecycle.settle_retail_model_turn(
            db, reservation_id=hold.reservation_id, billing_account_id=new_account(),
            request=request, estimated_usage=estimate,
            candidate_response="Here is the report.",
        )
    _reverse_payment(db, monkeypatch, account)
    with pytest.raises(UsageRefused, match="payment reversal"):
        lifecycle.settle_retail_model_turn(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, estimated_usage=estimate,
            candidate_response="Here is the report.",
        )
    assert db.get(UsageReservation, hold.reservation_id).state == "reserved"


async def test_elapsed_unswept_hold_cannot_earn(db, sessions, monkeypatch):
    account, request, hold, estimate = await _held(
        db, sessions,
        utterance="Write a report.", response="Here is the report.",
    )
    expiry = db.get(UsageReservation, hold.reservation_id).lease_expires_at
    monkeypatch.setattr(lifecycle, "_db_now", lambda db: expiry + timedelta(seconds=1))
    with pytest.raises(UsageRefused, match="model hold has expired"):
        lifecycle.settle_retail_model_turn(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, estimated_usage=estimate,
            candidate_response="Here is the report.",
        )
    assert db.get(UsageReservation, hold.reservation_id).state == "reserved"


async def test_wrong_candidate_response_refuses(db, sessions):
    """Candidate that does not match Brain trace SHA256 is refused."""
    account, request, hold, estimate = await _held(
        db, sessions,
        utterance="Write a report.", response="Here is the report.",
    )
    with pytest.raises(UsageRefused):
        lifecycle.settle_retail_model_turn(
            db, reservation_id=hold.reservation_id, billing_account_id=account,
            request=request, estimated_usage=estimate,
            candidate_response="This is a completely different response.",
        )
    assert db.get(UsageReservation, hold.reservation_id).state == "reserved"
