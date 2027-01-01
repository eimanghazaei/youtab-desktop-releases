"""The credit gate, exercised by placing a call rather than by reading it.

`test_a_refused_call_is_not_a_200` proves the refusal *codes* are mapped, and
`test_tariff_and_wallet` proves `ensure_call_affordable` decides correctly. Both
can stay green while the gate is never reached: the mapping is about a refusal
that has already happened, and the service test calls the gate directly. What
was missing is the middle — that placing a call with an empty wallet actually
reaches the gate and comes back refused.

Nothing is dispatched in any of these. The gate runs before the carrier is
touched, so a refusal returns without a stub, and a test that needed a Twilio
stub to prove the customer was refused would be proving the wrong thing.
"""

from __future__ import annotations

import pytest
from app.agent_call_wallet import service as wallet
from app.agent_call_wallet import tariff
from app.db.agent_call_wallet_models import (
    AgentCallDebtNotice,
    AgentCallPricing,
    AgentCallWallet,
    AgentCallWalletTransaction,
)
from app.db.voice_models import (
    CompanyPhoneNumber,
    PhoneVerificationAttempt,
    VerifiedPhoneNumber,
    VoiceCall,
    VoiceCallEvent,
)
from app.voice import service as voice
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

ORG = "_public"
BROKE = "user-with-nothing"
FUNDED = "user-with-credit"


@pytest.fixture()
def Session(monkeypatch):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    for model in (
        AgentCallPricing,
        AgentCallWallet,
        AgentCallWalletTransaction,
        AgentCallDebtNotice,
        VoiceCall,
        VoiceCallEvent,
        VerifiedPhoneNumber,
        CompanyPhoneNumber,
        PhoneVerificationAttempt,
    ):
        model.__table__.create(engine)
    maker = sessionmaker(bind=engine)
    seed = maker()
    tariff.set_tariff(
        seed,
        price_cents_per_minute=100,
        commission_percent=30,
        min_topup_cents=1000,
        max_topup_cents=50_000,
        created_by="test",
        min_call_balance_cents=100,
        vat_percent=21,
    )
    seed.close()
    monkeypatch.setattr(voice, "SessionLocal", maker)
    # The gate is skipped for `simulated` on purpose — nothing reaches a
    # carrier and nothing is billed. Production runs twilio, so that is what
    # these place calls as.
    monkeypatch.setenv("CALL_PROVIDER", "twilio")
    return maker


def _call(user_id: str) -> dict:
    return voice.place_call(
        tenant_id=ORG,
        user_id=user_id,
        to_number="+31612345678",
        message="hello",
    )


def test_an_empty_wallet_cannot_place_a_call(Session):
    result = _call(BROKE)

    assert result["ok"] is False, "a customer with no credit placed a call"
    assert result["status"] == "blocked"
    assert result["error"]["code"] == "no_credit"
    assert result["error"]["minutes_available"] == 0


def test_the_refusal_talks_in_minutes_and_never_in_cents(Session):
    """The customer's unit is minutes; the commission is not theirs to see."""
    blob = str(_call(BROKE))
    for leaked in ("cents", "commission", "balance_cents"):
        assert leaked not in blob, f"the refusal exposed {leaked}"


def test_a_refused_call_reaches_no_carrier(Session):
    """Blocked means blocked — not placed and then reversed."""
    _call(BROKE)

    db = Session()
    try:
        rows = db.query(VoiceCall).all()
        assert all(
            r.status != "initiated" for r in rows
        ), "a call with no credit was dispatched anyway"
        assert (
            db.query(AgentCallWalletTransaction).filter_by(kind="call").count() == 0
        ), "a refused call still produced a charge"
    finally:
        db.close()


def test_a_wallet_with_no_owner_refuses_rather_than_falling_back(Session):
    """The failure the per-customer split exists to prevent.

    An unowned wallet must not resolve to a tenant-wide balance — that is how
    one customer would spend another's credit. Refusing is the only safe
    answer, and it must be a refusal rather than an unhandled error: a 500 on
    the credit gate is indistinguishable from the gate being broken.
    """
    result = _call("")

    assert result["ok"] is False
    assert (
        result["error"]["code"] == "wallet_unowned"
    ), f"an unowned wallet produced {result['error']['code']!r} instead of a clean refusal"


def test_credit_opens_the_gate_that_an_empty_wallet_closed(Session):
    """The negative tests above would also pass if the gate refused everyone."""
    db = Session()
    try:
        tx = wallet.create_pending_topup(db, org_id=ORG, user_id=FUNDED, gross_cents=2500)
        wallet.credit_topup(
            db,
            provider_payment_id="tr_funded",
            paid_cents=2500,
            paid_currency="EUR",
            transaction_id=tx.id,
        )
    finally:
        db.close()

    # Straight at the gate: past it, `place_call` dispatches to a carrier, and
    # what is under test here is the decision, not the dispatch.
    db = Session()
    try:
        wallet.ensure_call_affordable(db, ORG, FUNDED)  # must not raise
    finally:
        db.close()

    assert (
        _call(BROKE)["error"]["code"] == "no_credit"
    ), "the gate refuses everyone, so the refusals above prove nothing"


def test_the_simulated_carve_out_is_exactly_one_provider(Session):
    """`CALL_PROVIDER` defaults to `simulated`, and simulated skips the gate.

    The carve-out is for local work: a call that reaches no carrier and bills
    nothing should not need paying for. This pins it to the one provider that
    bills nothing, so widening it has to be deliberate.
    """
    import inspect

    source = inspect.getsource(voice.place_call)
    assert (
        'provider_name != "simulated"' in source
    ), "the credit gate's condition changed; check it did not widen"
    # `ensure_call_affordable(` — with the paren. Without it this counts the
    # mention in the comment below the gate and fails on a correct file.
    assert (
        source.count("ensure_call_affordable(") == 1
    ), "the gate is invoked more than once; one of those calls may be unguarded"


def test_in_production_the_gate_applies_whatever_the_provider_says(Session, monkeypatch):
    """The carve-out must not exist in production, for any provider value.

    Losing one line from `.env` selects the compose default — `simulated` —
    and with a provider-only condition that alone would make every call free,
    with a healthy-looking gateway and nothing in the ledger to say so. No
    attacker and no bug in this repository is required.
    """

    # `get_settings()` is deliberately NOT used to build this state, because it
    # cannot produce it: `assert_production_safe` now refuses to materialise
    # settings at all for production + simulated. That is the first layer
    # working, and it is why this test injects the combination directly — the
    # branch under test is what happens if the two layers ever disagree, and a
    # test that could only reach it through the layer that forbids it would be
    # testing the forbidding, not the branch.
    class ProductionSettings:
        is_production = True

    monkeypatch.setenv("CALL_PROVIDER", "simulated")
    monkeypatch.setattr(voice, "get_settings", ProductionSettings)

    result = _call(BROKE)

    assert (
        result["ok"] is False
    ), "an empty wallet placed a call in production because CALL_PROVIDER said 'simulated'"
    assert result["error"]["code"] == "no_credit"


def test_locally_simulated_still_skips_the_gate(Session, monkeypatch):
    """The other direction, so the fix above cannot quietly break local work."""

    class LocalSettings:
        is_production = False

    monkeypatch.setenv("CALL_PROVIDER", "simulated")
    monkeypatch.setattr(voice, "get_settings", LocalSettings)

    result = _call(BROKE)

    assert result.get("error", {}).get("code") != "no_credit", (
        "simulated mode now demands credit for a call that reaches no carrier " "and bills nothing"
    )
