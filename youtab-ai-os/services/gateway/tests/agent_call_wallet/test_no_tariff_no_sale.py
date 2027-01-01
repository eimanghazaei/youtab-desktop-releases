"""With no tariff set, the product refuses — and says so usefully.

`active_tariff` now raises instead of inventing a price. That is only half a
fix: an exception that reaches the client as a 500 tells the Owner nothing and
tells the customer that the product is broken, when in fact one field is empty
and he can fill it in.

So the refusal is turned into a 503 in exactly one place, on the app, rather
than at each of the eight call sites. This file pins that it is registered, that
it carries the panel's name, and — the part a source read cannot show — that no
route quietly catches the exception first and goes on selling.
"""

from __future__ import annotations

import pytest
from app.agent_call_wallet import service, tariff
from app.db.agent_call_wallet_models import (
    AgentCallPricing,
    AgentCallWallet,
    AgentCallWalletTransaction,
)
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture()
def db():
    """No pricing row at all: a fresh deployment nobody has priced yet."""
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    for model in (AgentCallPricing, AgentCallWallet, AgentCallWalletTransaction):
        model.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Nothing that touches money proceeds without a price
# ---------------------------------------------------------------------------


def test_a_call_cannot_be_authorised(db):
    """The one that matters most: no price must never mean a free call."""
    with pytest.raises(tariff.TariffNotConfigured):
        service.ensure_call_affordable(db, "org-1", "u1")


def test_a_call_cannot_be_charged(db):
    with pytest.raises(tariff.TariffNotConfigured):
        service.charge_for_call(db, org_id="org-1", call_id="c1", seconds=60, user_id="u1")


def test_a_topup_cannot_be_quoted(db):
    """Refusing here is what stops a payment being taken against no price."""
    with pytest.raises(tariff.TariffNotConfigured):
        service.create_pending_topup(db, org_id="org-1", user_id="u1", gross_cents=1000)


def test_the_wallet_view_refuses_rather_than_showing_invented_minutes(db):
    """A balance converted to minutes at a guessed price is a lie with a number
    on it, and the customer would act on it."""
    with pytest.raises(tariff.TariffNotConfigured):
        service.wallet_view(db, "org-1", "u1")


def test_the_owner_view_refuses_too(db):
    with pytest.raises(tariff.TariffNotConfigured):
        service.owner_view(db, "org-1", "u1")


# ---------------------------------------------------------------------------
# The refusal reaches the client as a 503, not a 500
# ---------------------------------------------------------------------------


def test_the_app_turns_the_refusal_into_a_503():
    from app.agent_call_wallet.tariff import TariffNotConfigured
    from app.main import app

    assert TariffNotConfigured in app.exception_handlers, (
        "without this the refusal surfaces as a 500 and looks like an outage "
        "rather than an unset field"
    )


def test_the_answer_names_the_panel_and_carries_a_slug():
    import asyncio

    from app.agent_call_wallet.tariff import TariffNotConfigured
    from app.main import app

    handler = app.exception_handlers[TariffNotConfigured]
    response = asyncio.run(handler(None, TariffNotConfigured("no active row: set it in the panel")))
    body = response.body.decode()

    assert response.status_code == 503
    assert "agent-call/tariff/not-configured" in body, "clients switch on the slug"
    assert "panel" in body, "the Owner needs the next action, not a diagnosis"


def test_no_blanket_except_wraps_a_tariff_read():
    """The failure mode a handler cannot protect against.

    A `try` that reads the tariff and catches `Exception` would swallow the
    refusal and let the request continue with no price — the fallback back
    again, in a different shape. Found by looking at what each `try` actually
    contains rather than by searching for the words: `charge_for_call` catches
    `Exception` on purpose, around the debt notice, so that a failed notice
    cannot lose a charge. That one is right and must stay.
    """
    import ast
    import inspect

    from app.agent_call_wallet import routes

    offenders = []
    for module in (service, routes):
        tree = ast.parse(inspect.getsource(module))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Try):
                continue
            catches_everything = any(
                handler.type is None or getattr(handler.type, "id", "") == "Exception"
                for handler in node.handlers
            )
            if not catches_everything:
                continue
            reads_tariff = any(
                isinstance(inner, ast.Call)
                and getattr(inner.func, "id", getattr(inner.func, "attr", "")) == "active_tariff"
                for body in node.body
                for inner in ast.walk(body)
            )
            if reads_tariff:
                offenders.append(f"{module.__name__}:{node.lineno}")

    assert not offenders, (
        "these blanket excepts wrap a tariff read, so the refusal is swallowed "
        f"and the request proceeds without a price: {offenders}"
    )


def test_once_the_owner_sets_a_price_everything_works(db):
    """The refusal has to be a state, not a wall. Same session, one save."""
    tariff.set_tariff(
        db,
        price_cents_per_minute=89,
        commission_percent=21,
        min_topup_cents=1000,
        max_topup_cents=50_000,
        min_call_balance_cents=100,
        vat_percent=21,
    )

    t = tariff.active_tariff(db)

    assert t.price_cents_per_minute == 89
    assert service.wallet_view(db, "org-1", "u1")["minutes_available"] == 0
