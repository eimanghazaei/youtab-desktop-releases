"""The operator command that grants free calling, against real tables.

``app.agent_call_wallet.exempt`` exists so the Owner does not have to mint
a superadmin token to stop billing themselves. That convenience is only
worth having if the command is exactly as careful as the HTTP route it
stands in for, so what is proven here is that it writes the same one
boolean, reads the result back from the database rather than echoing its
own input, and touches nothing else.

Every assertion runs against real ORM tables. A stub would let the column
names drift and the test would keep passing while production broke — the
mistake this suite's siblings were written to prevent.

``ORG`` is ``_platform`` and not ``_public`` on purpose. This suite used
to use ``_public`` as its stand-in for "the Owner's account", which is
where the bug came from: ``_public`` is the tenant every self-registered
customer shares, and the Owner is the bootstrap super-admin in
``_platform``. The old example exempted the whole customer base and left
the Owner billed. The tenant a test picks is documentation, so it now
picks the one the Owner is actually in.
"""

from __future__ import annotations

import uuid

import pytest
from app.agent_call_wallet import exempt, service, tariff
from app.db.agent_call_wallet_models import (
    AgentCallDebtNotice,
    AgentCallPricing,
    AgentCallWallet,
    AgentCallWalletTransaction,
)
from app.db.user_models import PLATFORM_TENANT_ID, User
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

#: The Owner's real tenant — see :mod:`app.auth.bootstrap`.
ORG = PLATFORM_TENANT_ID
#: The tenant every self-signup shares — see ``app.auth.register_service``.
SHARED = "_public"


@pytest.fixture()
def Session():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    for model in (
        AgentCallPricing,
        AgentCallWallet,
        AgentCallWalletTransaction,
        AgentCallDebtNotice,
        User,
    ):
        model.__table__.create(engine)
    maker = sessionmaker(bind=engine)
    seed = maker()
    # Seeded through the owner's own entry point, not a hand-built row.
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
    return maker


#: The command is addressed to an account, not a tenant — a balance belongs to
#: a customer now, so there is nothing for "the tenant's exemption" to mean.
#: These tests used to pass a bare tenant id, which is exactly the input that
#: would have exempted every self-registered account at once.
OWNER_EMAIL = "owner@youtab.io"
SHARED_EMAIL = "someone@example.com"


@pytest.fixture(autouse=True)
def _bind(Session, monkeypatch):
    monkeypatch.setattr(exempt, "SessionLocal", Session)
    monkeypatch.delenv("SIGNUP_PUBLIC_TENANT_ID", raising=False)
    add_user(Session, org=ORG, username="owner", email=OWNER_EMAIL, role="super_admin")
    add_user(Session, org=SHARED, username="someone", email=SHARED_EMAIL)


def add_user(Session, *, org, username, email, role="viewer"):
    """A real ``users`` row — this is what the command resolves against."""
    db = Session()
    try:
        db.add(
            User(
                id=str(uuid.uuid4()),
                org_id=org,
                username=username,
                email=email,
                hashed_password="x",
                role=role,
            )
        )
        db.commit()
    finally:
        db.close()


def user_id_for(Session, email):
    """The account id the command will resolve this address to."""
    db = Session()
    try:
        return str(db.query(User).filter(User.email == email).one().id)
    finally:
        db.close()


def flag(Session, org=ORG, *, user_id=None):
    """The exemption flag on one account's wallet, or ``None`` if it has none.

    A tenant now holds one wallet per customer, so "the tenant's flag" is a
    question with more than one answer. Where a test knows there can only be
    one wallet it may still ask by tenant; the assertion below turns the day
    that stops being true into a legible failure rather than a
    ``MultipleResultsFound`` from inside the helper.
    """
    db = Session()
    try:
        query = db.query(AgentCallWallet).filter_by(org_id=org)
        if user_id is not None:
            query = query.filter_by(user_id=user_id)
        wallets = query.all()
        assert len(wallets) <= 1, f"{org} holds {len(wallets)} wallets — name the customer"
        return wallets[0].billing_exempt if wallets else None
    finally:
        db.close()


# ---------------------------------------------------------------------------
# What it is for.
# ---------------------------------------------------------------------------


def test_on_exempts_an_account_that_has_never_been_touched(Session, capsys):
    """The real case: a fresh deployment, no wallet row for the Owner yet."""
    assert flag(Session) is None

    assert exempt.main([OWNER_EMAIL, "on"]) == 0

    assert flag(Session) is True
    out = capsys.readouterr().out
    assert "billing_exempt False -> True" in out
    assert "never charged" in out


def test_off_puts_the_account_back_on_the_bill(Session, capsys):
    exempt.main([OWNER_EMAIL, "on"])
    capsys.readouterr()

    assert exempt.main([OWNER_EMAIL, "off"]) == 0

    assert flag(Session) is False
    assert "billing_exempt True -> False" in capsys.readouterr().out


def test_running_it_twice_is_a_no_op_not_an_error(Session, capsys):
    """Operators re-run commands. The second run must not look like a failure."""
    exempt.main([OWNER_EMAIL, "on"])
    capsys.readouterr()

    assert exempt.main([OWNER_EMAIL, "on"]) == 0
    assert "already on" in capsys.readouterr().out
    assert flag(Session) is True


def test_off_on_an_account_that_was_never_exempt_is_a_no_op(Session, capsys):
    assert exempt.main([OWNER_EMAIL, "off"]) == 0
    assert "already off" in capsys.readouterr().out


def test_it_reports_the_database_not_its_own_argument(Session, capsys, monkeypatch):
    """A command that echoes its input cannot tell you the write landed.

    The printed value comes from ``owner_view``, so a write that silently
    failed to persist would print the old value and be visible.
    """
    exempt.main([OWNER_EMAIL, "on"])
    capsys.readouterr()

    real_view = service.owner_view
    monkeypatch.setattr(
        service,
        "owner_view",
        lambda db, org, user_id: {**real_view(db, org, user_id), "billing_exempt": "FROM_DB"},
    )
    exempt.main([OWNER_EMAIL, "off"])
    assert "-> FROM_DB" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Blast radius.
# ---------------------------------------------------------------------------


def test_exemption_hides_the_balance_without_spending_it(Session, capsys):
    """Exemption is a billing switch, not a reset.

    An exempt account reports ``unlimited`` and no minute count — there is
    nothing to count down. The purchased balance underneath must survive
    untouched, so revoking the exemption hands back exactly what was
    bought rather than a wallet someone silently emptied.
    """
    # The account that gets funded has to be the account that gets exempted.
    # Under one wallet per tenant those could be written as two different
    # names and still be one balance; they cannot now, and a test that funded
    # `u1` and exempted the Owner would silently be measuring nothing.
    owner = user_id_for(Session, OWNER_EMAIL)

    db = Session()
    try:
        tx = service.create_pending_topup(db, org_id=ORG, user_id=owner, gross_cents=1000)
        service.credit_topup(
            db,
            transaction_id=tx.id,
            provider_payment_id="tr_seed",
            paid_cents=1000,
            paid_currency="EUR",
        )
        before = service.wallet_view(db, ORG, owner)["minutes_available"]
    finally:
        db.close()
    assert before > 0, "the fixture failed to give the account any minutes"

    exempt.main([OWNER_EMAIL, "on"])

    db = Session()
    try:
        view = service.wallet_view(db, ORG, owner)
        assert view["unlimited"] is True
        assert view["minutes_available"] is None, "an unlimited account quoted a countdown"
        assert view["can_place_call"] is True
    finally:
        db.close()

    exempt.main([OWNER_EMAIL, "off"])

    db = Session()
    try:
        assert (
            service.wallet_view(db, ORG, owner)["minutes_available"] == before
        ), "the purchased balance did not survive the exemption"
        rows = db.query(AgentCallWalletTransaction).filter_by(org_id=ORG).count()
    finally:
        db.close()
    assert rows == 1, "the top-up record was lost"


def test_it_touches_only_the_named_account(Session, capsys):
    """The blast radius that matters is the neighbour, not the tenant.

    ``_public`` holds every self-registered account, so "only the named
    account" and "only the named tenant" used to be the same sentence — and
    the weaker of the two was the one under test. Two accounts inside one
    tenant is the case that tells them apart.
    """
    neighbour_email = "neighbour@example.com"
    add_user(Session, org=SHARED, username="neighbour", email=neighbour_email)

    assert exempt.main([SHARED_EMAIL, "on"]) == 0
    capsys.readouterr()

    assert flag(Session, SHARED, user_id=user_id_for(Session, SHARED_EMAIL)) is True
    assert (
        flag(Session, SHARED, user_id=user_id_for(Session, neighbour_email)) is None
    ), "the account next door was given free calling too"
    assert flag(Session, ORG) is None, "an unrelated tenant grew a wallet row"


def test_no_wallet_row_is_ever_removed(Session, capsys):
    exempt.main([OWNER_EMAIL, "on"])
    exempt.main([OWNER_EMAIL, "off"])
    capsys.readouterr()

    db = Session()
    try:
        assert db.query(AgentCallWallet).filter_by(org_id=ORG).count() == 1
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Refusals. Each must leave the database exactly as it was.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        [],
        [ORG],
        [ORG, "on", "extra"],
        [ORG, "true"],
        [ORG, "1"],
        [ORG, "yes"],
        [ORG, "enable"],
        [ORG, ""],
        ["", "on"],
        ["   ", "on"],
    ],
)
def test_bad_invocations_change_nothing(Session, argv, capsys):
    assert exempt.main(argv) == 2
    assert flag(Session) is None, f"{argv!r} wrote to the database"


def test_the_state_word_is_spelled_out_on_purpose(capsys):
    """`true`/`1`/`yes` are rejected so a typo cannot grant free calling."""
    assert exempt.main([OWNER_EMAIL, "1"]) == 2
    assert "expected 'on' or 'off'" in capsys.readouterr().err


@pytest.mark.parametrize("word", ["ON", "On", "  on  "])
def test_the_state_word_is_forgiving_about_case_and_spacing(Session, word, capsys):
    assert exempt.main([OWNER_EMAIL, word]) == 0
    assert flag(Session) is True


# ---------------------------------------------------------------------------
# Naming the account. The regression this file exists for.
# ---------------------------------------------------------------------------


OWNER_EMAIL = "eiman.ghazaei@gmail.com"


def test_the_owners_email_resolves_to_the_platform_tenant_not_the_public_one(Session, capsys):
    """The reported bug, stated as a test.

    The Owner is the bootstrap super-admin and lives in ``_platform``.
    Running the command against ``_public`` — which is what this file's
    own docstring used to tell operators to do — left that wallet
    untouched and billed the Owner for their own calls.
    """
    add_user(Session, org=ORG, username="admin", email=OWNER_EMAIL, role="super_admin")

    assert exempt.main([OWNER_EMAIL, "on"]) == 0

    assert flag(Session, ORG) is True, "the Owner's own wallet was not exempted"
    assert flag(Session, SHARED) is None, "the public tenant grew a wallet row"


def test_the_resolved_tenant_is_printed_before_the_write(Session, capsys):
    """An operator who names the wrong account must see the wrong tenant."""
    add_user(Session, org=ORG, username="admin", email=OWNER_EMAIL, role="super_admin")

    exempt.main([OWNER_EMAIL, "on"])

    out = capsys.readouterr().out
    assert f"{OWNER_EMAIL} -> tenant {ORG}" in out
    assert "super_admin" in out


def test_a_username_resolves_too(Session):
    add_user(Session, org=ORG, username="admin", email=None, role="super_admin")
    assert exempt.main(["admin", "on"]) == 0
    assert flag(Session, ORG) is True


def test_an_email_nobody_has_is_refused_rather_than_made_into_a_tenant(Session, capsys):
    """Otherwise a typo silently creates and exempts a tenant named `x@y.z`."""
    assert exempt.main(["typo@example.com", "on"]) == 2
    assert "no account has the email" in capsys.readouterr().err

    db = Session()
    try:
        assert db.query(AgentCallWallet).count() == 0
    finally:
        db.close()


def test_an_email_in_two_tenants_is_refused_with_both_named(Session, capsys):
    """``users.email`` is not unique across tenants, and this deployment is
    exactly the case that makes that bite: the Owner exists as the bootstrap
    admin *and* may have self-registered with the same address."""
    add_user(Session, org=ORG, username="admin", email=OWNER_EMAIL, role="super_admin")
    add_user(Session, org=SHARED, username="eiman", email=OWNER_EMAIL)

    assert exempt.main([OWNER_EMAIL, "on"]) == 2

    err = capsys.readouterr().err
    assert "2 tenants" in err
    assert ORG in err and SHARED in err
    assert flag(Session, ORG) is None, "a wallet was written despite the ambiguity"
    assert flag(Session, SHARED) is None


# ---------------------------------------------------------------------------
# The shared tenant.
#
# These tests used to pin a guard: naming `_public` was refused with exit 3
# unless `--force-shared-tenant` was passed, because one wallet per tenant
# meant exempting that tenant gave free calling to every account that had ever
# self-registered. Wallets are now keyed on (tenant, customer), and the guard
# is replaced by something stronger than a special case for the one tenant we
# had thought of: `resolve_target` refuses *every* bare tenant id, so the
# dangerous invocation no longer exists to be guarded. What is pinned below is
# that refusal, and that naming a person inside the shared tenant reaches only
# that person.
# ---------------------------------------------------------------------------


def test_naming_the_shared_signup_tenant_is_refused(Session, capsys):
    """Exit 2 — a malformed request — not exit 3, a dangerous one declined.

    The tailored message for this one tenant id is gone with the tenant. The
    refusal is not, and it never depended on the special case: `resolve_target`
    turns away every bare tenant id, which is the stronger guarantee — it holds
    for a shared tenant nobody has invented yet.
    """
    assert exempt.main([SHARED, "on"]) == 2

    assert flag(Session, SHARED) is None
    err = capsys.readouterr().err
    assert "does not name an account" in err
    assert "email or username" in err


def test_an_account_inside_the_shared_tenant_is_exempted_normally(Session, capsys):
    """No flag, no ceremony. Naming a person is the safe operation now."""
    assert exempt.main([SHARED_EMAIL, "on"]) == 0
    assert flag(Session, SHARED, user_id=user_id_for(Session, SHARED_EMAIL)) is True


def test_the_old_override_is_answered_rather_than_rejected(Session, capsys):
    """An operator working from the old runbook typed a flag that is now moot.

    Failing on it would stop a command they were right to reach for, so it is
    accepted and explained. The exemption still lands.
    """
    assert exempt.main([SHARED_EMAIL, "on", "--force-shared-tenant"]) == 0

    assert flag(Session, SHARED, user_id=user_id_for(Session, SHARED_EMAIL)) is True
    assert "no longer needed" in capsys.readouterr().err


def test_the_refusal_does_not_depend_on_knowing_the_tenants_name(Session, monkeypatch, capsys):
    """The old guard read ``SIGNUP_PUBLIC_TENANT_ID`` to know what to protect,
    so a deployment that renamed the signup tenant moved the guard with it.
    Nothing needs to be followed now: a bare tenant id is refused whatever it
    is called, including names no deployment has chosen yet."""
    monkeypatch.setenv("SIGNUP_PUBLIC_TENANT_ID", "customers")

    assert exempt.main(["customers", "on"]) == 2
    assert flag(Session, "customers") is None

    # The old name is not special either — nor is a tenant nobody named.
    assert exempt.main([SHARED, "on"]) == 2
    assert exempt.main(["some-tenant-we-never-heard-of", "on"]) == 2
    assert "does not name an account" in capsys.readouterr().err
