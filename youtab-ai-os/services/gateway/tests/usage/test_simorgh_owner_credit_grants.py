"""Owner grants must bind an active account and a published tariff."""

import threading
import uuid
from decimal import Decimal

import pytest
import sqlalchemy as sa
from app.db.usage_ledger_models import UsageCreditFunding
from app.db.user_models import User
from app.usage.credit_grants import CreditGrantRefused, post_owner_grant

from .harness import POSTGRES_ONLY, authority_of, new_account
from .test_simorgh_retail_binding import _publish

pytestmark = POSTGRES_ONLY


def _customer(db, account):
    user = User(
        id=f"u_{uuid.uuid4().hex}", org_id=account,
        username=f"test_{uuid.uuid4().hex}", hashed_password="test-only",
        role="viewer", active=True,
    )
    db.add(user)
    db.flush()
    return user


def test_owner_grant_posts_once_and_uses_published_precision(db, monkeypatch):
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    monkeypatch.setattr("app.usage.credit_grants.resolve_authority", lambda *_args, **_kw: authority)
    account = new_account()
    _customer(db, account)
    kwargs = {"billing_account_id": account, "amount_major": Decimal("1.234567"),
              "grant_ref": f"pilot_{uuid.uuid4().hex}", "actor_user_id": "owner"}
    first, replayed = post_owner_grant(db, **kwargs)
    assert not replayed and first.amount_units == 1_234_567
    assert (first.currency, first.units_per_major) == ("EUR", 1_000_000)
    def changed_tariff(*_args, **_kw):
        raise AssertionError("replay must retain its original tariff")

    monkeypatch.setattr("app.usage.credit_grants.resolve_authority", changed_tariff)
    second, replayed = post_owner_grant(db, **kwargs)
    assert replayed and first.id == second.id
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageCreditFunding)) == 1
    with pytest.raises(CreditGrantRefused, match="conflicts"):
        post_owner_grant(db, **(kwargs | {"amount_major": Decimal("2")}))
    foreign = new_account()
    _customer(db, foreign)
    with pytest.raises(CreditGrantRefused, match="conflicts"):
        post_owner_grant(db, **(kwargs | {"billing_account_id": foreign}))
    db.rollback()


def test_owner_grant_refuses_missing_account_bad_precision_and_nonfinite(db, monkeypatch):
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    monkeypatch.setattr("app.usage.credit_grants.resolve_authority", lambda *_args, **_kw: authority)
    account = new_account()
    kwargs = {"billing_account_id": account, "amount_major": Decimal("1"),
              "grant_ref": f"pilot_{uuid.uuid4().hex}", "actor_user_id": "owner"}
    with pytest.raises(CreditGrantRefused, match="active customer"):
        post_owner_grant(db, **kwargs)
    _customer(db, account)
    for amount in (Decimal("0.0000001"), Decimal("NaN"), Decimal("Infinity")):
        with pytest.raises(CreditGrantRefused):
            post_owner_grant(db, **(kwargs | {"amount_major": amount}))
    with pytest.raises(CreditGrantRefused, match="reference"):
        post_owner_grant(db, **(kwargs | {"grant_ref": "../forged"}))
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageCreditFunding)) == 0
    db.rollback()


def test_owner_grant_refuses_unpublished_tariff(db, monkeypatch):
    account = new_account()
    _customer(db, account)
    monkeypatch.setattr("app.usage.credit_grants.resolve_authority", lambda *_args, **_kw: authority_of(db))
    with pytest.raises(CreditGrantRefused, match="published customer tariff"):
        post_owner_grant(
            db, billing_account_id=account, amount_major=Decimal("1"),
            grant_ref=f"pilot_{uuid.uuid4().hex}", actor_user_id="owner",
        )
    db.rollback()


def test_simultaneous_grant_replay_creates_one_receipt(db, sessions, monkeypatch):
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    monkeypatch.setattr("app.usage.credit_grants.resolve_authority", lambda *_args, **_kw: authority)
    account = new_account()
    user = _customer(db, account)
    db.commit()
    barrier = threading.Barrier(2)
    outcomes = []
    errors = []
    grant_ref = f"pilot_{uuid.uuid4().hex}"

    def worker():
        session = sessions()
        try:
            barrier.wait()
            receipt, replayed = post_owner_grant(
                session, billing_account_id=account, amount_major=Decimal("1"),
                grant_ref=grant_ref, actor_user_id="owner",
            )
            session.commit()
            outcomes.append((receipt.id, replayed))
        except Exception as error:
            session.rollback()
            errors.append(error)
        finally:
            session.close()

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert sorted(replayed for _, replayed in outcomes) == [False, True]
    assert len({receipt_id for receipt_id, _ in outcomes}) == 1
    assert db.scalar(sa.select(sa.func.count()).select_from(UsageCreditFunding)) == 1
    db.delete(user)
    db.commit()
