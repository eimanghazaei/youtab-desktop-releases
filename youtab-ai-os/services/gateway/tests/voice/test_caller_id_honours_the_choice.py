"""The caller ID used is the caller ID that was asked for, or none at all.

Call ``e6fc51cf-0c67-488e-8289-596a403fbcf1`` was placed with
``caller_id_mode="company"``. The tenant held no company number, the ``company``
branch had no ``else``, and control fell through into the personal-number
lookup — so the call went out from the Owner's **private** number, to a
recipient told to expect a company one. Nobody was told, and the returned dict
relabelled itself ``caller_id_mode: "user"``, which is what made it
undetectable from anywhere downstream.

Two kinds of test below, and the second is the one that matters.

The behavioural ones pin each mode. The **structural** one pins the property
that made the behaviour possible to get wrong: a result whose label is written
by the branch that produced it. There is now exactly one construction site, so
no branch writes a label at all. If a second one appears, the last test fails —
regardless of whether that new branch happens to be correct today.
"""

from __future__ import annotations

import ast
import inspect
import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.voice_models import CompanyPhoneNumber, VerifiedPhoneNumber
from app.voice import caller_id as module
from app.voice.caller_id import resolve_caller_id

ORG = "_public"
USER = "u-1"
PERSONAL = "+31631349090"
COMPANY = "+31200000000"


@pytest.fixture()
def db():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    VerifiedPhoneNumber.__table__.create(engine)
    CompanyPhoneNumber.__table__.create(engine)
    return sessionmaker(bind=engine)()


def add_personal(db):
    db.add(
        VerifiedPhoneNumber(
            id=str(uuid.uuid4()),
            org_id=ORG,
            user_id=USER,
            phone_number=PERSONAL,
            verified=True,
            default_for_user=True,
        )
    )
    db.commit()


def add_company(db):
    db.add(
        CompanyPhoneNumber(
            id=str(uuid.uuid4()),
            org_id=ORG,
            phone_number=COMPANY,
            provider="twilio",
            active=True,
            default_for_org=True,
        )
    )
    db.commit()


def resolve(db, mode: str):
    return resolve_caller_id(db=db, org_id=ORG, user_id=USER, caller_id_mode=mode)


# --------------------------------------------------------- the defect itself


def test_company_mode_never_falls_back_to_the_personal_number(db) -> None:
    """The incident, as a test.

    A verified personal number exists and no company number does — exactly the
    production state. The call must not go out from the personal number.
    """
    add_personal(db)
    result = resolve(db, "company")

    assert result["from_number"] is None, (
        f"company mode resolved to {result['from_number']} — a private number "
        "was about to be shown to a recipient expecting a company one"
    )
    assert result["verified"] is False
    assert result["caller_id_mode"] == "company", "the refusal forgot what was asked for"
    assert result["requested_mode"] == "company"


def test_the_result_cannot_relabel_itself(db) -> None:
    """What hid the substitution: the label described what was used."""
    add_personal(db)
    for mode in ("user", "company", "managed_is_not_tested_here"):
        if mode.startswith("managed"):
            continue
        result = resolve(db, mode)
        assert result["caller_id_mode"] == result["requested_mode"] == mode


# ------------------------------------------------------------- each mode


def test_company_mode_uses_the_company_number(db) -> None:
    add_personal(db)
    add_company(db)
    result = resolve(db, "company")
    assert result["from_number"] == COMPANY
    assert result["caller_id_mode"] == "company"
    assert result["verified"] is True


def test_user_mode_uses_the_personal_number(db) -> None:
    """The one and only way the personal number is ever reached."""
    add_personal(db)
    result = resolve(db, "user")
    assert result["from_number"] == PERSONAL
    assert result["caller_id_mode"] == "user"


def test_user_mode_with_no_verified_number_refuses(db) -> None:
    result = resolve(db, "user")
    assert result["from_number"] is None
    assert result["verified"] is False


def test_company_mode_with_nothing_at_all_refuses(db) -> None:
    result = resolve(db, "company")
    assert result["from_number"] is None
    assert result["requested_mode"] == "company"


def test_an_unknown_mode_resolves_to_nothing_rather_than_a_default(db) -> None:
    """A loosened request schema must not become a silent choice of number."""
    add_personal(db)
    add_company(db)
    result = resolve(db, "something_new")
    assert result["from_number"] is None


def test_a_company_number_that_is_not_the_default_is_not_used(db) -> None:
    add_personal(db)
    db.add(
        CompanyPhoneNumber(
            id=str(uuid.uuid4()),
            org_id=ORG,
            phone_number=COMPANY,
            provider="twilio",
            active=True,
            default_for_org=False,
        )
    )
    db.commit()
    assert resolve(db, "company")["from_number"] is None


def test_an_inactive_company_number_is_not_used(db) -> None:
    add_personal(db)
    db.add(
        CompanyPhoneNumber(
            id=str(uuid.uuid4()),
            org_id=ORG,
            phone_number=COMPANY,
            provider="twilio",
            active=False,
            default_for_org=True,
        )
    )
    db.commit()
    assert resolve(db, "company")["from_number"] is None


def test_another_users_verified_number_is_not_reachable(db) -> None:
    """Tenant-shared today, so this is the boundary that stops cross-use."""
    db.add(
        VerifiedPhoneNumber(
            id=str(uuid.uuid4()),
            org_id=ORG,
            user_id="somebody-else",
            phone_number="+31699999999",
            verified=True,
            default_for_user=True,
        )
    )
    db.commit()
    assert resolve(db, "user")["from_number"] is None


# ------------------------------------------------- the structural guarantee


def _resolver_source() -> ast.FunctionDef:
    tree = ast.parse(inspect.getsource(module))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "resolve_caller_id":
            return node
    raise AssertionError("resolve_caller_id is gone")


def test_every_return_goes_through_the_single_constructor() -> None:
    """No branch may build its own result, because a branch that builds one
    can label it — and a branch that can label it can lie about it.

    This is the assertion that survives a fourth mode being added by someone
    who has never read this file.
    """
    returns = [
        node
        for node in ast.walk(_resolver_source())
        if isinstance(node, ast.Return) and node.value is not None
    ]
    assert returns, "the resolver returns nothing at all"
    for node in returns:
        assert isinstance(
            node.value, ast.Call
        ), f"line {node.lineno}: a result is being built inline instead of by _resolved()"
        assert (
            isinstance(node.value.func, ast.Name) and node.value.func.id == "_resolved"
        ), f"line {node.lineno}: returns {ast.dump(node.value)[:80]} rather than _resolved(...)"


def test_the_constructor_takes_the_requested_mode_and_uses_it_for_both_fields() -> None:
    """The floor under every behavioural test above.

    If `_resolved` ever derived `caller_id_mode` from anything other than its
    first argument, every mode test could still pass while the substitution came
    back — the tests assert on what the resolver returns, and this asserts on
    what makes returning the wrong thing impossible.
    """
    source = inspect.getsource(module._resolved)
    assert '"requested_mode": requested_mode' in source
    assert '"caller_id_mode": requested_mode' in source


def test_the_guard_is_reading_the_real_resolver() -> None:
    """A parser that found nothing would pass both tests above in silence."""
    node = _resolver_source()
    branches = [n for n in ast.walk(node) if isinstance(n, ast.If)]
    assert (
        len(branches) >= 4
    ), f"only {len(branches)} branches parsed; the guard is not seeing the resolver"
    assert Path(inspect.getsourcefile(module)).name == "caller_id.py"
