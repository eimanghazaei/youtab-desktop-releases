"""No account, and no row belonging to one, may be born into a shared tenant.

Tenant is the scope almost everything is keyed on — memory, files, calls,
phone numbers, chat. While every self-signup landed in one tenant, every
isolation check written as "same org" separated nobody. The wallet proved it:
three unrelated customers shared a balance, and one could spend what another
had paid in.

Migration 0058 moved the accounts. It did not remove the tenant: `_public` was
still the default in code, still configurable from compose, and still written
on every signup. And the constant kept coming back — while this branch was
open, two fresh `or "_public"` fallbacks appeared in `commerce/routes.py` from
work merged in the meantime. A rule nobody can see is a rule that lasts until
the next person types the obvious thing.

So this is a source guard, not a behaviour test. It reads what is written.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

#: parents[2] is services/gateway, parents[4] is the repository root. The
#: scripts and compose paths were one level short, so the compose check
#: skipped and the scripts sweep scanned nothing — a guard that reports
#: success while looking at an empty set.
GATEWAY = pathlib.Path(__file__).resolve().parents[2]
REPO = pathlib.Path(__file__).resolve().parents[4]
APP = GATEWAY / "app"
SCRIPTS = REPO / "scripts"
COMPOSE = REPO / "docker-compose.production.yml"

SHARED = "_public"


def python_sources() -> list[pathlib.Path]:
    files = [p for p in APP.rglob("*.py")]
    files += [p for p in SCRIPTS.rglob("*.py")] if SCRIPTS.exists() else []
    return files


def string_literals(path: pathlib.Path) -> list[tuple[int, str]]:
    """Every string literal in the file, docstrings excluded.

    Docstrings are excluded on purpose. The history of why the shared tenant
    was removed is worth keeping where the code is, and a guard that forbids
    naming it in prose would delete the explanation along with the defect —
    which is how the next person reinvents it.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                docstrings.add(id(body[0].value))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstrings:
                found.append((node.lineno, node.value))
    return found


def test_no_code_names_the_shared_tenant():
    offenders = []
    for path in python_sources():
        if "/alembic/versions/" in str(path):
            # Migrations are history. 0058 and 0064 must name the tenant they
            # move rows out of, or they cannot move them.
            continue
        for lineno, value in string_literals(path):
            if value == SHARED or value.startswith(f"{SHARED}"):
                offenders.append(f"{path.name}:{lineno}  {value!r}")

    assert not offenders, (
        "the shared tenant is named in code again:\n  "
        + "\n  ".join(offenders)
        + "\n\nA row's scope must come from the account it belongs to "
        "(`personal_tenant_id`), from the signup it belongs to "
        "(`signup_tenant_id`), or from the platform (`PLATFORM_TENANT_ID`). "
        "A shared fallback puts one customer's data where another can reach it."
    )


def test_no_environment_variable_can_put_accounts_back_in_one_tenant():
    """The compose file used to carry `SIGNUP_PUBLIC_TENANT_ID`.

    While it existed, one line in `.env` could put every new account back into
    a single tenant, with nothing in the code to refuse it.
    """
    if not COMPOSE.exists():
        pytest.skip("compose file not present in this checkout")
    text = COMPOSE.read_text(encoding="utf-8")
    assert "SIGNUP_PUBLIC_TENANT_ID" not in text
    assert SHARED not in text


def test_a_new_account_gets_a_tenant_of_its_own():
    from app.auth.register_service import PERSONAL_TENANT_PREFIX, personal_tenant_id

    first = personal_tenant_id("user-aaa")
    second = personal_tenant_id("user-bbb")

    assert first != second, "two accounts were given the same tenant"
    assert first.startswith(PERSONAL_TENANT_PREFIX)
    assert SHARED not in first


def test_a_signup_that_is_not_an_account_yet_still_gets_its_own_scope():
    """The pending row holds an email, a password hash and a date of birth.

    It is the most personal row the product writes, and it exists before there
    is any account to own it. That is not a reason to put it in a tenant every
    customer shares.
    """
    from app.auth.register_service import SIGNUP_TENANT_PREFIX, signup_tenant_id

    scope = signup_tenant_id("pending-123")

    assert scope == f"{SIGNUP_TENANT_PREFIX}pending-123"
    assert SHARED not in scope


@pytest.mark.parametrize("blank", ["", "   ", None])
def test_a_scope_with_no_owner_is_refused_rather_than_invented(blank):
    """The rule the wallet learned: a scope with no owner is worse than none,
    because it looks like one."""
    from app.auth.register_service import personal_tenant_id, signup_tenant_id

    with pytest.raises(ValueError):
        personal_tenant_id(blank)
    with pytest.raises(ValueError):
        signup_tenant_id(blank)


def test_the_two_signup_paths_agree():
    """Registration and Google sign-in must not each have their own opinion."""
    from app.auth import oauth_service, register_service

    assert oauth_service.personal_tenant_id("user-x") == register_service.personal_tenant_id(
        "user-x"
    )
