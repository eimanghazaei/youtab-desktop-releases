"""Nobody shares a tenant with anybody.

Every self-signup used to land in `_public`. That is not a tidiness problem:
tenant is the scope nearly everything else is keyed on — memory, files, calls,
phone numbers, wallets — so one shared tenant means every isolation check
written as "same org" separates nobody. The wallet had exactly that bug, and
it was only found because two customers were visibly sharing one balance. The
same shape was waiting in every other table keyed on `org_id` alone.

The load-bearing property is not that the id changed. It is that two accounts
get two different ones, and that the account row, the session and the token
all name the same one — a token minted with one tenant and a row written with
another is not cosmetic, because every authorisation check reads the token.
"""

from __future__ import annotations

import uuid

import pytest
from app.auth.register_service import (
    PERSONAL_TENANT_PREFIX,
    personal_tenant_id,
)

#: The tenant every self-signup used to land in. The constant that held it is
#: gone from the code — that is the point — so the name is written here, in a
#: test, where it can still be asserted against without existing as something
#: a route could reach for.
FORMER_SHARED_TENANT = "_public"


def test_two_accounts_never_get_the_same_tenant():
    first, second = str(uuid.uuid4()), str(uuid.uuid4())

    assert personal_tenant_id(first) != personal_tenant_id(second)


def test_the_tenant_is_never_the_shared_one():
    assert personal_tenant_id(str(uuid.uuid4())) != FORMER_SHARED_TENANT


def test_the_same_account_always_maps_to_the_same_tenant():
    """Reproducible on purpose, so the migration can be re-run and checked.

    A random tenant per account would be a one-way scramble: nobody could
    verify afterwards that a given row went where it should have.
    """
    user_id = str(uuid.uuid4())

    assert personal_tenant_id(user_id) == personal_tenant_id(user_id)


def test_the_tenant_is_recognisable_as_a_tenant():
    """It must not read as a bare user id in a log line or a query."""
    user_id = str(uuid.uuid4())
    tenant = personal_tenant_id(user_id)

    assert tenant.startswith(PERSONAL_TENANT_PREFIX)
    assert tenant != user_id


@pytest.mark.parametrize("empty", ["", "   ", None])
def test_a_tenant_with_no_account_is_refused(empty):
    """A scope with no owner is worse than no scope, because it looks like one.

    This is the wallet's lesson applied one level up: `"   "` is truthy, so a
    bare falsiness check would mint `org_   ` and hand it to a real account.
    """
    with pytest.raises(ValueError, match="belong"):
        personal_tenant_id(empty)


def test_neither_signup_path_puts_an_account_in_the_shared_tenant():
    """Email and Google must agree.

    Read from the source rather than driven end-to-end: the two flows need a
    live SMTP relay and a Google exchange respectively, and what matters here
    is only which tenant the account row is built with. If either goes back to
    the holding tenant, which door someone came through decides whether their
    data is isolated.
    """
    import inspect

    from app.auth import oauth_service, register_service

    for module, marker in (
        (register_service, "user = User("),
        (oauth_service, "new_user = User("),
    ):
        source = inspect.getsource(module)
        block = source.split(marker, 1)[1][:400]
        assert "org_id=org_id" in block, (
            f"{module.__name__} does not build the account with the tenant "
            f"computed for it: {block[:160]!r}"
        )

    # And the computed one is the personal tenant, not the holding tenant.
    for module in (register_service, oauth_service):
        source = inspect.getsource(module)
        assert (
            "org_id = personal_tenant_id(user_id)" in source
        ), f"{module.__name__} no longer derives the account's tenant from the account"


def test_the_account_the_session_and_the_token_are_told_the_same_tenant():
    """Three call sites that have to agree, asserted where they are written.

    They were `row.org_id` — the pending row's tenant, created before the
    account existed. Changing only the account row would have minted a token
    for `_public` while the row said otherwise, and every request the client
    made would have acted inside a tenant its own row did not belong to.
    """
    import inspect

    from app.auth import register_service

    source = inspect.getsource(register_service.verify_registration)
    after_account = source.split("org_id = personal_tenant_id(user_id)", 1)
    assert len(after_account) == 2, "the account's tenant is no longer computed here"

    assert (
        "org_id=row.org_id" not in after_account[1]
    ), "something after the account is created still uses the pending row's tenant"
    assert (
        "tenant_id=row.org_id" not in after_account[1]
    ), "the access token is still minted with the pending row's tenant"
    assert (
        '"org_id": org_id' in after_account[1]
    ), "the response tells the client a different tenant than the token carries"
