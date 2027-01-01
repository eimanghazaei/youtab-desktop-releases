"""The tenant a self-signup lands in — now derived, never configured.

This file used to test `SIGNUP_PUBLIC_TENANT_ID` and the two ways it went
wrong: `os.getenv(name, default)` returns the default only when the variable is
ABSENT, so a present-but-empty one produced `org_id=""`; and the variable was
never passed through in compose, so setting it in `.env` was a silent no-op.

Both defects are gone because the thing they were about is gone. There is no
variable, no default, and no shared tenant to point one at. A scope is now
derived from whoever owns the row — an account from its user id, a signup from
its own id — so the failure mode those tests guarded has no code left to occur
in.

What replaces them is the property underneath: **a scope is derived or it is
refused. It is never invented, and never shared.** That is what is tested here,
and `test_no_new_account_lands_in_a_shared_tenant.py` guards the source so the
shared tenant cannot come back as a literal.
"""

from __future__ import annotations

import uuid

import pytest
from app.agent_call_wallet import exempt
from app.auth import oauth_service, register_service

#: The tenant self-signups used to share. Written here rather than imported,
#: because the constant that held it no longer exists — which is the point.
FORMER_SHARED_TENANT = "_public"


# ------------------------------------------------------------ the resolution


def test_an_account_scope_is_derived_from_the_account():
    user_id = str(uuid.uuid4())

    resolved = register_service.personal_tenant_id(user_id)

    assert resolved == f"{register_service.PERSONAL_TENANT_PREFIX}{user_id}"
    assert resolved != FORMER_SHARED_TENANT


def test_a_signup_scope_is_derived_from_the_signup():
    """A pending registration has no account yet and still gets its own scope.

    It carries an email, a password hash, a legal name and a date of birth. Of
    every row the product writes, it is the last one that should sit in a
    container shared with strangers.
    """
    pending_id = str(uuid.uuid4())

    resolved = register_service.signup_tenant_id(pending_id)

    assert resolved == f"{register_service.SIGNUP_TENANT_PREFIX}{pending_id}"
    assert resolved != FORMER_SHARED_TENANT


def test_the_two_scopes_cannot_collide():
    """Same id, two meanings. A pending signup and the account it becomes must
    not resolve to the same tenant, or the pending row's data would land in the
    new account's scope on a name collision rather than by a decision."""
    same = str(uuid.uuid4())

    assert register_service.personal_tenant_id(same) != register_service.signup_tenant_id(same)


@pytest.mark.parametrize("blank", ["", "   ", "\t", None])
def test_nothing_is_invented_for_an_owner_that_is_not_there(blank):
    """`users.org_id` is `nullable=False` but not non-empty, so a blank tenant
    is accepted by the database and produces accounts in a tenant no lookup
    names, no wallet belongs to, and no admin surface lists. The old code
    guarded that with a fallback; this refuses instead, because a fallback is
    how a row with no owner acquires a plausible-looking one."""
    with pytest.raises(ValueError):
        register_service.personal_tenant_id(blank)
    with pytest.raises(ValueError):
        register_service.signup_tenant_id(blank)


# ------------------------------------------------------------ one authority


def test_registration_and_google_agree_on_the_scope():
    """They were once independent copies of the same expression, so a guard
    added to one left the other writing the unguarded value."""
    user_id = str(uuid.uuid4())

    assert oauth_service.personal_tenant_id(user_id) == register_service.personal_tenant_id(user_id)


def test_the_exempt_command_no_longer_knows_a_shared_tenant():
    """It used to hold its own opinion about which tenant was shared, so it
    could aim its guard at a different tenant than signup actually used."""
    assert not hasattr(exempt, "shared_signup_tenant")
