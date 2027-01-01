"""Every new account starts with chat enabled for its own tenant.

Regression guard for the flag bootstrap that pairs with the personal-tenant
isolation work: every self-signup gets its own ``org_<uuid>`` tenant, and that
tenant must not be fail-closed on ``youtab_chat_enabled`` (which defaults
false). Before this, a user who signed up could never open Chat because the
flag row existed only for the old shared tenants (``_public``, ``_platform``)
and nothing seeded it for the new personal tenant.

The helper itself is tested behaviourally (a real ``execute`` call, a real
return value, a real exception); the signup-path wiring is asserted against
the source the same way ``test_every_signup_gets_its_own_tenant.py`` does,
because driving a full email-verify or Google exchange needs a live SMTP relay
and OAuth flow respectively.
"""

from __future__ import annotations

import pytest

from app.cognitive.feature_flags import UnknownCognitiveFlag, seed_flag_for_tenant


class _Result:
    def __init__(self, rowcount: int) -> None:
        self.rowcount = rowcount


class _FakeSession:
    """Records the one statement the helper is allowed to execute."""

    def __init__(self, rowcount: int = 1) -> None:
        self.rowcount = rowcount
        self.executed: list[object] = []

    def execute(self, stmt):
        self.executed.append(stmt)
        return _Result(self.rowcount)


def test_seed_inserts_and_reports_inserted() -> None:
    db = _FakeSession(rowcount=1)
    inserted = seed_flag_for_tenant(db, tenant_id="org_x", flag_name="youtab_chat_enabled")
    assert inserted is True
    assert len(db.executed) == 1, "the helper must be a single atomic statement"


def test_seed_reports_no_insert_when_the_row_already_exists() -> None:
    # ON CONFLICT DO NOTHING reports rowcount 0 when the key is already taken.
    db = _FakeSession(rowcount=0)
    inserted = seed_flag_for_tenant(db, tenant_id="org_x", flag_name="youtab_chat_enabled")
    assert inserted is False
    assert len(db.executed) == 1


def test_seed_is_a_conflict_ignoring_insert_not_a_check_then_add() -> None:
    """The atomicity property: no SELECT-then-INSERT race, and no db.add."""
    db = _FakeSession(rowcount=1)
    seed_flag_for_tenant(db, tenant_id="org_x", flag_name="youtab_chat_enabled")
    assert not hasattr(db, "add") or db.add is None  # helper must not use db.add
    stmt = db.executed[0]
    # The statement is a Postgres insert that ignores conflicts on the PK.
    compiled = str(stmt).upper()
    assert "ON CONFLICT" in compiled and "DO NOTHING" in compiled


def test_seed_rejects_an_unknown_flag_name() -> None:
    """A typo in the flag name fails loudly before any DB write."""
    db = _FakeSession(rowcount=1)
    with pytest.raises(UnknownCognitiveFlag):
        seed_flag_for_tenant(db, tenant_id="org_x", flag_name="nope_not_a_flag")
    assert db.executed == [], "an unknown name must not reach the database"


def test_seed_sets_the_flag_to_the_requested_value() -> None:
    """The enabled column is honoured, so a future off-bootstrap stays off."""
    db = _FakeSession(rowcount=1)
    seed_flag_for_tenant(db, tenant_id="org_x", flag_name="youtab_chat_enabled", enabled=False)
    compiled = db.executed[0].compile(dialect=None, compile_kwargs={})
    params = compiled.params
    assert params["enabled"] is False
    assert params["tenant_id"] == "org_x"
    assert params["flag_name"] == "youtab_chat_enabled"


def test_email_signup_seeds_chat_for_the_personal_tenant() -> None:
    import inspect

    from app.auth import register_service

    source = inspect.getsource(register_service.verify_registration)
    block = source.split("seed_flag_for_tenant(", 1)[1].split(")", 1)[0]
    assert "tenant_id=org_id" in block, "email signup must seed the new personal tenant"
    assert '"youtab_chat_enabled"' in block, "the seeded flag must be chat"
    assert "enabled=True" in block, "chat must be enabled, not merely present"
    assert 'flag_name="simorgh_inference_enabled"' in source


def test_google_signup_seeds_chat_for_the_personal_tenant() -> None:
    import inspect

    from app.auth import oauth_service

    source = inspect.getsource(oauth_service._link_or_create_user)
    block = source.split("seed_flag_for_tenant(", 1)[1].split(")", 1)[0]
    assert "tenant_id=org_id" in block, "Google signup must seed the new personal tenant"
    assert '"youtab_chat_enabled"' in block, "the seeded flag must be chat"
    assert "enabled=True" in block, "chat must be enabled, not merely present"
    assert 'flag_name="simorgh_inference_enabled"' in source
