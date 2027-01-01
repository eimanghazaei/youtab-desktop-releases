"""A customer could read another customer's call, and its whole transcript.

The defect
----------
Both read paths for a call scoped by **tenant**:

    service.get_call        row.tenant_id != tenant_id  -> None
    GET /calls/{id}/report  row.tenant_id != tenant_id  -> 404

Every self-signup account is created in one shared tenant
(``register_service.py:87``, ``DEFAULT_PUBLIC_TENANT_ID = "_public"``). So for
the customers this product actually has, the check compares ``"_public"`` with
``"_public"`` and passes for every pair of strangers. Two authenticated
customers, no relationship, and either can read the other's calls: the
destination number, the duration, and — through the report — **every word of
the conversation**.

These transcripts are dictated by patients to a medical practice.

Why the earlier audit did not catch it
--------------------------------------
The route-authentication scan looked for routes with no auth dependency and
found nine. These two have `Depends(get_current_user)` and always did. They
are not unauthenticated; they are authenticated and then scoped by a field
that does not separate anybody. That is invisible to a scan of decorators and
only shows up by asking what ``tenant_id`` is worth on this deployment.

The fix
-------
Scope by ``user_id``, which ``voice_calls`` has already carried since the table
was created — so this needs no migration and applies to every call already
stored. ``tenant_id`` is kept as well rather than replaced: it costs nothing
and it is the check that will start meaning something again once accounts stop
sharing a tenant.

One authority, ``call_is_visible_to``, used by both paths. The duplicated
inline comparison is how the two checks were free to disagree, and one of them
being right would not have helped.

Deliberate choices
------------------
* **404, not 403.** A distinguishable answer for "exists but is not yours" is
  an id oracle. Both paths already returned 404; the shape is preserved.
* **A call with no owner is readable by nobody.** ``user_id`` is nullable.
  Treating NULL as "anyone may read it" would reopen the hole for exactly the
  rows whose provenance is least clear.
* **Staff are a flag, not an absence.** The first version of this fix let
  ``user_id=None`` mean "read everything", so a session carrying no subject
  would have read the whole tenant — the quieter the token, the more it saw.
  The test below caught it. Privilege is now ``staff=True``, passed on
  purpose; absence matches no row.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.voice.service import (
    _find_idempotent_call,
    call_is_visible_to,
    is_call_staff,
    read_scope_user_id,
)

SHARED_TENANT = "_public"


def _call(*, user_id: str | None = "user-a", tenant_id: str = SHARED_TENANT):
    return SimpleNamespace(id="call-1", tenant_id=tenant_id, user_id=user_id)


# ------------------------------------------------------------------ the defect


def test_one_customer_cannot_read_another_customers_call() -> None:
    """The defect itself.

    Both customers are in `_public` because that is where self-signup puts
    everyone. Before the fix the tenant comparison passed and user B read
    user A's call.
    """
    assert not call_is_visible_to(
        _call(user_id="user-a"), tenant_id=SHARED_TENANT, user_id="user-b"
    ), "a customer can read a call belonging to a stranger who shares the signup tenant"


def test_the_owner_of_the_call_can_still_read_it() -> None:
    assert call_is_visible_to(_call(user_id="user-a"), tenant_id=SHARED_TENANT, user_id="user-a")


def test_a_call_belonging_to_another_tenant_stays_invisible() -> None:
    """The original check is kept, not replaced. It is worth nothing while
    everyone shares `_public`, and worth everything the day they stop."""
    assert not call_is_visible_to(
        _call(user_id="user-a", tenant_id="acme"), tenant_id=SHARED_TENANT, user_id="user-a"
    )


def test_a_call_with_no_owner_is_readable_by_nobody() -> None:
    """`voice_calls.user_id` is nullable. Reading NULL as "unowned, so anyone
    may see it" would reopen the hole for precisely the rows whose provenance
    is least clear."""
    assert not call_is_visible_to(_call(user_id=None), tenant_id=SHARED_TENANT, user_id="user-a")


def test_a_missing_row_is_not_visible_rather_than_an_error() -> None:
    """The caller passes whatever `db.get` returned. A crash here would be a
    500 that distinguishes a real id from a made-up one."""
    assert not call_is_visible_to(None, tenant_id=SHARED_TENANT, user_id="user-a")


# --------------------------------------------------------------- who is staff


def test_a_customer_is_scoped_to_themselves() -> None:
    assert read_scope_user_id({"user_id": "user-a", "role": "user"}) == "user-a"
    assert read_scope_user_id({"user_id": "user-a"}) == "user-a"
    assert is_call_staff({"user_id": "user-a", "role": "user"}) is False


def test_staff_are_scoped_to_nobody_and_may_read_the_tenant() -> None:
    """Support has to be able to open a customer's call. That is a decision,
    so it is written down here rather than being what happens when a field is
    missing."""
    assert is_call_staff({"user_id": "admin-1", "role": "super_admin"}) is True
    assert call_is_visible_to(
        _call(user_id="user-a"), tenant_id=SHARED_TENANT, user_id="admin-1", staff=True
    )
    # Even staff stay inside the tenant.
    assert not call_is_visible_to(
        _call(user_id="user-a", tenant_id="acme"),
        tenant_id=SHARED_TENANT,
        user_id="admin-1",
        staff=True,
    )


def test_an_unknown_role_is_not_treated_as_staff() -> None:
    """Fail closed: a role this code has never heard of gets the customer
    scope, never the staff one."""
    for role in ("admin", "owner", "operator", "", None):
        assert is_call_staff({"user_id": "user-a", "role": role}) is False


def test_a_session_with_no_user_id_reads_nothing() -> None:
    """A token that carries no subject must not silently become staff.

    This test failed against the first version of the fix, which encoded
    "staff" as ``user_id is None`` — so an empty session matched every row
    instead of none. Absence is not privilege.
    """
    empty: dict = {}
    assert is_call_staff(empty) is False
    assert (
        call_is_visible_to(
            _call(user_id="user-a"),
            tenant_id=SHARED_TENANT,
            user_id=read_scope_user_id(empty),
            staff=is_call_staff(empty),
        )
        is False
    )


# ----------------------------------------------- the idempotency replay path


class _RecordingQuery:
    def __init__(self) -> None:
        self.filters: list[object] = []

    def filter(self, *criteria):
        self.filters.extend(criteria)
        return self

    def one_or_none(self):
        return None


class _RecordingSession:
    def __init__(self) -> None:
        self.recorded = _RecordingQuery()

    def query(self, _model):
        return self.recorded


def test_an_idempotency_key_cannot_return_a_strangers_call() -> None:
    """The quieter half of the same defect.

    ``_find_idempotent_call`` matched on (tenant, key). Two customers who
    happen to send the same key are, on this deployment, in the same tenant —
    so the second one's placement would return the first one's call row,
    handing over a call they never made. Keys are client-chosen, which makes
    this reachable on purpose and not only by accident.
    """
    db = _RecordingSession()
    _find_idempotent_call(db, tenant_id=SHARED_TENANT, user_id="user-b", idempotency_key="k")
    rendered = " ".join(str(c) for c in db.recorded.filters)
    assert "user_id" in rendered, (
        "the idempotency lookup is not scoped to the user, so one customer's "
        "key can return another customer's call"
    )
    assert "tenant_id" in rendered, "the tenant scope was dropped rather than added to"
    assert "idempotency_key" in rendered
