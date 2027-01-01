"""Voice preference resolution — pure-function tests over a stub session.

The real DB-backed flow is exercised in integration; here we lock in the
fallback chain (user → tenant → platform-default) and the policy that
``recording_allowed_for`` is the single boolean callers check.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.voice.preferences import (
    DEFAULT_RECORD_CALLS_ENABLED,
    recording_allowed_for,
    resolve_preference,
)


class _StubQuery:
    def __init__(self, rows):
        self._rows = rows

    def filter(self, *_args, **_kwargs):
        return self

    def first(self):
        return self._rows[0] if self._rows else None


class _StubSession:
    """Pretend session returning predetermined rows.

    The real `resolve_preference` issues two queries: one for the
    user-scope row, one for the tenant-scope row. We hand back the
    matching row for each query based on whether ``user_id`` is filtered.
    """

    def __init__(self, *, user_row=None, tenant_row=None):
        self._user_row = user_row
        self._tenant_row = tenant_row
        # Track which call index this is so we can return the right row.
        self._call_index = 0

    def query(self, _model):  # noqa: ARG002 — model is unused
        # Naive but sufficient: first .query → user-scope, second → tenant-scope.
        rows = (
            [self._user_row]
            if self._call_index == 0 and self._user_row
            else ([self._tenant_row] if self._tenant_row else [])
        )
        self._call_index += 1
        return _StubQuery(rows)


def _row(record: bool, consent: str = "prompt") -> SimpleNamespace:
    # Production ``resolve_preference`` reads ``row.consent_mode`` via the
    # ``_normalise_consent_mode`` helper. The legacy fixture omitted it,
    # so every code path that traversed the user/tenant row raised
    # ``AttributeError`` on SimpleNamespace. ``production_safety_strict``
    # and ``jurisdiction_override`` are read via ``getattr(..., default)``
    # in production so they stay omitted (their default fallbacks fire).
    return SimpleNamespace(record_calls_enabled=record, consent_mode=consent)


def test_default_is_recording_enabled_platform_wide():
    """A brand-new tenant with no rows defaults to recording-on."""
    db = _StubSession()
    assert DEFAULT_RECORD_CALLS_ENABLED is True
    res = resolve_preference(db=db, tenant_id="t", user_id="u")
    assert res.record_calls_enabled is True
    assert res.source == "default"


def test_tenant_off_overrides_default():
    db = _StubSession(tenant_row=_row(False))
    res = resolve_preference(db=db, tenant_id="t", user_id=None)
    assert res.record_calls_enabled is False
    assert res.source == "tenant"


def test_user_off_overrides_tenant_on():
    db = _StubSession(user_row=_row(False), tenant_row=_row(True))
    res = resolve_preference(db=db, tenant_id="t", user_id="u")
    assert res.record_calls_enabled is False
    assert res.source == "user"


def test_user_on_overrides_tenant_off():
    db = _StubSession(user_row=_row(True), tenant_row=_row(False))
    res = resolve_preference(db=db, tenant_id="t", user_id="u")
    assert res.record_calls_enabled is True
    assert res.source == "user"


def test_no_user_id_skips_user_lookup():
    """Tenant-only lookups must not accidentally read a user row."""
    db = _StubSession(tenant_row=_row(False))
    res = resolve_preference(db=db, tenant_id="t", user_id=None)
    assert res.source == "tenant"


def test_recording_allowed_for_is_a_thin_boolean_wrapper():
    """``recording_allowed_for`` is the single API the call placement
    pipeline depends on. It must always return a Python bool."""
    db = _StubSession(tenant_row=_row(False))
    assert recording_allowed_for(db=db, tenant_id="t", user_id="u") is False
    db = _StubSession(tenant_row=_row(True))
    assert recording_allowed_for(db=db, tenant_id="t", user_id=None) is True
