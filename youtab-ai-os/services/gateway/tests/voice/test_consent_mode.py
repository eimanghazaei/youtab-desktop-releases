"""Phase 4.5 — consent_mode preference + initial-state mapping tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.voice.preferences import (
    DEFAULT_CONSENT_MODE,
    VALID_CONSENT_MODES,
    ResolvedPreference,
    _normalise_consent_mode,
    resolve_preference,
)


class _StubQuery:
    def __init__(self, rows):
        self._rows = rows

    def filter(self, *_a, **_k):
        return self

    def first(self):
        return self._rows[0] if self._rows else None


class _StubSession:
    """Returns a tenant row on every query call (no user-row priority)."""

    def __init__(self, row):
        self._row = row

    def query(self, _model):
        return _StubQuery([self._row] if self._row else [])


def _row(*, record: bool = True, mode: str = "prompt") -> SimpleNamespace:
    return SimpleNamespace(
        record_calls_enabled=record,
        consent_mode=mode,
    )


def test_valid_consent_modes_set_is_frozen():
    assert isinstance(VALID_CONSENT_MODES, frozenset)
    assert VALID_CONSENT_MODES == {"prompt", "bypass", "disabled"}


def test_default_consent_mode_is_prompt():
    assert DEFAULT_CONSENT_MODE == "prompt"


def test_normalise_consent_mode_coerces_unknown_to_default():
    assert _normalise_consent_mode("nonsense") == "prompt"
    assert _normalise_consent_mode(None) == "prompt"
    assert _normalise_consent_mode("") == "prompt"


def test_normalise_consent_mode_preserves_valid():
    for mode in VALID_CONSENT_MODES:
        assert _normalise_consent_mode(mode) == mode


def test_resolve_preference_default_is_record_on_prompt():
    db = _StubSession(None)
    pref = resolve_preference(db=db, tenant_id="t", user_id=None)
    assert pref == ResolvedPreference(
        record_calls_enabled=True, consent_mode="prompt", source="default"
    )


def test_resolve_preference_tenant_row_overrides_default():
    db = _StubSession(_row(record=False, mode="bypass"))
    pref = resolve_preference(db=db, tenant_id="t", user_id=None)
    assert pref.record_calls_enabled is False
    assert pref.consent_mode == "bypass"
    assert pref.source == "tenant"


def test_resolve_preference_invalid_db_value_coerced_to_default():
    """An older row or admin typo with an invalid consent_mode must
    fall back safely — we never want to surface a state the runtime
    doesn't know how to branch on."""
    db = _StubSession(_row(record=True, mode="banana"))
    pref = resolve_preference(db=db, tenant_id="t", user_id=None)
    assert pref.consent_mode == "prompt"  # the safe default
    assert pref.record_calls_enabled is True


# ---- initial-state mapping (the policy decision table) -------------------


def _initial_consent(*, record: bool, mode: str) -> str:
    """Mirror of the matrix in app.voice.service.place_call. Kept here
    as a pure function so we can pin it without spinning up the whole
    place-call path."""
    if mode == "disabled":
        return "disabled_by_policy"
    if mode == "bypass":
        return "consent_bypassed"
    return "not_asked" if record else "disabled_by_policy"


@pytest.mark.parametrize(
    "mode, record, expected",
    [
        ("prompt", True, "not_asked"),
        ("prompt", False, "disabled_by_policy"),
        ("bypass", True, "consent_bypassed"),
        ("bypass", False, "consent_bypassed"),
        ("disabled", True, "disabled_by_policy"),
        ("disabled", False, "disabled_by_policy"),
    ],
)
def test_initial_consent_state_matrix(mode, record, expected):
    assert _initial_consent(record=record, mode=mode) == expected
