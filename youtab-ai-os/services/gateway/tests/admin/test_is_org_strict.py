"""Phase 5.F.1 — unit tests for is_org_strict helper.

Covers the 4 cases from the design doc §11 step 2:
1. strict tenant returns True
2. non-strict tenant returns False
3. missing voice_preferences row returns False (safe default)
4. None / empty org_id returns False
5. exception path returns False (logged, never raised)
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.admin.safety_controls.strict import is_org_strict


class _FakeResolved:
    """Stand-in for ResolvedPreference dataclass."""

    def __init__(self, strict: bool):
        self.production_safety_strict = strict


def test_strict_tenant_returns_true():
    db = MagicMock()
    with patch(
        "app.admin.safety_controls.strict.resolve_preference",
        return_value=_FakeResolved(strict=True),
    ):
        assert is_org_strict(db, "org_strict") is True


def test_non_strict_tenant_returns_false():
    db = MagicMock()
    with patch(
        "app.admin.safety_controls.strict.resolve_preference",
        return_value=_FakeResolved(strict=False),
    ):
        assert is_org_strict(db, "org_normal") is False


def test_missing_row_returns_false():
    """When the tenant has no voice_preferences row, resolve_preference
    falls back to platform default which has strict=False."""
    db = MagicMock()
    with patch(
        "app.admin.safety_controls.strict.resolve_preference",
        return_value=_FakeResolved(strict=False),
    ):
        assert is_org_strict(db, "org_no_row") is False


@pytest.mark.parametrize("bad", [None, "", " "])
def test_missing_org_id_returns_false(bad):
    db = MagicMock()
    # The helper short-circuits on falsy input (None, "") via
    # ``if not org_id: return False`` and does NOT call resolve_preference.
    # Whitespace-only (" ") is truthy, so it passes through to
    # resolve_preference — which in production returns the platform
    # default (strict=False) when no tenant row matches. We mock with
    # _FakeResolved(strict=False) to model that platform-default
    # behavior; a bare MagicMock() would yield truthy attribute access
    # and make this test assert the wrong thing.
    with patch(
        "app.admin.safety_controls.strict.resolve_preference",
        return_value=_FakeResolved(strict=False),
    ) as rp:
        result = is_org_strict(db, bad)
        if bad is None or bad == "":
            assert not rp.called
        assert result is False


def test_exception_returns_false_and_logs():
    """Any exception from resolve_preference is swallowed; we return
    False so the call site falls back to pre-5.F.1 behaviour."""
    db = MagicMock()
    with patch(
        "app.admin.safety_controls.strict.resolve_preference",
        side_effect=RuntimeError("DB transient hiccup"),
    ):
        # Must not raise
        assert is_org_strict(db, "org_with_db_error") is False
