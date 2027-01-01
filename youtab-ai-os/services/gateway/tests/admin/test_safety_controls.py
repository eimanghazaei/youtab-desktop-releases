"""Phase 5.F unit tests — admin safety controls.

These tests cover the pure-function layer (allow-list validation,
etag computation, service-layer rejections). The route-layer
integration test runs as part of the deploy smoke
(``scripts/ops/test_safety_controls_5f.sh``).
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from app.admin.safety_controls import service as svc
from app.voice.jurisdictions import (
    is_jurisdiction_override_allowed,
    list_allowed_jurisdictions,
)


# ---------------------------------------------------------------------------
# is_jurisdiction_override_allowed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        ("US", True),
        ("us", True),  # case-insensitive
        ("NL", True),
        ("DE", True),
        ("GB", True),
        ("IR", True),
        ("XX", False),  # not on the list
        ("", False),  # empty string is invalid
        ("USA", False),  # ISO-3 not accepted
        ("u", False),  # too short
        (None, True),  # None means "clear the override"
    ],
)
def test_is_jurisdiction_override_allowed(value, expected):
    assert is_jurisdiction_override_allowed(value) is expected


def test_list_allowed_jurisdictions_shape():
    items = list_allowed_jurisdictions()
    assert isinstance(items, list)
    assert len(items) >= 20  # we curate at least 20 countries
    for item in items:
        assert set(item.keys()) == {"country_code", "regime"}
        assert item["country_code"].isupper()
        assert len(item["country_code"]) == 2
        assert item["regime"] in {"one_party", "two_party", "hybrid", "unknown"}
    # Sorted check
    codes = [i["country_code"] for i in items]
    assert codes == sorted(codes)


# ---------------------------------------------------------------------------
# Etag computation
# ---------------------------------------------------------------------------


class _FakeRow:
    """Minimal stand-in for a VoicePreference row for etag testing."""

    def __init__(self, updated_at=None, strict=False, override=None):
        self.updated_at = updated_at
        self.production_safety_strict = strict
        self.jurisdiction_override = override


def test_compute_etag_absent_row():
    """A None row yields a stable, deterministic etag."""
    etag = svc._compute_etag(None)
    assert isinstance(etag, str)
    assert len(etag) == 64  # sha256 hex
    # Stable across calls
    assert svc._compute_etag(None) == etag


def test_compute_etag_different_for_different_updated_at():
    t1 = datetime(2026, 5, 13, 12, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 5, 13, 12, 0, 1, tzinfo=timezone.utc)
    e1 = svc._compute_etag(_FakeRow(updated_at=t1))
    e2 = svc._compute_etag(_FakeRow(updated_at=t2))
    assert e1 != e2


def test_compute_etag_same_for_identical_updated_at():
    t = datetime(2026, 5, 13, 12, 0, 0, tzinfo=timezone.utc)
    assert svc._compute_etag(_FakeRow(updated_at=t)) == svc._compute_etag(_FakeRow(updated_at=t))


# ---------------------------------------------------------------------------
# Audit-kind constants
# ---------------------------------------------------------------------------


def test_audit_kind_values():
    from app.admin.safety_controls.audit_kinds import (
        SAFETY_CONTROLS_CHANGED,
        SAFETY_CONTROLS_PATCH_REJECTED,
        SAFETY_STRICT_ENFORCEMENT_BLOCK,
    )

    assert SAFETY_CONTROLS_CHANGED == "safety_controls_changed"
    assert SAFETY_CONTROLS_PATCH_REJECTED == "safety_controls_patch_rejected"
    assert SAFETY_STRICT_ENFORCEMENT_BLOCK == "safety_strict_enforcement_block"


# ---------------------------------------------------------------------------
# Pydantic schema validation (min justification length)
# ---------------------------------------------------------------------------


def test_patch_schema_rejects_short_justification():
    from app.admin.safety_controls.schemas import SafetyControlsPatch

    with pytest.raises(Exception):
        SafetyControlsPatch(safety_strict=True, justification="too short")


def test_patch_schema_normalises_jurisdiction():
    from app.admin.safety_controls.schemas import SafetyControlsPatch

    body = SafetyControlsPatch(
        jurisdiction_override=" us ",
        justification="Phase 5.F unit test justification",
    )
    assert body.jurisdiction_override == "US"


def test_patch_schema_empty_jurisdiction_becomes_none():
    from app.admin.safety_controls.schemas import SafetyControlsPatch

    body = SafetyControlsPatch(
        jurisdiction_override="",
        justification="Phase 5.F clearing the override entirely",
    )
    assert body.jurisdiction_override is None


def test_patch_schema_field_set_tracks_explicit_jurisdiction():
    """The 'explicit' detection depends on Pydantic v2 model_fields_set."""
    from app.admin.safety_controls.schemas import SafetyControlsPatch

    body_with = SafetyControlsPatch(
        jurisdiction_override="US",
        justification="Phase 5.F unit test justification",
    )
    assert "jurisdiction_override" in body_with.model_fields_set

    body_without = SafetyControlsPatch(
        safety_strict=True,
        justification="Phase 5.F unit test justification",
    )
    assert "jurisdiction_override" not in body_without.model_fields_set
