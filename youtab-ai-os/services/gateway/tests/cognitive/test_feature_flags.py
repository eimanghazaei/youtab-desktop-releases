"""Tests for :mod:`app.cognitive.feature_flags`.

Coverage:

* :class:`UnknownCognitiveFlag` raised for typos.
* :func:`all_flags_for` returns all 13 flags, defaults false.
* :func:`is_flag_enabled` honours DB rows.
* Cache returns same value within TTL; invalidate_cache drops the entry.
* :func:`emit_startup_warning_if_any_flag_enabled` no-ops outside production
  and logs a WARNING when any flag is true in production.
"""

from __future__ import annotations

import logging
import time

import pytest

from app.cognitive.feature_flags import (
    UnknownCognitiveFlag,
    _CACHE,
    _CACHE_TTL_SECONDS,
    all_flags_for,
    emit_startup_warning_if_any_flag_enabled,
    invalidate_cache,
    is_flag_enabled,
)
from app.cognitive.flags_registry import KNOWN_FLAG_NAMES


class _FakeRow:
    def __init__(self, tenant_id: str, flag_name: str, enabled: bool):
        self.tenant_id = tenant_id
        self.flag_name = flag_name
        self.enabled = enabled


class _FakeQuery:
    def __init__(self, rows):
        self._rows = rows

    def filter(self, *args, **kwargs):
        return self

    def filter_by(self, **kwargs):
        # Filter rows by the kwargs (only handles equality matches).
        filtered = self._rows
        for k, v in kwargs.items():
            filtered = [r for r in filtered if getattr(r, k) == v]
        return _FakeQuery(filtered)

    def all(self):
        return list(self._rows)


class _FakeSession:
    def __init__(self, rows):
        self.rows = rows
        self.closed = False

    def query(self, model):
        return _FakeQuery(self.rows)

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def _clear_cache():
    invalidate_cache()
    yield
    invalidate_cache()


# ---------------------------------------------------------------------------
# UnknownCognitiveFlag.
# ---------------------------------------------------------------------------


def test_unknown_flag_raises() -> None:
    with pytest.raises(UnknownCognitiveFlag) as exc:
        is_flag_enabled("tenant_a", "not_a_real_flag")
    assert exc.value.flag_name == "not_a_real_flag"
    assert exc.value.error_code == "cognitive_flag_name_unknown"
    assert exc.value.http_status == 404


# ---------------------------------------------------------------------------
# all_flags_for returns all 13 flags, defaults false.
# ---------------------------------------------------------------------------


def test_all_flags_default_false() -> None:
    db = _FakeSession(rows=[])
    flags = all_flags_for("tenant_a", db=db)
    assert set(flags.keys()) == set(KNOWN_FLAG_NAMES)
    assert all(v is False for v in flags.values())


def test_all_flags_honours_db_rows() -> None:
    db = _FakeSession(
        rows=[
            _FakeRow("tenant_a", "cognitive_loop_enabled", True),
            _FakeRow("tenant_a", "sovereignty_only", True),
        ]
    )
    flags = all_flags_for("tenant_a", db=db)
    assert flags["cognitive_loop_enabled"] is True
    assert flags["sovereignty_only"] is True
    assert flags["cognitive_memory_adapter_enabled"] is False


def test_unknown_flag_in_db_is_ignored() -> None:
    """Defence-in-depth: even if a stray row sneaks past the CHECK
    constraint, the reader ignores unknown flag names."""
    db = _FakeSession(
        rows=[
            _FakeRow("tenant_a", "definitely_not_a_known_flag", True),
        ]
    )
    flags = all_flags_for("tenant_a", db=db)
    assert "definitely_not_a_known_flag" not in flags


# ---------------------------------------------------------------------------
# is_flag_enabled.
# ---------------------------------------------------------------------------


def test_is_flag_enabled_true() -> None:
    db = _FakeSession(
        rows=[
            _FakeRow("tenant_a", "cognitive_loop_enabled", True),
        ]
    )
    assert is_flag_enabled("tenant_a", "cognitive_loop_enabled", db=db) is True


def test_is_flag_enabled_false_when_unset() -> None:
    db = _FakeSession(rows=[])
    assert is_flag_enabled("tenant_a", "cognitive_loop_enabled", db=db) is False


# ---------------------------------------------------------------------------
# Cache.
# ---------------------------------------------------------------------------


def test_cache_returns_same_within_ttl() -> None:
    db = _FakeSession(
        rows=[
            _FakeRow("tenant_a", "cognitive_loop_enabled", True),
        ]
    )
    first = all_flags_for("tenant_a", db=db)
    # Drop the row from the underlying "DB" — the cache should hide it.
    db.rows = []
    second = all_flags_for("tenant_a", db=db)
    assert first == second
    assert second["cognitive_loop_enabled"] is True


def test_invalidate_cache_for_one_tenant() -> None:
    db_a = _FakeSession(
        rows=[
            _FakeRow("tenant_a", "cognitive_loop_enabled", True),
        ]
    )
    db_b = _FakeSession(
        rows=[
            _FakeRow("tenant_b", "cognitive_loop_enabled", True),
        ]
    )
    all_flags_for("tenant_a", db=db_a)
    all_flags_for("tenant_b", db=db_b)
    invalidate_cache("tenant_a")
    assert "tenant_a" not in _CACHE
    assert "tenant_b" in _CACHE


def test_invalidate_cache_global() -> None:
    db = _FakeSession(rows=[])
    all_flags_for("tenant_a", db=db)
    all_flags_for("tenant_b", db=db)
    invalidate_cache()
    assert _CACHE == {}


# ---------------------------------------------------------------------------
# Startup warning.
# ---------------------------------------------------------------------------


def test_startup_warning_noop_outside_production(monkeypatch, caplog) -> None:
    monkeypatch.setenv("APP_ENV", "development")
    db = _FakeSession(
        rows=[
            _FakeRow("tenant_a", "cognitive_loop_enabled", True),
        ]
    )
    with caplog.at_level(logging.WARNING):
        emit_startup_warning_if_any_flag_enabled(db=db)
    assert not any("cognitive feature flags" in r.message.lower() for r in caplog.records)


def test_startup_warning_fires_in_production(monkeypatch, caplog) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    db = _FakeSession(
        rows=[
            _FakeRow("tenant_a", "cognitive_loop_enabled", True),
            _FakeRow("tenant_b", "sovereignty_only", True),
        ]
    )
    with caplog.at_level(logging.WARNING):
        emit_startup_warning_if_any_flag_enabled(db=db)
    warning_lines = [
        r.message for r in caplog.records if "cognitive feature flags ENABLED" in r.message
    ]
    assert len(warning_lines) == 1
    assert "tenant_a/cognitive_loop_enabled" in warning_lines[0]
    assert "tenant_b/sovereignty_only" in warning_lines[0]


def test_startup_warning_silent_when_no_flags_enabled(monkeypatch, caplog) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    db = _FakeSession(rows=[])
    with caplog.at_level(logging.WARNING):
        emit_startup_warning_if_any_flag_enabled(db=db)
    assert not any("cognitive feature flags ENABLED" in r.message for r in caplog.records)
