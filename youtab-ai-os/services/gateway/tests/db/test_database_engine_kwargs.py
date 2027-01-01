"""Unit tests for ``app.db.database._build_engine_kwargs``.

Proves the engine-config branch table in the module docstring is
correct for every URL shape we care about: Postgres (prod), in-memory
SQLite (tests), file-based SQLite (dev / offline cache), and the
edge cases that string equality would silently miss (the short
``sqlite://`` form and URLs with query params).

These tests do NOT create a real engine — they only inspect the
kwargs dict — so they run in milliseconds and can't be flaked by
missing drivers.
"""

from __future__ import annotations

import pytest
from app.db.database import _build_engine_kwargs
from sqlalchemy.pool import StaticPool

# ---------------------------------------------------------------------------
# In-memory SQLite — every legal shape must select StaticPool
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "sqlite:///:memory:",
        "sqlite://",
        # Query-string form: SQLAlchemy drops the query when computing
        # url.database, so ":memory:" survives.
        "sqlite:///:memory:?cache=shared",
    ],
)
def test_in_memory_sqlite_uses_static_pool(url: str) -> None:
    """Every recognised in-memory URL shape must return StaticPool.

    Regression guard for the 2026-07-13 test-infra brittleness
    incident: the initial fix used ``==`` against
    ``sqlite:///:memory:`` and silently broke on the other two
    shapes. Parametrising here keeps the guard cheap and honest.
    """
    kwargs = _build_engine_kwargs(url)
    assert kwargs["poolclass"] is StaticPool
    assert kwargs["connect_args"] == {"check_same_thread": False}
    # In-memory has no meaningful "connection pool" — pre-ping would
    # be a wasted round-trip. We deliberately omit it.
    assert "pool_pre_ping" not in kwargs


# ---------------------------------------------------------------------------
# File-based SQLite — check_same_thread=False, but NOT StaticPool
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "sqlite:///./dev.db",
        "sqlite:////tmp/test.db",
        "sqlite:///relative/path/db.sqlite",
    ],
)
def test_file_based_sqlite_uses_default_pool(url: str) -> None:
    """File-based SQLite: allow cross-thread access, keep pool_pre_ping."""
    kwargs = _build_engine_kwargs(url)
    assert "poolclass" not in kwargs, (
        f"File-based SQLite must NOT use StaticPool (would serialise "
        f"all requests to one connection). Got: {kwargs}"
    )
    assert kwargs["connect_args"] == {"check_same_thread": False}
    assert kwargs["pool_pre_ping"] is True


# ---------------------------------------------------------------------------
# Postgres — default kwargs, no SQLite-specific flags leak in
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://user:pw@host:5432/youtab_ai",
        "postgresql+psycopg2://user:pw@host/youtab_ai",
        "postgresql+asyncpg://user:pw@host/youtab_ai",
    ],
)
def test_postgres_uses_pool_pre_ping_only(url: str) -> None:
    """Postgres path must be identical to the pre-fix behaviour.

    Prod safety: any change to this must be a deliberate migration
    with load testing. This test freezes the current shape.
    """
    kwargs = _build_engine_kwargs(url)
    assert kwargs == {
        "pool_pre_ping": True
    }, f"Postgres kwargs must be exactly the pre-fix shape. Got: {kwargs}"
    # Belt-and-suspenders: no SQLite-only knobs leaked into prod path.
    assert "poolclass" not in kwargs
    assert "connect_args" not in kwargs


# ---------------------------------------------------------------------------
# MySQL — treated like Postgres (any real RDBMS)
# ---------------------------------------------------------------------------


def test_mysql_uses_pool_pre_ping_only() -> None:
    """Non-SQLite backends fall through to the default RDBMS branch."""
    kwargs = _build_engine_kwargs("mysql+pymysql://user:pw@host/db")
    assert kwargs == {"pool_pre_ping": True}
