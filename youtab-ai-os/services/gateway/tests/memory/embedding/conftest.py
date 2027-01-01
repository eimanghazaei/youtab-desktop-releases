"""Fixtures for the embedding-identity suite (ADR-0052).

PostgreSQL only, because the invariants under test are database behaviour: the
NOT-VALID check constraint (a vector implies a space id), the before-``LIMIT``
space filter, and the atomic identity write. A fake store cannot prove a
predicate ran before ``LIMIT``, so a non-Postgres backend is skipped rather than
reporting a green that proves nothing.

Set ``EMBED_TEST_DATABASE_URL`` (or reuse ``DATABASE_URL``) to a dedicated
PostgreSQL whose schema was built by ``scripts/ops/bootstrap_schema.py``.
"""

from __future__ import annotations

import os
import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

URL = os.environ.get("EMBED_TEST_DATABASE_URL") or os.environ.get("DATABASE_URL", "")

POSTGRES_ONLY = pytest.mark.skipif(
    not URL.startswith("postgresql"),
    reason="embedding identity controls are PostgreSQL-only; set EMBED_TEST_DATABASE_URL",
)

#: Every row this suite writes is tenant-scoped with this prefix, so cleanup is
#: exact and never touches anything else in a shared database.
TENANT_PREFIX = "et_"

_CLEAN_TABLES = (
    "memory_embedding_identity",
    "memory_embedding_reindex_cursor",
    "memory_episodic",
    "memory_reflective",
)


@pytest.fixture(scope="session")
def engine():
    if not URL.startswith("postgresql"):
        pytest.skip("PostgreSQL required")
    eng = sa.create_engine(URL, future=True)
    # Idempotently ensure the two governed tables exist even if this suite runs
    # against a DB that predates them; the vector-table columns come from the
    # bootstrap. checkfirst=True makes this a no-op on a current schema.
    from app.memory.embedding.models import (
        MemoryEmbeddingIdentity,
        MemoryEmbeddingReindexCursor,
    )

    for model in (MemoryEmbeddingIdentity, MemoryEmbeddingReindexCursor):
        model.__table__.create(bind=eng, checkfirst=True)
    yield eng
    eng.dispose()


@pytest.fixture(scope="session")
def sessions(engine) -> sessionmaker:
    return sessionmaker(bind=engine, future=True, expire_on_commit=False)


@pytest.fixture
def session_factory(sessions):
    return sessions


@pytest.fixture
def db(sessions) -> Session:
    s = sessions()
    try:
        yield s
    finally:
        s.close()


@pytest.fixture
def tenant(engine) -> str:
    """A unique tenant id for one test, with exact teardown of its rows."""

    tid = TENANT_PREFIX + uuid.uuid4().hex[:12]
    yield tid
    with engine.begin() as conn:
        for table in _CLEAN_TABLES:
            conn.execute(sa.text(f"DELETE FROM {table} WHERE tenant_id = :t"), {"t": tid})


@pytest.fixture(autouse=True)
def _reset_active_engine():
    """Drop the cached active engine around each test so config changes apply."""

    from app.memory.embedding.registry import reset_active_engine

    reset_active_engine()
    yield
    reset_active_engine()
