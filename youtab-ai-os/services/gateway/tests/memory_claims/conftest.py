"""Shared fixtures for the ADR-0068 memory-claims unit suite.

The default backend is in-memory SQLite behind a ``StaticPool`` so every session
the worker opens (claim, read, finalize) sees the same database. Row-Level
Security, the partial unique constraint and cross-tenant isolation are
PostgreSQL guarantees proven separately in the ``*_pg.py`` modules, which fail
closed when no disposable PostgreSQL is configured.
"""

from __future__ import annotations

import sqlalchemy as sa
import pytest
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.memory_claims.models import CLAIM_TABLES


@pytest.fixture
def claims_engine():
    engine = sa.create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    for table in CLAIM_TABLES:
        table.create(engine, checkfirst=False)
    return engine


@pytest.fixture
def claims_session_factory(claims_engine):
    return sessionmaker(bind=claims_engine, class_=Session, expire_on_commit=False)


@pytest.fixture
def claims_session(claims_session_factory) -> Session:
    with claims_session_factory() as session:
        yield session
