"""Postgres engine + Base.

The connection string is sourced from the centralised settings module
(``app.core.settings``) so that the database password is never embedded
in the repository. The previous hardcoded URL is kept *only* as the
non-production default that ``Settings`` falls back to when no env is
set, and the production-safety check refuses to boot a production
gateway that still has the placeholder.

Engine configuration branches on backend + in-memory detection
(see ``_build_engine_kwargs``):

* **Postgres (prod / staging / prod-like CI)** — default config plus
  ``pool_pre_ping=True`` so a stale connection is quietly recycled
  before the next real query, avoiding the classic
  "server closed the connection unexpectedly" first-request-after-idle
  failure.

* **In-memory SQLite (`sqlite:///:memory:`, `sqlite://`, or the same
  with query params like `?cache=shared`)** — used only by unit and
  integration tests. Requires a single shared connection across
  every thread the app uses (FastAPI's TestClient dispatches request
  handling to a worker thread separate from the fixture setup
  thread). Without ``StaticPool`` + ``check_same_thread=False`` each
  thread gets its own private in-memory database — tables created by
  a fixture on thread A are invisible to the handler running on
  thread B, which surfaces as
  ``sqlite3.OperationalError: no such table: <name>``.

* **File-based SQLite (dev / offline CI cache)** — uses
  ``check_same_thread=False`` so a multi-threaded app can share the
  file, plus ``pool_pre_ping`` for symmetry with the Postgres path.

The backend + memory detection uses
``sqlalchemy.engine.url.make_url`` rather than string equality so URL
query params and the short ``sqlite://`` form both dispatch
correctly (see the "Test infra brittleness" incident, 2026-07-13:
the initial fix used ``DATABASE_URL == 'sqlite:///:memory:'`` and
silently failed on ``sqlite://`` and any URL with a query string,
which is exactly the kind of brittleness this module now defends
against).
"""

from __future__ import annotations

from app.core.settings import get_settings
from sqlalchemy import create_engine
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.pool import StaticPool

_settings = get_settings()

DATABASE_URL: str = _settings.database_url
COMMERCE_ADMIN_DATABASE_URL: str = _settings.commerce_admin_database_url
MEMORY_MAINTENANCE_DATABASE_URL: str = _settings.memory_maintenance_database_url
# Process-role fencing is part of the credential boundary, not merely startup
# validation.  Even if an operator accidentally injects both DSNs, no process
# can construct both privileged session factories.
LEARNING_ADOPTION_DATABASE_URL: str = (
    _settings.learning_adoption_database_url if _settings.process_role == "gateway" else ""
)
LEARNING_PRODUCER_DATABASE_URL: str = (
    _settings.learning_producer_database_url
    if _settings.process_role in {"learning-producer", "learning-producer-api"}
    else ""
)
LEARNING_VERIFIER_DATABASE_URL: str = (
    _settings.learning_verifier_database_url
    if _settings.process_role in {"learning-verifier", "learning-verifier-api"}
    else ""
)


def _build_engine_kwargs(url_str: str) -> dict:
    """Return ``create_engine`` kwargs appropriate for the given URL.

    Isolated from the module-level engine so it can be unit-tested
    without booting the whole database module. See module docstring
    for the branch rationale.

    Parameters
    ----------
    url_str
        A SQLAlchemy connection URL, e.g. ``sqlite:///:memory:``,
        ``sqlite://``, ``sqlite:///./dev.db``, or
        ``postgresql+psycopg2://user:pw@host/db``.

    Returns
    -------
    dict
        Keyword arguments ready to be splatted into
        ``sqlalchemy.create_engine``.
    """
    url = make_url(url_str)
    backend = url.get_backend_name()

    if backend == "sqlite":
        # SQLAlchemy treats an empty/absent database or the literal
        # ":memory:" as in-memory. Query params (e.g. ?cache=shared)
        # are dropped by url.database, so this check is stable.
        is_in_memory = url.database in (None, "", ":memory:")
        if is_in_memory:
            return {
                "connect_args": {"check_same_thread": False},
                "poolclass": StaticPool,
            }
        # File-based SQLite (dev / offline test cache).
        return {
            "connect_args": {"check_same_thread": False},
            "pool_pre_ping": True,
        }

    # Postgres / MySQL / any real RDBMS.
    return {"pool_pre_ping": True}


engine = create_engine(
    DATABASE_URL,
    hide_parameters=True,
    **_build_engine_kwargs(DATABASE_URL),
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


def _commerce_admin_engine():
    """The publish path's privileged engine, or the runtime engine when the
    privileged DSN is not configured (SQLite tests, non-production).

    Production MUST set ``COMMERCE_ADMIN_DATABASE_URL``: the runtime role cannot
    INSERT into the entitlement ledger, so the fallback silently breaks the
    Superadmin publish there (the INSERT is denied at the database).
    """
    if COMMERCE_ADMIN_DATABASE_URL:
        return create_engine(
            COMMERCE_ADMIN_DATABASE_URL,
            hide_parameters=True,
            **_build_engine_kwargs(COMMERCE_ADMIN_DATABASE_URL),
        )
    return engine


CommerceAdminSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=_commerce_admin_engine(),
)


def _memory_maintenance_engine():
    """Return the isolated Memory worker engine.

    Local/SQLite development retains one database. Production startup already
    refuses an absent dedicated DSN, preventing a silent runtime-role fallback.
    """

    if MEMORY_MAINTENANCE_DATABASE_URL:
        return create_engine(
            MEMORY_MAINTENANCE_DATABASE_URL,
            hide_parameters=True,
            **_build_engine_kwargs(MEMORY_MAINTENANCE_DATABASE_URL),
        )
    return engine


MemoryMaintenanceSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=_memory_maintenance_engine(),
)


def _learning_adoption_engine():
    """Return the dedicated Learning mutation engine, never runtime fallback.

    ``None`` keeps local imports and read-only routes available while mutation
    dependency code reports an honest 503. Production configuration and deploy
    preflight require the DSN, so a serving production candidate cannot reach
    this state.
    """

    if not LEARNING_ADOPTION_DATABASE_URL:
        return None
    return create_engine(
        LEARNING_ADOPTION_DATABASE_URL,
        hide_parameters=True,
        **_build_engine_kwargs(LEARNING_ADOPTION_DATABASE_URL),
    )


_learning_adoption_bind = _learning_adoption_engine()
LearningAdoptionSessionLocal = (
    sessionmaker(autocommit=False, autoflush=False, bind=_learning_adoption_bind)
    if _learning_adoption_bind is not None
    else None
)


def _learning_verifier_engine():
    """Return the independent Learning evidence writer with no fallback."""

    if not LEARNING_VERIFIER_DATABASE_URL:
        return None
    return create_engine(
        LEARNING_VERIFIER_DATABASE_URL,
        hide_parameters=True,
        **_build_engine_kwargs(LEARNING_VERIFIER_DATABASE_URL),
    )


_learning_verifier_bind = _learning_verifier_engine()
LearningVerifierSessionLocal = (
    sessionmaker(autocommit=False, autoflush=False, bind=_learning_verifier_bind)
    if _learning_verifier_bind is not None
    else None
)


def _learning_producer_engine():
    """Return candidate-intake authority only in the producer process."""

    if not LEARNING_PRODUCER_DATABASE_URL:
        return None
    return create_engine(
        LEARNING_PRODUCER_DATABASE_URL,
        hide_parameters=True,
        **_build_engine_kwargs(LEARNING_PRODUCER_DATABASE_URL),
    )


_learning_producer_bind = _learning_producer_engine()
LearningProducerSessionLocal = (
    sessionmaker(autocommit=False, autoflush=False, bind=_learning_producer_bind)
    if _learning_producer_bind is not None
    else None
)

Base = declarative_base()
