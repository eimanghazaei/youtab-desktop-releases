"""Fixtures shared by every governed-usage suite.

Session-scoped publication, function-scoped truncation. The published versions
outlive individual tests because publishing is the expensive part and because
they are meant to behave like production rows — immutable, digest-checked, and
not re-created between assertions. Everything a test actually writes is removed
before the next one runs, so no suite can depend on another's leftovers.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa

from .harness import (
    DEARER_VERSION,
    NARROW,
    NARROW_KEY,
    SUITE_POLICY_VERSION,
    VARIANT_PREFIX,
    WIDE,
    WIDE_KEY,
    ZERO_MARGIN,
    make_engine,
    make_sessions,
    publish_entitlement,
    publish_pricing,
)


@pytest.fixture(scope="session")
def engine():
    eng = make_engine()
    yield eng
    eng.dispose()


@pytest.fixture(scope="session")
def sessions(engine):
    return make_sessions(engine)


def _wipe(conn):
    """Remove everything the suites write, leaving production's rows alone.

    ``session_replication_role`` suspends the append-only ledger trigger AND the
    published-version immutability triggers for this fixture only. Production
    has no such path: suspending replication role needs privileges the runtime
    role is not meant to hold, and separate tests prove both triggers still
    refuse an ordinary UPDATE and DELETE.
    """
    conn.execute(sa.text("SET session_replication_role = replica"))
    conn.execute(sa.text("DELETE FROM usage_ledger_events"))
    conn.execute(sa.text("DELETE FROM usage_reservations"))
    conn.execute(sa.text("DELETE FROM usage_credit_funding"))
    conn.execute(sa.text("DELETE FROM simorgh_api_invoices"))
    conn.execute(sa.text("DELETE FROM simorgh_api_purchases"))
    conn.execute(sa.text("DELETE FROM commercial_package_versions WHERE provenance_ref = 'retail-test'"))
    conn.execute(sa.text("DELETE FROM commercial_packages WHERE provenance_ref = 'retail-test'"))


@pytest.fixture(scope="session", autouse=True)
def published(engine):
    """The suites' own published pricing policy and entitlement versions."""
    with engine.begin() as c:
        publish_pricing(c, ZERO_MARGIN)
        publish_entitlement(c, WIDE, WIDE_KEY)
        publish_entitlement(c, NARROW, NARROW_KEY)
    yield
    with engine.begin() as c:
        _wipe(c)
        c.execute(
            sa.text(
                "DELETE FROM package_entitlement_versions WHERE package_key IN (:w, :n)"
                " OR package_key LIKE :prefix"
            ),
            {"w": WIDE_KEY, "n": NARROW_KEY, "prefix": f"{VARIANT_PREFIX}%"},
        )
        c.execute(
            sa.text("DELETE FROM pricing_policy_versions WHERE policy_version IN (:v, :d)"),
            {"v": SUITE_POLICY_VERSION, "d": DEARER_VERSION},
        )
        c.execute(sa.text("SET session_replication_role = origin"))


@pytest.fixture(autouse=True)
def clean(engine, published):
    """Governed rows and per-test variants, gone between tests."""
    with engine.begin() as c:
        _wipe(c)
        # Per-test variants only. The session-scoped packages survive.
        c.execute(
            sa.text("DELETE FROM package_entitlement_versions WHERE package_key LIKE :prefix"),
            {"prefix": f"{VARIANT_PREFIX}%"},
        )
        c.execute(
            sa.text("DELETE FROM pricing_policy_versions WHERE policy_version = :v"),
            {"v": DEARER_VERSION},
        )
        c.execute(sa.text("SET session_replication_role = origin"))
    yield


@pytest.fixture
def db(sessions):
    session = sessions()
    yield session
    session.close()
