"""Fixtures for the commercial-catalogue suite.

PostgreSQL only, for the same reasons the usage suite is: the "one price at a
time" control is a PARTIAL unique index and the immutability control is a row
trigger. Neither exists on SQLite, which would report every test here as
passing while proving nothing about either.
"""

from __future__ import annotations

import json
import os
import uuid

import pytest
import sqlalchemy as sa
from app.entitlements.contracts import document_digest
from app.entitlements.free_v2 import FREE_V2_DOCUMENT
from sqlalchemy.orm import sessionmaker

URL = os.environ.get("USAGE_TEST_DATABASE_URL", "")

POSTGRES_ONLY = pytest.mark.skipif(
    not URL.startswith("postgresql"),
    reason="commercial catalogue controls are PostgreSQL-only; set USAGE_TEST_DATABASE_URL",
)

PRODUCT = "youtab"
#: Every package this suite publishes uses a key with this prefix, so cleanup
#: is exact and the seeded inventory is never touched.
TEST_PREFIX = "ct_"


@pytest.fixture(scope="session")
def engine():
    eng = sa.create_engine(URL, future=True)
    yield eng
    eng.dispose()


@pytest.fixture(scope="session")
def sessions(engine):
    return sessionmaker(bind=engine, future=True)


def _wipe(conn):
    """Remove the suite's own packages and versions, and nothing else.

    ``session_replication_role`` suspends the immutability trigger for this
    fixture only — the production path has no such switch, and a test proves
    the trigger still refuses an UPDATE and a DELETE there.
    """
    conn.execute(sa.text("SET session_replication_role = replica"))
    conn.execute(
        sa.text("DELETE FROM commercial_package_versions WHERE package_key LIKE :p"),
        {"p": f"{TEST_PREFIX}%"},
    )
    conn.execute(
        sa.text("DELETE FROM commercial_packages WHERE package_key LIKE :p"),
        {"p": f"{TEST_PREFIX}%"},
    )
    conn.execute(
        sa.text("DELETE FROM package_entitlement_versions WHERE package_key LIKE :p"),
        {"p": f"{TEST_PREFIX}%"},
    )
    conn.execute(sa.text("SET session_replication_role = origin"))


@pytest.fixture(autouse=True)
def clean(engine):
    with engine.begin() as c:
        _wipe(c)
    yield
    with engine.begin() as c:
        _wipe(c)


@pytest.fixture
def db(sessions):
    session = sessions()
    yield session
    session.close()


def publish_entitlement_for(db, package_key):
    """Publish a REAL entitlement version for ``package_key``, and return its id.

    A commercial version may only grant an entitlement version for the same
    package — that is the cross-authority check, and it is the reason nothing
    but Free ships priced. A suite that wants to publish a purchasable package
    therefore has to publish its entitlement first, in the same order an Owner
    would: entitlement version, then commercial version.

    Free v2's document with the key rewritten, so the limits are real published
    limits rather than something invented here.
    """
    document = FREE_V2_DOCUMENT.model_copy(update={"package_key": package_key})
    version_id = f"pev_{uuid.uuid4().hex}"
    db.execute(
        sa.text(
            "INSERT INTO package_entitlement_versions (id, package_key, product_id, version,"
            " effective_from, effective_until, status, config, config_digest,"
            " pricing_policy_version, provenance_ref, created_at)"
            " VALUES (:id, :k, :p, 1, now() - interval '1 hour', NULL, 'enabled', :config,"
            " :digest, :pv, 'test/commerce', now())"
        ),
        {
            "id": version_id,
            "k": package_key,
            "p": PRODUCT,
            "config": json.dumps(document.model_dump(mode="json"), sort_keys=True),
            "digest": document_digest(document),
            "pv": document.pricing_policy_version,
        },
    )
    db.commit()
    return version_id
