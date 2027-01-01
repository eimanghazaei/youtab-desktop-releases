"""Shared fixtures and helpers for the governed-usage suites.

Why a harness rather than three copies
--------------------------------------
Three suites exercise the same subsystem from different angles — the lifecycle,
the authority binding, and hostile input — and all three need the same thing to
be true before they start: a real PostgreSQL, migrations at head, and a set of
PUBLISHED entitlement and pricing versions to bind against.

That last point is the one worth stating. The lifecycle accepts no entitlement
or pricing document; it resolves published rows and re-derives the documents
from them. So a suite that wants different limits cannot simply construct an
object — it has to publish one, digest and all, exactly as an Owner would.
These helpers do that and nothing more privileged: every row they write is a
row the production path would accept, and every authority they hand back has
been through the same verification the lifecycle applies.
"""

from __future__ import annotations

import json
import os
import threading
import uuid

import pytest
import sqlalchemy as sa
from app.entitlements.contracts import document_digest
from app.entitlements.free_v2 import FREE_V2_DOCUMENT
from app.usage import binding as B
from app.usage.contracts import ProviderUsage, UsageRefused
from app.usage.pricing import PRICING_POLICY_V1, pricing_digest
from app.usage.windows import compute_units_used
from sqlalchemy.orm import sessionmaker

URL = os.environ.get("USAGE_TEST_DATABASE_URL", "")

#: Everything load-bearing in these suites is a property of the storage engine
#: rather than of the Python: ``pg_advisory_xact_lock``, partial unique indexes,
#: row triggers, composite foreign keys, and isolation between genuinely
#: concurrent connections. SQLite has none of them and would report every test
#: as passing while proving nothing, so the suites skip rather than pretend —
#: and CI's validator fails the build if they ever actually do skip.
POSTGRES_ONLY = pytest.mark.skipif(
    not URL.startswith("postgresql"),
    reason="governed usage semantics are PostgreSQL-only; set USAGE_TEST_DATABASE_URL",
)

PRODUCT = "youtab"

#: Zero safety margin, so a reservation equals exactly the computed amount and
#: boundary assertions can be exact rather than approximate.
#:
#: It carries its OWN version name. Two documents sharing one version string is
#: precisely the ambiguity the binding layer refuses; the suites must not create
#: the state they exist to prove is impossible.
SUITE_POLICY_VERSION = "youtab-usage-suite-zero-margin.v1"
ZERO_MARGIN = PRICING_POLICY_V1.model_copy(
    update={
        "reservation_safety_margin_percent": 0,
        "policy_version": SUITE_POLICY_VERSION,
    }
)

#: Room for eight in flight, so a concurrency limit never masks the limit a
#: test is actually about.
WIDE = FREE_V2_DOCUMENT.model_copy(
    update={
        "concurrency": FREE_V2_DOCUMENT.concurrency.model_copy(update={"max_active_requests": 8}),
        "pricing_policy_version": SUITE_POLICY_VERSION,
    }
)

#: The real two-slot policy, republished against the suite's pricing policy so
#: its arithmetic is exact. Everything else is Free v2 unchanged.
NARROW = FREE_V2_DOCUMENT.model_copy(update={"pricing_policy_version": SUITE_POLICY_VERSION})

#: A second published policy, differing in ONE field so a difference in a
#: settled amount is unambiguous: the same cost buys a tenth as many Compute
#: Units. Used to prove settlement follows the version bound at reserve time
#: rather than whatever superseded it.
DEARER_VERSION = "youtab-usage-suite-dearer.v1"
DEARER = PRICING_POLICY_V1.model_copy(
    update={
        "policy_version": DEARER_VERSION,
        "reservation_safety_margin_percent": 0,
        "compute_unit_micro_usd": 50,
    }
)

#: Published once for the whole session, plus a prefix for the per-test variants
#: that ``clean`` removes between tests.
WIDE_KEY = "suite_wide"
NARROW_KEY = "suite_narrow"
VARIANT_PREFIX = "sv_"

#: 10_000 in + 5_000 out on the flash tier = 4_900 micro-EUR = exactly 10 CU.
U10 = ProviderUsage(uncached_input_tokens=10_000, output_tokens=5_000)
U5 = ProviderUsage(uncached_input_tokens=5_000, output_tokens=2_500)
U30 = ProviderUsage(uncached_input_tokens=30_000, output_tokens=15_000)
#: For the vision tiers. Their engines carry no rates in pricing v1, so they
#: price at the deliberately-pessimistic fallback; a normal-sized request would
#: exhaust the CU allowance and a CU refusal would mask the tier limit under
#: test. Small enough that only the intended limit can fire.
TINY = ProviderUsage(uncached_input_tokens=10, output_tokens=5)

AMOUR, ALPHA, ECO = "amour.v03", "alpha.v06", "eco.v01"
PIROUZ, HOMA = "pirouz.v20", "homa"
FLASH = "deepseek.v4_flash"


PUBLISH_ENTITLEMENT_SQL = sa.text(
    "INSERT INTO package_entitlement_versions (id, package_key, product_id, version,"
    " effective_from, effective_until, status, config, config_digest,"
    " pricing_policy_version, provenance_ref, created_at)"
    " VALUES (:id, :package_key, :product_id, :version, now() - interval '1 hour', NULL,"
    " 'enabled', :config, :digest, :policy_version, 'test/usage-suite', now())"
)


def _publish_pricing_sql(effective_from: str) -> sa.TextClause:
    """``effective_from`` is interpolated because it is a SQL interval expression.

    Never caller data: the only two values it ever takes are the two literals
    below, chosen by the test. It is a parameter of the FIXTURE, not of a
    request — and it has to be an expression rather than a bound value so the
    instant comes from the database clock, the same one every window comparison
    uses.
    """
    assert effective_from in ("now() - interval '1 hour'", "now() + interval '1 day'")
    return sa.text(
        "INSERT INTO pricing_policy_versions (id, policy_version, product_id,"
        " effective_from, effective_until, status, config, config_digest,"
        " provenance_ref, created_at)"
        f" VALUES (:id, :v, :p, {effective_from}, now() + interval '3650 days',"
        " 'enabled', :config, :digest, 'test/usage-suite', now())"
    )


def publish_pricing(conn, document, *, effective_from="now() - interval '1 hour'"):
    """Publish one pricing policy as a REAL immutable row.

    ``effective_until`` is set rather than left NULL because
    ``uq_pricing_policy_single_active`` permits exactly one OPEN-ENDED enabled
    policy per product and production's already holds that slot. A policy with a
    scheduled end is still in force and still resolvable by name — which is the
    only way anything ever resolves one, so there is no ambiguity to create.
    """
    conn.execute(
        _publish_pricing_sql(effective_from),
        {
            "id": f"ppv_{uuid.uuid4().hex}",
            "v": document.policy_version,
            "p": PRODUCT,
            "config": json.dumps(document.model_dump(mode="json"), sort_keys=True),
            "digest": pricing_digest(document),
        },
    )


def publish_entitlement(conn, document, package_key, *, version=1):
    """Publish one entitlement document as a REAL immutable version row.

    The document's own ``package_key`` is rewritten to match the row's, because
    the two are cross-checked at bind time: a row relabelled without its
    document is a conflict, and a suite that produced that state accidentally
    would be testing the wrong thing.
    """
    doc = document.model_copy(update={"package_key": package_key})
    row_id = f"pev_{uuid.uuid4().hex}"
    conn.execute(
        PUBLISH_ENTITLEMENT_SQL,
        {
            "id": row_id,
            "package_key": package_key,
            "product_id": PRODUCT,
            "version": version,
            "config": json.dumps(doc.model_dump(mode="json"), sort_keys=True),
            "digest": document_digest(doc),
            "policy_version": doc.pricing_policy_version or SUITE_POLICY_VERSION,
        },
    )
    return row_id


def new_account() -> str:
    return f"acct-{uuid.uuid4().hex[:10]}"


def authority_of(db, package_key=WIDE_KEY):
    """The verified authority of one published package. Read from the database."""
    version_id = db.execute(
        sa.text(
            "select id from package_entitlement_versions"
            " where package_key = :k and product_id = :p and effective_until IS NULL"
        ),
        {"k": package_key, "p": PRODUCT},
    ).scalar_one()
    return B.authority_for_version(db, entitlement_version_id=version_id, product_id=PRODUCT)


def publish_variant(db, document):
    """Publish a per-test entitlement variant and return its bound authority."""
    key = f"{VARIANT_PREFIX}{uuid.uuid4().hex[:12]}"
    publish_entitlement(db, document, key)
    db.commit()
    return authority_of(db, key)


def production_versions(db):
    """The ids of the versions migration 0048 published. Never modified here."""
    ent = db.execute(
        sa.text(
            "select id from package_entitlement_versions where package_key='free' and version=2"
        )
    ).scalar_one()
    pol = db.execute(
        sa.text("select id from pricing_policy_versions where policy_version=:v"),
        {"v": PRICING_POLICY_V1.policy_version},
    ).scalar_one()
    return ent, pol


def args(
    db,
    account,
    *,
    profile=AMOUR,
    engine_id=FLASH,
    usage=U10,
    authority=None,
    key=None,
    tenant_id=None,
    product_id=PRODUCT,
    principal_user_id="user-1",
    operation="chat",
):
    return {
        "billing_account_id": account,
        "tenant_id": tenant_id if tenant_id is not None else account,
        "product_id": product_id,
        "principal_user_id": principal_user_id,
        "profile_id": profile,
        "operation": operation,
        "authority": authority if authority is not None else authority_of(db),
        "engine_id": engine_id,
        "estimated_usage": usage,
        "idempotency_key": key or f"k-{uuid.uuid4().hex}",
    }


def db_now(db):
    return db.execute(sa.text("select now()")).scalar_one()


def cu_used(db, account):
    return compute_units_used(
        db, billing_account_id=account, product_id=PRODUCT, now=db_now(db), window_seconds=86400
    )


def race(sessions, count, make_call):
    """`count` genuinely simultaneous calls on independent connections."""
    barrier = threading.Barrier(count)
    results: list[str] = []
    guard = threading.Lock()

    def worker():
        session = sessions()
        try:
            barrier.wait()
            make_call(session)
            session.commit()
            with guard:
                results.append("granted")
        except UsageRefused as refusal:
            session.rollback()
            with guard:
                results.append(refusal.code.value)
        finally:
            session.close()

    threads = [threading.Thread(target=worker) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


def make_engine():
    return sa.create_engine(URL, future=True)


def make_sessions(engine):
    return sessionmaker(bind=engine, future=True)
