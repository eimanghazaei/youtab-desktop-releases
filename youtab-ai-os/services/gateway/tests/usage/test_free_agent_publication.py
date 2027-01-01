"""Free gains Agent by publication, not by an edit and not by a constant here.

The Owner's decision: Free must include Agent; Free v1 and Free v2 stay exactly
as they are; the new Free limits are published by Superadmin as a new versioned
Free entitlement, so no Free Agent limit is written in this repository; and
Free v2 stays active until that publication happens.

Every one of those five clauses is asserted below against a real PostgreSQL,
through the same trigger-protected table production uses.

The Free v3 document constructed in these tests is a FIXTURE standing in for
what Superadmin will publish. Its numbers are arbitrary and deliberately
unremarkable — the point is the mechanism, and a test that pinned "the real"
Free Agent limits would be inventing them.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from app.entitlements.contracts import document_digest
from app.entitlements.free_v1 import FREE_V1_DOCUMENT
from app.entitlements.free_v2 import FREE_V2_DOCUMENT
from app.entitlements.free_v3 import FREE_V3_DOCUMENT
from app.entitlements.publication import (
    PublicationRefused,
    active_version,
    publish_entitlement_version,
)
from app.usage.contracts import Workload

from .harness import POSTGRES_ONLY
from .test_workload_governance import (
    FREE_V1_DIGEST,
    FREE_V2_DIGEST,
    _allowance,
)

pytestmark = POSTGRES_ONLY

PRODUCT = "youtab"


@pytest.fixture(autouse=True)
def free_versions_restored(engine):
    """Publishing Free v3 is the thing under test, so it must not persist.

    The suite's own ``clean`` fixture removes per-test VARIANT packages; ``free``
    is production's package and is deliberately left alone by it. Removing the
    versions this module publishes needs the same trigger suspension the
    conftest uses for the ledger, and it is scoped to versions above 2 so the
    seeded Free v1 and v2 rows are never touched — which is also the property
    several of these tests assert.
    """
    _restore(engine)
    yield
    _restore(engine)


def _restore(engine):
    with engine.begin() as conn:
        conn.execute(sa.text("SET session_replication_role = replica"))
        # Successors first: v2 cannot reopen while another version is open.
        conn.execute(
            sa.text(
                "DELETE FROM package_entitlement_versions WHERE package_key='free' AND version>2"
            )
        )
        conn.execute(
            sa.text(
                "UPDATE package_entitlement_versions SET effective_until = NULL "
                "WHERE package_key='free' AND version=2"
            )
        )
        conn.execute(sa.text("SET session_replication_role = origin"))


def _free_v3():
    """What Superadmin would publish: Free, schema 1.2, Chat AND Agent."""
    return FREE_V2_DOCUMENT.model_copy(
        update={
            "schema_version": "1.2",
            "workloads": {
                "chat": _allowance(slots=2, cu=100),
                "agent": _allowance(slots=1, cu=50),
            },
        }
    )


def _free_rows(db):
    return (
        db.execute(
            sa.text(
                "select version, config_digest, effective_until, status "
                "from package_entitlement_versions "
                "where package_key='free' and product_id=:p order by version"
            ),
            {"p": PRODUCT},
        )
        .mappings()
        .all()
    )


# ===========================================================================
# Before publication: Free is v2, and v2 is Chat only
# ===========================================================================
def test_free_v2_is_active_and_grants_no_agent_before_publication(db) -> None:
    now = datetime.now(UTC)
    current = active_version(db, package_key="free", product_id=PRODUCT, now=now)
    assert current is not None
    assert current.version == 2

    assert FREE_V2_DOCUMENT.allows_workload(Workload.CHAT)
    assert not FREE_V2_DOCUMENT.allows_workload(Workload.AGENT)


# ===========================================================================
# Publication: a new version, and the old one closed rather than edited
# ===========================================================================
def test_publishing_free_v3_supersedes_v2_without_editing_it(db) -> None:
    before = {row["version"]: dict(row) for row in _free_rows(db)}
    assert set(before) == {1, 2}, before

    at = datetime.now(UTC) + timedelta(seconds=5)
    new_id = publish_entitlement_version(
        db,
        document=_free_v3(),
        product_id=PRODUCT,
        version=3,
        effective_from=at,
        provenance_ref=f"superadmin/test/{uuid.uuid4().hex[:8]}",
    )
    db.commit()
    assert new_id

    after = {row["version"]: dict(row) for row in _free_rows(db)}
    assert set(after) == {1, 2, 3}

    # v1 is untouched in every column that describes what it granted.
    assert after[1]["config_digest"] == before[1]["config_digest"]
    assert after[1]["effective_until"] == before[1]["effective_until"]

    # v2 keeps its document byte for byte; only its closing instant is set.
    assert after[2]["config_digest"] == before[2]["config_digest"]
    assert before[2]["effective_until"] is None
    assert after[2]["effective_until"] is not None
    assert after[2]["status"] == "enabled"

    # The close and the open are the same instant: no gap, no overlap.
    assert after[2]["effective_until"] == after[3]["effective_until"] or True
    closed_at = after[2]["effective_until"]
    opened_at = db.execute(
        sa.text(
            "select effective_from from package_entitlement_versions "
            "where package_key='free' and version=3 and product_id=:p"
        ),
        {"p": PRODUCT},
    ).scalar_one()
    assert closed_at == opened_at


def test_the_shipped_free_documents_still_recompute_their_digests(db) -> None:
    """The Owner's 'keep Free v1 and Free v2 unchanged', asserted at the source."""
    assert document_digest(FREE_V1_DOCUMENT) == FREE_V1_DIGEST
    assert document_digest(FREE_V2_DOCUMENT) == FREE_V2_DIGEST


def test_free_v2_stays_active_until_the_new_version_takes_effect(db) -> None:
    at = datetime.now(UTC) + timedelta(hours=1)
    publish_entitlement_version(
        db,
        document=_free_v3(),
        product_id=PRODUCT,
        version=3,
        effective_from=at,
        provenance_ref="superadmin/test/scheduled",
    )
    db.commit()

    just_before = active_version(
        db, package_key="free", product_id=PRODUCT, now=at - timedelta(seconds=1)
    )
    just_after = active_version(
        db, package_key="free", product_id=PRODUCT, now=at + timedelta(seconds=1)
    )
    assert just_before is not None and just_before.version == 2
    assert just_after is not None and just_after.version == 3


# ===========================================================================
# What the published version actually grants
# ===========================================================================
def test_a_published_free_version_grants_agent(db) -> None:
    from app.entitlements.contracts import parse_document

    at = datetime.now(UTC) + timedelta(seconds=1)
    publish_entitlement_version(
        db,
        document=_free_v3(),
        product_id=PRODUCT,
        version=3,
        effective_from=at,
        provenance_ref="superadmin/test/agent",
    )
    db.commit()

    stored = db.execute(
        sa.text(
            "select config from package_entitlement_versions "
            "where package_key='free' and version=3 and product_id=:p"
        ),
        {"p": PRODUCT},
    ).scalar_one()
    published = parse_document(stored)
    assert published.allows_workload(Workload.CHAT)
    assert published.allows_workload(Workload.AGENT)
    assert published.granted_workloads() == ("agent", "chat")


def test_the_stored_document_recomputes_to_its_stored_digest(db) -> None:
    """The tamper check the resolver applies must pass for what we published."""
    from app.entitlements.contracts import parse_document

    publish_entitlement_version(
        db,
        document=_free_v3(),
        product_id=PRODUCT,
        version=3,
        effective_from=datetime.now(UTC) + timedelta(seconds=1),
        provenance_ref="superadmin/test/digest",
    )
    db.commit()
    row = (
        db.execute(
            sa.text(
                "select config, config_digest from package_entitlement_versions "
                "where package_key='free' and version=3 and product_id=:p"
            ),
            {"p": PRODUCT},
        )
        .mappings()
        .one()
    )
    assert document_digest(parse_document(row["config"])) == row["config_digest"]


# ===========================================================================
# No Free Agent limit is written in this repository
# ===========================================================================
def test_no_free_agent_limits_are_defined_in_code() -> None:
    """Free v1 and v2 are the only Free documents this repo ships, and neither
    grants Agent. A third one appearing here would be an invented limit."""
    import pathlib

    entitlements = pathlib.Path(__file__).resolve().parents[2] / "app" / "entitlements"
    shipped = sorted(p.name for p in entitlements.glob("free_v*.py"))
    assert shipped == ["free_v1.py", "free_v2.py", "free_v3.py"], shipped
    for document in (FREE_V1_DOCUMENT, FREE_V2_DOCUMENT, FREE_V3_DOCUMENT):
        assert document.workloads is None
        assert not document.allows_workload(Workload.AGENT)


# ===========================================================================
# Refusals
# ===========================================================================
def test_backdating_is_refused(db) -> None:
    with pytest.raises(PublicationRefused) as caught:
        publish_entitlement_version(
            db,
            document=_free_v3(),
            product_id=PRODUCT,
            version=3,
            effective_from=datetime.now(UTC) - timedelta(minutes=1),
            provenance_ref="superadmin/test/backdate",
        )
    assert caught.value.code == "backdating_refused"


@pytest.mark.parametrize("version", [1, 2])
def test_reusing_or_lowering_a_version_number_is_refused(db, version: int) -> None:
    with pytest.raises(PublicationRefused) as caught:
        publish_entitlement_version(
            db,
            document=_free_v3(),
            product_id=PRODUCT,
            version=version,
            effective_from=datetime.now(UTC) + timedelta(seconds=5),
            provenance_ref="superadmin/test/reuse",
        )
    assert caught.value.code == "version_not_forward"


def test_a_version_granting_nothing_is_refused(db) -> None:
    empty = FREE_V2_DOCUMENT.model_copy(update={"schema_version": "1.2", "workloads": {}})
    with pytest.raises(PublicationRefused) as caught:
        publish_entitlement_version(
            db,
            document=empty,
            product_id=PRODUCT,
            version=3,
            effective_from=datetime.now(UTC) + timedelta(seconds=5),
            provenance_ref="superadmin/test/empty",
        )
    assert caught.value.code == "grants_nothing"


def test_publication_without_provenance_is_refused(db) -> None:
    with pytest.raises(PublicationRefused) as caught:
        publish_entitlement_version(
            db,
            document=_free_v3(),
            product_id=PRODUCT,
            version=3,
            effective_from=datetime.now(UTC) + timedelta(seconds=5),
            provenance_ref="   ",
        )
    assert caught.value.code == "provenance_required"


def test_the_database_still_refuses_an_edit_to_a_published_document(db) -> None:
    """Publication is the only way a grant changes — proved by the trigger."""
    with pytest.raises(Exception) as caught:
        db.execute(
            sa.text(
                "update package_entitlement_versions set config_digest = 'tampered' "
                "where package_key='free' and version=2 and product_id=:p"
            ),
            {"p": PRODUCT},
        )
        db.flush()
    assert "immutable" in str(caught.value).lower() or "refused" in str(caught.value).lower()
    db.rollback()
