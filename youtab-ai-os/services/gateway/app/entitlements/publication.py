"""Publish a new entitlement version. The only way a package's grant changes.

Why this exists
---------------
Free v2 grants Chat and no Agent. Making Free include Agent means publishing a
NEW Free version that declares both — not editing v2, and not shipping a third
document in this repository. The limits belong to the Owner and reach the
database through Superadmin; this module is the governed path they travel, and
it invents nothing: every value comes from the caller's document.

What supersession means here
----------------------------
The previous version is CLOSED, never rewritten. Closing sets one field —
``effective_until`` — which the ``governed_version_immutable`` trigger permits
exactly once and never reopens. ``config`` and ``config_digest`` are frozen by
that same trigger, so a superseded version keeps explaining, byte for byte,
what an account was entitled to while it was in force. Free v1 and Free v2 come
out of this untouched, and their digests still recompute.

The close instant is the new version's ``effective_from``. Not "now", and not a
value the caller picks separately: a gap would leave an account with no active
version and every request would fail closed, while an overlap would make two
versions active at once — which the resolver refuses outright, so it would take
governance down for that package rather than pick one.

What it refuses
---------------
Backdating (an account's past entitlement is settled history), reusing or
lowering a version number, a document for a different package, a document that
declares ``workloads`` and grants none, and any attempt to publish while the
package already has a version in force at the requested instant that this call
would not be closing.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime

from app.db.entitlement_models import PackageEntitlementVersion
from sqlalchemy import select
from sqlalchemy.orm import Session

from .contracts import EntitlementDocument, canonical_document_bytes, document_digest

log = logging.getLogger(__name__)


class PublicationRefused(RuntimeError):  # noqa: N818 - reads as its refusal
    """A publication was refused. Carries no credential and no other tenant."""

    def __init__(self, code: str, detail: str, **context: object) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.context = context


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def active_version(
    db: Session, *, package_key: str, product_id: str, now: datetime
) -> PackageEntitlementVersion | None:
    """The one enabled version in force at ``now``, or ``None``.

    Deliberately the same shape as the resolver's own lookup: publication must
    agree with resolution about what "currently active" means, or it would close
    a version the resolver is not using.
    """
    rows = (
        db.execute(
            select(PackageEntitlementVersion).where(
                PackageEntitlementVersion.package_key == package_key,
                PackageEntitlementVersion.product_id == product_id,
                PackageEntitlementVersion.status == "enabled",
            )
        )
        .scalars()
        .all()
    )
    in_force = [
        row
        for row in rows
        if _as_utc(row.effective_from) <= now
        and (row.effective_until is None or _as_utc(row.effective_until) > now)
    ]
    if len(in_force) > 1:
        raise PublicationRefused(
            "multiple_active_versions",
            f"package {package_key!r} already has {len(in_force)} versions in force",
            package_key=package_key,
            count=len(in_force),
        )
    return in_force[0] if in_force else None


def publish_entitlement_version(
    db: Session,
    *,
    document: EntitlementDocument,
    product_id: str,
    version: int,
    effective_from: datetime,
    provenance_ref: str,
    now: datetime | None = None,
) -> str:
    """Publish ``document`` as the next version of its package. Returns its id.

    The caller supplies the document. Nothing here fills in a limit, a profile,
    a window or a budget — a published version says exactly what Superadmin
    published and no more.
    """
    now = _as_utc(now or datetime.now(UTC))
    effective_from = _as_utc(effective_from)
    package_key = document.package_key

    if not provenance_ref.strip():
        raise PublicationRefused(
            "provenance_required",
            "a published version must record who authorized it",
        )
    if effective_from < now:
        raise PublicationRefused(
            "backdating_refused",
            "a version cannot take effect in the past; entitlement history is settled",
            effective_from=effective_from.isoformat(),
            now=now.isoformat(),
        )
    if document.workloads is not None and not document.workloads:
        raise PublicationRefused(
            "grants_nothing",
            "the document declares workloads and grants none; absence is a refusal, "
            "so this version would entitle nobody to anything",
            package_key=package_key,
        )

    highest = db.execute(
        select(PackageEntitlementVersion.version)
        .where(
            PackageEntitlementVersion.package_key == package_key,
            PackageEntitlementVersion.product_id == product_id,
        )
        .order_by(PackageEntitlementVersion.version.desc())
        .limit(1)
    ).scalar_one_or_none()
    if highest is not None and version <= highest:
        raise PublicationRefused(
            "version_not_forward",
            f"version {version} does not follow {highest}; versions only move forward",
            package_key=package_key,
            requested=version,
            highest=highest,
        )

    # The version this one supersedes, decided at the instant it takes effect —
    # not at "now" — so the close and the open are the same instant.
    superseded = active_version(
        db, package_key=package_key, product_id=product_id, now=effective_from
    )

    if superseded is not None:
        if superseded.effective_until is not None:
            raise PublicationRefused(
                "already_closed",
                "the version in force is already closed; publishing would leave a gap",
                package_key=package_key,
            )
        # Closed BEFORE the successor is inserted, and flushed, because
        # `uq_package_entitlement_single_active` permits exactly one open version
        # per (product, package). Relying on the ORM to order the UPDATE ahead of
        # the INSERT would make correctness a property of flush ordering.
        # ONE field moves. config and config_digest are frozen by the database
        # trigger, so this cannot become an edit even by accident.
        superseded.effective_until = effective_from
        db.flush()

    row = PackageEntitlementVersion(
        id=f"pev_{uuid.uuid4().hex}",
        package_key=package_key,
        product_id=product_id,
        version=version,
        effective_from=effective_from,
        effective_until=None,
        status="enabled",
        config=document.model_dump(mode="json"),
        config_digest=document_digest(document),
        pricing_policy_version=document.pricing_policy_version or "",
        provenance_ref=provenance_ref,
        created_at=now,
    )
    db.add(row)
    db.flush()
    log.info(
        "entitlement published package=%s version=%s supersedes=%s digest=%s",
        package_key,
        version,
        superseded.version if superseded else None,
        row.config_digest[:12],
    )
    return row.id


def canonical_bytes_of(document: EntitlementDocument) -> bytes:
    """Re-exported so a publisher can show what it is about to store."""
    return canonical_document_bytes(document)


__all__ = [
    "PublicationRefused",
    "active_version",
    "canonical_bytes_of",
    "publish_entitlement_version",
]
