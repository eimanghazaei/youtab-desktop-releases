"""Versioned package entitlement records.

One row is one published version of what one package allows, for one product.
Rows are append-only: a limit is corrected by publishing the next version, never
by editing a published one, because usage settled last week was settled under
last week's entitlements and that has to stay readable.

``config_digest`` is what makes immutability checkable rather than promised — a
row edited in place stops matching its own digest, and the resolver refuses it
rather than spending an account's allowance against a document nobody published.
"""

from app.db.database import Base
from sqlalchemy import (
    JSON,
    CheckConstraint,
    Column,
    DateTime,
    Index,
    Integer,
    String,
    UniqueConstraint,
    text,
)


class PackageEntitlementVersion(Base):
    """One immutable published entitlement document."""

    __tablename__ = "package_entitlement_versions"

    # No `index=True`. A primary key already has a unique index, so adding one
    # builds a second index over the same column for nothing — write cost and
    # disk with no read it can serve. The older models here carry
    # `primary_key=True, index=True` from before that was audited; the newest
    # (`app/youtab_chat/orm.py`, migration 0044) does not, and this follows it.
    id = Column(String(64), primary_key=True)

    #: Stable key for the package: "free", "pro", "business", "enterprise".
    #: Not the display name — a package may be renamed commercially without
    #: republishing what it allows.
    package_key = Column(String(32), nullable=False, index=True)
    product_id = Column(String(64), nullable=False, index=True)

    #: Monotonic per (product_id, package_key). Never reused.
    version = Column(Integer, nullable=False)

    #: Rolling-window policy is timestamp arithmetic, so every column here is
    #: timezone-aware and stored in UTC. A naive column would make an entitlement
    #: mean something different depending on the server's locale.
    effective_from = Column(DateTime(timezone=True), nullable=False)
    effective_until = Column(DateTime(timezone=True), nullable=True)

    #: "enabled" | "retired". Retiring is a state change on the row that stops
    #: it being selected; it never deletes the history.
    status = Column(String(16), nullable=False, server_default="enabled")

    #: The canonical entitlement document (see app.entitlements.contracts).
    config = Column(JSON, nullable=False)
    config_digest = Column(String(64), nullable=False)

    #: The pricing weights the document's cost arithmetic assumes, versioned
    #: separately so a price change cannot silently re-interpret an allowance.
    pricing_policy_version = Column(String(64), nullable=False)

    #: Where this version came from — an approval reference, never a credential.
    provenance_ref = Column(String(255), nullable=False)

    created_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        # A version number is published once per package and product.
        UniqueConstraint(
            "product_id", "package_key", "version", name="uq_package_entitlement_version"
        ),
        CheckConstraint("version > 0", name="ck_package_entitlement_version_positive"),
        CheckConstraint("status IN ('enabled', 'retired')", name="ck_package_entitlement_status"),
        # THE constraint that makes "no duplicate active versions" a database
        # fact rather than application discipline. Exactly one open-ended
        # enabled version may exist per package+product; publishing the next one
        # requires closing the current one in the same transaction.
        #
        # The resolver ALSO fails closed on a duplicate, because a constraint
        # that only exists in one of the two engines the project runs on is not
        # a control. Both are present on purpose: this stops the row being
        # written, the resolver stops a row that got in another way being spent.
        Index(
            "uq_package_entitlement_single_active",
            "product_id",
            "package_key",
            unique=True,
            sqlite_where=text("effective_until IS NULL AND status = 'enabled'"),
            postgresql_where=text("effective_until IS NULL AND status = 'enabled'"),
        ),
    )
