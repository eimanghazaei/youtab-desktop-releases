"""The commercial catalogue: package inventory, and immutable published versions.

Two tables, and the split is the same one the entitlement subsystem makes.

``commercial_packages`` is the INVENTORY: the stable set of package keys this
product sells. It changes rarely, it is never deleted from, and it exists so
that "Team is a package" is a fact independent of whether Team currently has a
published price. Deleting a package key would orphan every historical purchase
that named it, so the table has an ``inactive`` status and no delete path.

``commercial_package_versions`` is the PUBLICATION HISTORY: one immutable row
per published commercial offering. A price change is a new row; the previous
row keeps its price, its digest and its audit trail, because a purchase made
under it must stay explainable after the price moves.

Why not columns on ``plans``
----------------------------
``plans`` is the pre-existing commercial surface and it is deliberately left
untouched — every row, every column, every value. But it cannot carry this: it
has one mutable price per plan, no version history, no digest, no currency, no
channel, no schedule, and no link to an entitlement version. Adding those as
columns would give the current price a place to live and the previous one
nowhere. The legacy row is preserved and referenced as provenance
(``legacy_plan_id``) rather than migrated away or edited in place.
"""

from app.db.database import Base
from sqlalchemy import (
    JSON,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)


class CommercialPackage(Base):
    """One stable package key this product sells. Never deleted."""

    __tablename__ = "commercial_packages"

    id = Column(String(64), primary_key=True)

    product_id = Column(String(64), nullable=False, index=True)
    #: "free", "pro", "team", "business", "enterprise". The same vocabulary the
    #: entitlement versions use, so a commercial version and the entitlement it
    #: grants can be checked against each other rather than merely associated.
    package_key = Column(String(32), nullable=False, index=True)

    #: "active" | "inactive". Inactive removes a package from new publication
    #: and from the storefront; it revokes nothing already purchased, and it
    #: never deletes the key. A renamed or removed key would strand historical
    #: purchases that reference it.
    status = Column(String(16), nullable=False, server_default="active")

    #: The pre-existing ``plans`` row this package corresponds to, where one
    #: exists. Provenance only — there is no foreign key and no join on any read
    #: path, because ``plans`` lives in a different product namespace
    #: ("youtab_ai_os") from the entitlement catalogue ("youtab") and merging
    #: the two namespaces would be a data migration this is deliberately not.
    legacy_plan_id = Column(String(64), nullable=True)

    #: Whether this package's purchase is seat-based (Team). Recorded on the
    #: inventory rather than derived from a name, so "Team is seat-based" never
    #: depends on a string comparison somewhere.
    seat_based = Column(String(8), nullable=False, server_default="false")

    provenance_ref = Column(String(255), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)
    created_by = Column(String(64), nullable=True)

    __table_args__ = (
        UniqueConstraint("product_id", "package_key", name="uq_commercial_package"),
        CheckConstraint("status IN ('active','inactive')", name="ck_commercial_package_status"),
        CheckConstraint("seat_based IN ('true','false')", name="ck_commercial_package_seat_based"),
    )


class CommercialPackageVersion(Base):
    """One immutable published commercial offering.

    ``config_digest`` is what makes immutability checkable rather than
    promised. A row edited in place stops matching its own digest and is
    refused by the catalogue — the same control, and the same reasoning, as
    ``package_entitlement_versions.config_digest``.
    """

    __tablename__ = "commercial_package_versions"

    id = Column(String(64), primary_key=True)

    product_id = Column(String(64), nullable=False, index=True)
    package_key = Column(String(32), nullable=False, index=True)

    #: Monotonic per (product_id, package_key). Never reused, never renumbered.
    version = Column(Integer, nullable=False)

    #: Human-stable commercial price reference, e.g. "pro-2026-08.v1". Distinct
    #: from ``version`` (a counter) and from the INTERNAL usage-pricing policy
    #: version (a different authority entirely).
    price_version = Column(String(64), nullable=False, index=True)

    #: The exact entitlement version a purchase of this offering grants.
    entitlement_version_id = Column(String(64), nullable=False, index=True)

    effective_from = Column(DateTime(timezone=True), nullable=False)
    effective_until = Column(DateTime(timezone=True), nullable=True)
    status = Column(String(16), nullable=False, server_default="enabled")

    config = Column(JSON, nullable=False)
    config_digest = Column(String(64), nullable=False)

    #: WHO published it and WHY. Both required: an audit trail that records a
    #: change without an actor answers the wrong half of every question asked
    #: of it afterwards.
    published_by = Column(String(64), nullable=False)
    publish_reason = Column(Text, nullable=False)
    provenance_ref = Column(String(255), nullable=False)

    created_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        # A commercial version may only exist for a package in the inventory.
        ForeignKeyConstraint(
            ["product_id", "package_key"],
            ["commercial_packages.product_id", "commercial_packages.package_key"],
            name="fk_commercial_version_package",
        ),
        UniqueConstraint(
            "product_id", "package_key", "version", name="uq_commercial_package_version"
        ),
        UniqueConstraint(
            "product_id", "package_key", "price_version", name="uq_commercial_price_version"
        ),
        UniqueConstraint("id", "config_digest", name="uq_commercial_version_id_digest"),
        CheckConstraint("version > 0", name="ck_commercial_version_positive"),
        CheckConstraint("status IN ('enabled','retired')", name="ck_commercial_version_status"),
        CheckConstraint(
            "effective_until IS NULL OR effective_until > effective_from",
            name="ck_commercial_version_window",
        ),
        # THE control that makes "one price at a time" a database fact rather
        # than application discipline: exactly one open-ended enabled version
        # per package and product. Publishing the next one requires closing the
        # current one in the same transaction, so a storefront can never see two
        # prices and pick.
        Index(
            "uq_commercial_version_single_active",
            "product_id",
            "package_key",
            unique=True,
            sqlite_where=text("effective_until IS NULL AND status = 'enabled'"),
            postgresql_where=text("effective_until IS NULL AND status = 'enabled'"),
        ),
        # The storefront read: every in-force version for one product.
        Index("ix_commercial_version_storefront", "product_id", "effective_from"),
    )
