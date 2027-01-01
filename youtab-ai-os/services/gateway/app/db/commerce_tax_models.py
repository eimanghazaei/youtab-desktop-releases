from app.db.database import Base
from sqlalchemy import CheckConstraint, Column, DateTime, Index, Integer, String, text


class CommerceTaxPolicyVersion(Base):
    __tablename__ = "commerce_tax_policy_versions"

    id = Column(String(64), primary_key=True)
    product_id = Column(String(64), nullable=False, index=True)
    version = Column(Integer, nullable=False)
    vat_basis_points = Column(Integer, nullable=False)
    effective_from = Column(DateTime(timezone=True), nullable=False)
    effective_until = Column(DateTime(timezone=True), nullable=True)
    status = Column(String(16), nullable=False, server_default="enabled")
    provenance_ref = Column(String(255), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        CheckConstraint("version > 0", name="ck_commerce_tax_version_positive"),
        CheckConstraint(
            "vat_basis_points >= 0 AND vat_basis_points <= 10000",
            name="ck_commerce_tax_vat_range",
        ),
        CheckConstraint("status IN ('enabled','retired')", name="ck_commerce_tax_status"),
        Index(
            "uq_commerce_tax_single_active",
            "product_id",
            unique=True,
            sqlite_where=text("effective_until IS NULL AND status = 'enabled'"),
            postgresql_where=text("effective_until IS NULL AND status = 'enabled'"),
        ),
        Index("uq_commerce_tax_product_version", "product_id", "version", unique=True),
    )
