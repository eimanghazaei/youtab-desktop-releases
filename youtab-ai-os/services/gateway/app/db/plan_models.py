from app.db.database import Base
from sqlalchemy import JSON, Boolean, Column, DateTime, Integer, Numeric, String


class Product(Base):
    __tablename__ = "products"

    id = Column(String, primary_key=True, index=True)
    name = Column(String, nullable=False, unique=True)
    active = Column(Boolean, default=True)


class Plan(Base):
    __tablename__ = "plans"

    id = Column(String, primary_key=True, index=True)
    product_id = Column(String, nullable=False, index=True)
    name = Column(String, nullable=False)

    # No implicit free price: catalogue rows must be seeded or priced by the
    # Owner explicitly. Billing also refuses a null value fail-closed.
    price_monthly = Column(Numeric(10, 2), nullable=True)
    # Migration 0041 — Owner-tier pricing surface. Nullable so existing
    # rows (populated before this migration) don't need a data fix; the
    # UI treats null as "annual billing not offered for this plan".
    price_annual = Column(Numeric(10, 2), nullable=True)

    # DEPRECATED (2026-08): the daily request limit now comes from the versioned
    # entitlement's Compute Unit allowance (governance reserve/settle), not from
    # this legacy request counter. Kept for schema compatibility only; it is no
    # longer read for enforcement anywhere.
    max_requests_per_day = Column(Integer, default=100)
    max_agents = Column(Integer, default=1)
    max_api_keys = Column(Integer, default=1)
    max_storage_mb = Column(Integer, default=100)

    rag_enabled = Column(Boolean, default=False)
    agents_enabled = Column(Boolean, default=False)
    audit_logs_enabled = Column(Boolean, default=False)
    admin_dashboard_enabled = Column(Boolean, default=False)
    custom_model_enabled = Column(Boolean, default=False)

    active = Column(Boolean, default=True)

    # Migration 0041 — audit continuity fields. Same "no FK" rule the
    # kill switch model uses so a super_admin row deletion never
    # cascades into these values.
    last_price_change_at = Column(DateTime(timezone=True), nullable=True)
    last_price_change_by = Column(String(255), nullable=True)

    # Migration 0042 — public /price page display fields. Every field
    # here is optional so existing rows keep rendering; the frontend
    # treats null as "fall back to a sensible default" (e.g. use
    # ``name`` when ``display_name`` is null, render "Custom" when
    # both price fields are null).
    original_price_monthly = Column(Numeric(10, 2), nullable=True)
    original_price_annual = Column(Numeric(10, 2), nullable=True)
    display_name = Column(String(64), nullable=True)
    features = Column(JSON, nullable=True)
    cta_label = Column(String(64), nullable=True)
    cta_link = Column(String(255), nullable=True)
    period_label = Column(String(32), nullable=True)
    display_order = Column(Integer, nullable=True)
    highlighted = Column(Boolean, nullable=False, server_default="false", default=False)
