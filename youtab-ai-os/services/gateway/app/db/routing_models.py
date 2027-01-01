"""Phase 5.C — ORM models for intelligent regional routing.

Three tables (see ``alembic/versions/0016_intelligent_routing.py``):

* :class:`CountryChannelCapability` — the routing matrix proper.
* :class:`ProviderHealthEvent` — append-only feedback stream.
* :class:`TenantChannelPreference` — per-tenant overrides.

The router engine in :mod:`app.voice.verification.router` queries
these tables and returns an ordered list of channels to attempt.
"""
from __future__ import annotations

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    JSON,
    String,
    Text,
    func,
)

from app.db.database import Base


class CountryChannelCapability(Base):
    """Per ``(country_code, channel, provider)`` capability row.

    Eight signals feed the scoring formula in the router. Operators
    tune via PATCH endpoints (Phase 5.C.1); the health-feedback loop
    auto-updates ``provider_health_score`` based on observed outcomes.
    """

    __tablename__ = "country_channel_capabilities"

    id = Column(Integer, primary_key=True, autoincrement=True)
    country_code = Column(String(16), nullable=False)
    channel = Column(String(32), nullable=False)
    provider = Column(String(64), nullable=False)

    delivery_reliability = Column(Float, nullable=False, default=0.85)
    avg_latency_seconds = Column(Float, nullable=False, default=5.0)
    cost_micros_usd = Column(Integer, nullable=False, default=9000)
    carrier_filtering = Column(Float, nullable=False, default=0.10)
    regulatory_notes = Column(Text, nullable=True)
    whatsapp_adoption_score = Column(Float, nullable=False, default=0.50)
    provider_health_score = Column(Float, nullable=False, default=0.90)
    is_self_managed = Column(Boolean, nullable=False, default=False)
    enabled = Column(Boolean, nullable=False, default=True)

    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    __table_args__ = (
        Index(
            "ix_country_channel_capabilities_unique",
            "country_code", "channel", "provider",
            unique=True,
        ),
        Index("ix_country_channel_capabilities_country", "country_code"),
    )


class ProviderHealthEvent(Base):
    """Append-only feedback feed.

    Every verification attempt that hits a real channel writes one row
    here. The router's health update reads recent rows to compute a
    moving-average ``provider_health_score`` and to apply per-provider
    cooldown windows.
    """

    __tablename__ = "provider_health_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    provider = Column(String(64), nullable=False, index=True)
    channel = Column(String(32), nullable=False, index=True)
    country_code = Column(String(16), nullable=True, index=True)
    kind = Column(String(32), nullable=False)
    # 'success' | 'failure' | 'timeout' | 'auth_error' | 'rate_limited'
    latency_ms = Column(Integer, nullable=True)
    error_code = Column(String(64), nullable=True)
    org_id = Column(String, nullable=True, index=True)

    occurred_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        Index(
            "ix_health_events_provider_country_time",
            "provider", "country_code", "occurred_at",
        ),
    )


class TenantChannelPreference(Base):
    """Per ``(org_id, country_code, recipient_kind)`` routing override.

    Optional. When present, the router consults this row first:

    * ``channel_chain`` — explicit ordered list of channels to try.
      Bypasses scoring entirely.
    * ``forbidden_channels`` — channels never to use for this tenant.
    * ``forbidden_providers`` — concrete providers never to use.
    """

    __tablename__ = "tenant_channel_preferences"

    id = Column(Integer, primary_key=True, autoincrement=True)
    org_id = Column(String, nullable=False, index=True)
    country_code = Column(String(16), nullable=False)
    recipient_kind = Column(String(16), nullable=False)

    channel_chain = Column(JSON, nullable=True)
    forbidden_channels = Column(JSON, nullable=True)
    forbidden_providers = Column(JSON, nullable=True)
    notes = Column(Text, nullable=True)

    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    __table_args__ = (
        Index(
            "ix_tenant_channel_preferences_unique",
            "org_id", "country_code", "recipient_kind",
            unique=True,
        ),
    )
