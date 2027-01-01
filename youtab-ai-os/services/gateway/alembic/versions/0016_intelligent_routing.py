"""Phase 5.C — intelligent regional routing matrix.

Three new tables, all multi-tenant aware:

* ``country_channel_capabilities`` — per ``(country_code, channel,
  provider)`` capability row with 8 signals (delivery_reliability,
  avg_latency_seconds, cost_micros_usd, carrier_filtering,
  regulatory_notes, whatsapp_adoption_score, provider_health_score,
  is_self_managed). Seeded at migration time with sensible defaults
  for the regions in our roadmap: EU/NA, Africa, India, China, MEA.

* ``provider_health_events`` — append-only feed of success/failure
  outcomes that the router's feedback loop reads to decay or restore
  ``provider_health_score`` over time.

* ``tenant_channel_preferences`` — per ``(org_id, country_code,
  recipient_kind)`` override: pinned ``channel_chain``,
  ``forbidden_channels``, ``forbidden_providers``.

OWASP A04 (Insecure Design): the matrix is the single source of
truth for routing decisions; a tenant or operator override is
always audited via the existing auth_audit_log substrate.

Revision ID: 0016_intelligent_routing
Revises: 0015_email_verification
Create Date: 2026-05-13
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0016_intelligent_routing"
down_revision = "0015_email_verification"
branch_labels = None
depends_on = None


# ---------------------------------------------------------------------------
# Seed data — sensible defaults for the major regions in our roadmap.
# Tuples of:
#   (country_code, channel, provider, reliability, latency_s, cost_micros,
#    filtering, whatsapp_adoption, health, is_self_managed, regulatory_notes)
#
# Scores are 0.0–1.0. Cost is micro-USD per message. Latency is best-case
# observed seconds end-to-end. Operators tune via PATCH endpoints (5.C.1).
# ---------------------------------------------------------------------------
_SEED: list[tuple] = [
    # ----- North America -----
    ("US", "sms",       "twilio_verify",   0.97, 4.0, 7800, 0.10, 0.95, 0.95, False,
     "TCPA — recipient must opt in."),
    ("US", "email",     "smtp_smarthost",  0.96, 6.0,    0, 0.05, 0.95, 0.92, True,
     "CAN-SPAM — unsubscribe link not required for transactional OTP."),
    ("CA", "sms",       "twilio_verify",   0.96, 4.0, 7800, 0.10, 0.90, 0.95, False, ""),
    ("CA", "email",     "smtp_smarthost",  0.96, 6.0,    0, 0.05, 0.95, 0.92, True,  ""),
    # ----- European Union -----
    ("NL", "sms",       "twilio_verify",   0.97, 3.5, 4200, 0.08, 0.85, 0.97, False, ""),
    ("NL", "email",     "smtp_smarthost",  0.97, 5.0,    0, 0.05, 0.90, 0.95, True,  ""),
    ("DE", "sms",       "twilio_verify",   0.96, 3.5, 4500, 0.10, 0.85, 0.96, False, ""),
    ("DE", "email",     "smtp_smarthost",  0.97, 5.0,    0, 0.05, 0.90, 0.95, True,  ""),
    ("FR", "sms",       "twilio_verify",   0.96, 3.5, 4400, 0.10, 0.90, 0.96, False, ""),
    ("FR", "email",     "smtp_smarthost",  0.97, 5.0,    0, 0.05, 0.90, 0.95, True,  ""),
    ("IT", "sms",       "twilio_verify",   0.96, 3.5, 4400, 0.10, 0.95, 0.96, False, ""),
    ("IT", "email",     "smtp_smarthost",  0.97, 5.0,    0, 0.05, 0.92, 0.95, True,  ""),
    ("ES", "sms",       "twilio_verify",   0.96, 3.5, 4400, 0.10, 0.92, 0.96, False, ""),
    ("ES", "email",     "smtp_smarthost",  0.97, 5.0,    0, 0.05, 0.92, 0.95, True,  ""),
    # ----- Middle East — WhatsApp dominant; SMS unreliable for short-codes -----
    ("IR", "email",     "smtp_smarthost",  0.94, 7.0,    0, 0.05, 0.75, 0.90, True,
     "Sanctions environment; SMS via foreign carriers often blocked."),
    ("IR", "sms",       "twilio_verify",   0.40, 12.0, 25000, 0.55, 0.75, 0.50, False,
     "High carrier filtering; expect frequent failures."),
    ("AE", "sms",       "twilio_verify",   0.92, 4.0, 9000, 0.20, 0.85, 0.92, False, ""),
    ("AE", "email",     "smtp_smarthost",  0.96, 5.0,    0, 0.05, 0.85, 0.94, True,  ""),
    ("SA", "sms",       "twilio_verify",   0.85, 5.0, 15000, 0.30, 0.80, 0.85, False,
     "Whitelisted sender-ID required for outbound SMS."),
    ("SA", "email",     "smtp_smarthost",  0.95, 5.0,    0, 0.05, 0.85, 0.94, True,  ""),
    # ----- Africa -----
    ("NG", "sms",       "twilio_verify",   0.70, 8.0, 18000, 0.45, 0.60, 0.70, False,
     "Local DLT-equivalent registration helps deliverability."),
    ("NG", "email",     "smtp_smarthost",  0.93, 6.0,    0, 0.05, 0.65, 0.93, True,  ""),
    ("KE", "sms",       "twilio_verify",   0.75, 7.0, 16000, 0.40, 0.50, 0.75, False, ""),
    ("KE", "email",     "smtp_smarthost",  0.93, 6.0,    0, 0.05, 0.55, 0.93, True,  ""),
    ("ZA", "sms",       "twilio_verify",   0.85, 5.0, 12000, 0.25, 0.70, 0.88, False, ""),
    ("ZA", "email",     "smtp_smarthost",  0.95, 5.0,    0, 0.05, 0.70, 0.94, True,  ""),
    # ----- India -----
    ("IN", "sms",       "twilio_verify",   0.65, 8.0, 11000, 0.50, 0.95, 0.65, False,
     "DLT registration mandatory; non-registered SMS dropped silently."),
    ("IN", "email",     "smtp_smarthost",  0.93, 6.0,    0, 0.05, 0.95, 0.93, True,  ""),
    # ----- South-East Asia -----
    ("ID", "sms",       "twilio_verify",   0.78, 6.0, 13000, 0.30, 0.95, 0.78, False, ""),
    ("ID", "email",     "smtp_smarthost",  0.94, 6.0,    0, 0.05, 0.95, 0.93, True,  ""),
    ("PH", "sms",       "twilio_verify",   0.80, 5.5, 12000, 0.25, 0.90, 0.80, False, ""),
    ("PH", "email",     "smtp_smarthost",  0.94, 6.0,    0, 0.05, 0.90, 0.93, True,  ""),
    # ----- China — SMS via Aliyun (5.G); meanwhile email is the safer bet -----
    ("CN", "email",     "smtp_smarthost",  0.85, 9.0,    0, 0.20, 0.20, 0.85, True,
     "Email more reliable than SMS for non-CN-registered senders."),
    ("CN", "sms",       "twilio_verify",   0.35, 15.0, 30000, 0.60, 0.20, 0.40, False,
     "Foreign SMS unreliable; Phase 5.G integrates Aliyun for native delivery."),
    # ----- LATAM (sample) -----
    ("BR", "sms",       "twilio_verify",   0.88, 5.0, 9000, 0.20, 0.95, 0.90, False, ""),
    ("BR", "email",     "smtp_smarthost",  0.95, 5.5,    0, 0.05, 0.92, 0.94, True,  ""),
    ("MX", "sms",       "twilio_verify",   0.88, 5.0, 9500, 0.20, 0.85, 0.90, False, ""),
    ("MX", "email",     "smtp_smarthost",  0.95, 5.5,    0, 0.05, 0.85, 0.94, True,  ""),
    # ----- DEFAULT — used when country_code is unknown / unmapped -----
    ("__DEFAULT__", "email", "smtp_smarthost", 0.93, 6.0,    0, 0.05, 0.70, 0.92, True,
     "Generic fallback when country has no row."),
    ("__DEFAULT__", "sms",   "twilio_verify",  0.85, 5.0, 9000, 0.20, 0.80, 0.88, False,
     "Generic fallback when country has no row."),
]


def upgrade() -> None:
    # ------------------------------------------------------------------
    # country_channel_capabilities — the routing matrix itself.
    # ------------------------------------------------------------------
    op.create_table(
        "country_channel_capabilities",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("country_code", sa.String(length=16), nullable=False),
        # ISO 3166-1 alpha-2, OR the literal "__DEFAULT__" for fallback rows.
        sa.Column("channel", sa.String(length=32), nullable=False),
        # 'sms' | 'email' | 'whatsapp' | 'voice' — must match VerifyChannel.name
        sa.Column("provider", sa.String(length=64), nullable=False),
        # Concrete provider id, e.g. 'twilio_verify', 'smtp_smarthost'.
        sa.Column("delivery_reliability", sa.Float(), nullable=False, server_default="0.85"),
        sa.Column("avg_latency_seconds", sa.Float(), nullable=False, server_default="5.0"),
        sa.Column("cost_micros_usd", sa.Integer(), nullable=False, server_default="9000"),
        sa.Column("carrier_filtering", sa.Float(), nullable=False, server_default="0.10"),
        sa.Column("regulatory_notes", sa.Text(), nullable=True),
        sa.Column("whatsapp_adoption_score", sa.Float(), nullable=False, server_default="0.50"),
        sa.Column("provider_health_score", sa.Float(), nullable=False, server_default="0.90"),
        sa.Column(
            "is_self_managed",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "enabled",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("true"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_country_channel_capabilities_unique",
        "country_channel_capabilities",
        ["country_code", "channel", "provider"],
        unique=True,
    )
    op.create_index(
        "ix_country_channel_capabilities_country",
        "country_channel_capabilities",
        ["country_code"],
    )

    # ------------------------------------------------------------------
    # provider_health_events — append-only feedback stream.
    # ------------------------------------------------------------------
    op.create_table(
        "provider_health_events",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("provider", sa.String(length=64), nullable=False, index=True),
        sa.Column("channel", sa.String(length=32), nullable=False, index=True),
        sa.Column("country_code", sa.String(length=16), nullable=True, index=True),
        sa.Column("kind", sa.String(length=32), nullable=False),
        # 'success' | 'failure' | 'timeout' | 'auth_error' | 'rate_limited'
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("org_id", sa.String(), nullable=True, index=True),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_health_events_provider_country_time",
        "provider_health_events",
        ["provider", "country_code", "occurred_at"],
    )

    # ------------------------------------------------------------------
    # tenant_channel_preferences — per-tenant routing overrides.
    # ------------------------------------------------------------------
    op.create_table(
        "tenant_channel_preferences",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("org_id", sa.String(), nullable=False, index=True),
        sa.Column("country_code", sa.String(length=16), nullable=False),
        # 'phone_e164' | 'email' (mirrors VerifyChannel.recipient_kind)
        sa.Column("recipient_kind", sa.String(length=16), nullable=False),
        sa.Column("channel_chain", sa.JSON(), nullable=True),
        sa.Column("forbidden_channels", sa.JSON(), nullable=True),
        sa.Column("forbidden_providers", sa.JSON(), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_tenant_channel_preferences_unique",
        "tenant_channel_preferences",
        ["org_id", "country_code", "recipient_kind"],
        unique=True,
    )

    # ------------------------------------------------------------------
    # Seed the matrix with default capabilities. Operators tune later
    # via /v1/admin/verification/capabilities (Phase 5.C.1).
    # ------------------------------------------------------------------
    bind = op.get_bind()
    for row in _SEED:
        (cc, ch, prov, rel, lat, cost, filt, wa, health, self_mgmt, notes) = row
        bind.execute(
            sa.text(
                """
                INSERT INTO country_channel_capabilities
                    (country_code, channel, provider, delivery_reliability,
                     avg_latency_seconds, cost_micros_usd, carrier_filtering,
                     regulatory_notes, whatsapp_adoption_score,
                     provider_health_score, is_self_managed, enabled,
                     updated_at)
                VALUES (:cc, :ch, :prov, :rel, :lat, :cost, :filt, :notes,
                        :wa, :health, :self_mgmt, true, now())
                ON CONFLICT (country_code, channel, provider) DO NOTHING
                """
            ),
            {
                "cc": cc, "ch": ch, "prov": prov, "rel": rel, "lat": lat,
                "cost": cost, "filt": filt, "notes": notes or None, "wa": wa,
                "health": health, "self_mgmt": self_mgmt,
            },
        )


def downgrade() -> None:
    op.drop_index(
        "ix_tenant_channel_preferences_unique",
        table_name="tenant_channel_preferences",
    )
    op.drop_table("tenant_channel_preferences")

    op.drop_index(
        "ix_health_events_provider_country_time",
        table_name="provider_health_events",
    )
    op.drop_table("provider_health_events")

    op.drop_index(
        "ix_country_channel_capabilities_country",
        table_name="country_channel_capabilities",
    )
    op.drop_index(
        "ix_country_channel_capabilities_unique",
        table_name="country_channel_capabilities",
    )
    op.drop_table("country_channel_capabilities")
