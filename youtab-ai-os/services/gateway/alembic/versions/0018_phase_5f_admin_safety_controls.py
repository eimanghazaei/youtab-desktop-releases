"""Phase 5.F — admin safety controls (no-op data, column comments only).

The columns ``production_safety_strict`` and ``jurisdiction_override``
on ``voice_preferences`` were added by Phase 4.7 (migration
0011_consent_policies). Phase 5.F formalises their semantics and
introduces the admin API + audit trail around them — no new columns,
no data migration.

This migration exists only to:

1. Keep the alembic revision history monotonic with the
   one-phase-per-migration convention from Operating Principle 6.1.
2. Attach updated COMMENT ON COLUMN descriptions so a future
   psql ``\\d+ voice_preferences`` reveals the 5.F audit trail and
   admin-API constraints.

See ``docs/progress/PHASE_05_F_DESIGN.md`` §9 for the full rationale
and the explicitly-deferred items (CHECK constraint, denormalised
``jurisdiction_override_reason`` column).

**Quoting note (locked 2026-05-13):** the comment strings below contain
inner single quotes (e.g. ``kind='safety_controls_changed'``). Each
embedded ``'`` is doubled to ``''`` per the SQL standard before
interpolation; we do NOT use dollar-quoting to keep the migration
portable across DBs that follow the standard. An earlier version
failed on the production VPS with
``psycopg2.errors.SyntaxError: syntax error at or near
"safety_controls_changed"`` because the inner quotes were not
escaped. py_compile + ruff cannot catch this class of bug — only
running the migration against a real Postgres can. This is the
canonical example for why Operating Principle 6.1 preflight matters
(though even preflight runs AFTER alembic upgrade, so a migration
defect like this still surfaces at deploy time; the design lesson
shipped into 5.G+ will be to run the migration against a sandbox DB
in CI before pushing).

Revision ID: 0018_phase_5f_admin_safety_controls
Revises: 0017_mfa_and_password_reset
Create Date: 2026-05-13
"""
from __future__ import annotations

from alembic import op

revision = "0018_phase_5f_admin_safety_controls"
down_revision = "0017_mfa_and_password_reset"
branch_labels = None
depends_on = None


_STRICT_COMMENT = (
    "Phase 5.F: super_admin-only flag. Mutations only via "
    "PATCH /v1/admin/tenants/{org_id}/safety-controls. Audit trail in "
    "auth_audit_log with kind='safety_controls_changed'. See "
    "docs/progress/PHASE_05_F_DESIGN.md S5 for the full enforcement list."
)

_OVERRIDE_COMMENT = (
    "Phase 5.F: super_admin-only ISO-2 country code. Validated against "
    "app.voice.jurisdictions._REGIME_BY_COUNTRY at write time. "
    "Justification recorded in auth_audit_log."
)


def _pg_escape(text: str) -> str:
    """Escape single quotes for safe interpolation into a SQL string literal.

    SQL-standard rule: a single quote inside a quoted string is escaped
    by doubling it. ``O'Brien`` becomes ``O''Brien``. Postgres, MySQL,
    SQLite, Oracle, MSSQL all accept this. We avoid dollar-quoting to
    keep the migration portable.
    """
    return text.replace("'", "''")


def upgrade() -> None:
    op.execute(
        f"COMMENT ON COLUMN voice_preferences.production_safety_strict "
        f"IS '{_pg_escape(_STRICT_COMMENT)}'"
    )
    op.execute(
        f"COMMENT ON COLUMN voice_preferences.jurisdiction_override "
        f"IS '{_pg_escape(_OVERRIDE_COMMENT)}'"
    )


def downgrade() -> None:
    op.execute(
        "COMMENT ON COLUMN voice_preferences.production_safety_strict IS NULL"
    )
    op.execute(
        "COMMENT ON COLUMN voice_preferences.jurisdiction_override IS NULL"
    )
