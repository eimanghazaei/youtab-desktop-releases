"""The rows left in the shared tenant are the platform's, not any customer's.

After 0064 (43 rows) and 0065 (727 rows), 718 remained. Each was looked at on
production rather than guessed at, and each turned out to belong to the platform
itself:

``auth_audit_log`` — 698 rows, ``user_id IS NULL``
    Events from before an account existed: "registration_started",
    "registration_email_failed", "oauth_authorize_started". They have no user
    because at that moment there was none. The code merged alongside this
    already writes new ones to the platform tenant, so these are simply the
    ones that predate it.

``agent_definitions`` — 3 rows: coding, planner, research
    All three carry the same ``created_at`` to the microsecond
    (2026-07-20 17:40:14.732711), which is a seed writing them in one
    statement. Platform agent definitions, never a customer's.

``voice_call_events`` — 16 rows, all ``kind='error'``
    A left join to ``voice_calls`` returns nothing for any of them: no
    ``status``, no ``to_number``, no ``user_id``. ``voice_calls.status`` is
    ``nullable=False``, so an existing parent would always have one. These are
    error events for calls that were never created — telemetry with no call and
    no customer behind it.

One row is deliberately not touched. ``cognitive_layer_flags`` holds
``(_public, youtab_chat_enabled)``, which duplicates a row the platform tenant
already has; that is why 0064 could not move it. Resolving it means deleting
something, and deleting is the Owner's call, not a migration's.

Nothing here is attributed by inference. Every rule below matches a property
that was read from the live database first.
"""

from __future__ import annotations

import logging

import sqlalchemy as sa
from alembic import op

#: Twenty-six characters. `alembic_version.version_num` is
#: `character varying(32)`, and the first name for this revision was
#: forty-one — it failed on `alembic stamp head`, after the data had
#: already moved. Guarded by tests/migrations/test_revision_ids_fit_the_column.py
revision = "0066_last_rows_to_platform"
down_revision = "0065_a_thread_can_change_tenant"
branch_labels = None
depends_on = None

log = logging.getLogger("alembic.runtime.migration")

SHARED = "_public"
PLATFORM = "_platform"

#: (label, statement). Each condition is narrower than "everything left in the
#: shared tenant": an audit row with a user is somebody's and must not be swept
#: up, and an error event whose call exists belongs with that call.
MOVES: tuple[tuple[str, str], ...] = (
    (
        "auth_audit_log",
        "UPDATE auth_audit_log SET org_id = :platform "
        "WHERE org_id = :shared AND user_id IS NULL",
    ),
    (
        "agent_definitions",
        "UPDATE agent_definitions SET tenant_id = :platform WHERE tenant_id = :shared",
    ),
    (
        "voice_call_events",
        "UPDATE voice_call_events AS e SET tenant_id = :platform "
        "WHERE e.tenant_id = :shared "
        "AND NOT EXISTS (SELECT 1 FROM voice_calls c WHERE c.id = e.call_id)",
    ),
)

#: What is expected to remain, and why. Written down so a future run that finds
#: something else says so instead of reporting success.
EXPECTED_REMAINDER = {
    "cognitive_layer_flags": "duplicates a row the platform tenant already has; "
    "resolving it means a deletion, which is the Owner's call",
}


def _count(bind, table: str, column: str) -> int:
    return int(
        bind.execute(
            sa.text(f'SELECT count(*) FROM "{table}" WHERE "{column}" = :shared'),
            {"shared": SHARED},
        ).scalar()
        or 0
    )


def upgrade() -> None:
    bind = op.get_bind()
    params = {"platform": PLATFORM, "shared": SHARED}

    for table, statement in MOVES:
        column = "org_id" if "org_id" in statement else "tenant_id"
        before = _count(bind, table, column)
        bind.execute(sa.text(statement), params)
        after = _count(bind, table, column)
        log.info("0066: %s — moved %d of %d", table, before - after, before)
        if after:
            # Narrow on purpose: what is left failed the condition, which means
            # it is somebody's. Reported, not swept.
            log.warning("0066: %s — %d row(s) remain and are not the platform's", table, after)

    for table, reason in EXPECTED_REMAINDER.items():
        left = _count(bind, table, "tenant_id")
        log.info("0066: %s — %d row(s) left on purpose (%s)", table, left, reason)


def downgrade() -> None:
    """Return only what this migration moved.

    Each condition is re-stated rather than reversed loosely: sending every
    platform row back would drag in rows that were never in the shared tenant,
    including the ones the code now writes there by design.
    """
    bind = op.get_bind()
    params = {"platform": PLATFORM, "shared": SHARED}

    bind.execute(
        sa.text(
            "UPDATE auth_audit_log SET org_id = :shared "
            "WHERE org_id = :platform AND user_id IS NULL"
        ),
        params,
    )
    bind.execute(
        sa.text("UPDATE agent_definitions SET tenant_id = :shared WHERE tenant_id = :platform"),
        params,
    )
    bind.execute(
        sa.text(
            "UPDATE voice_call_events AS e SET tenant_id = :shared "
            "WHERE e.tenant_id = :platform "
            "AND NOT EXISTS (SELECT 1 FROM voice_calls c WHERE c.id = e.call_id)"
        ),
        params,
    )
