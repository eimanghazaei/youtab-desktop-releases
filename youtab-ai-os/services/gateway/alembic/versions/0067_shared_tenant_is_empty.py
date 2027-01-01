"""The last row leaves the shared tenant, and it is a deletion.

After 0064, 0065 and 0066, one row remained: ``cognitive_layer_flags`` holding
``(_public, youtab_chat_enabled, enabled=true)``. It could not be moved, because
the platform tenant already has that flag and the table is keyed on
``(tenant_id, flag_name)``. It duplicates a setting that already exists.

Deleting is not something a migration should decide, so it was checked on
production first and authorized:

    users in _public            0
    active sessions in _public  0
    the flag row itself         1
    is that flag enabled        1

Nobody reads it. ``flags_for_tenant`` starts from ``{name: False}`` and
overrides from rows matching the tenant, so a missing row means the flag is
OFF — the deletion can only close a door, never open one. And with no account
and no session in ``_public``, there is no tenant left to close it for.

Two things this migration does not take on trust:

**The state, at its own moment.** What was true when the check was run is not
necessarily true when the migration runs. So it counts again and REFUSES if an
account or a session has appeared in the shared tenant. Better a failed deploy
than a customer whose Chat quietly switches off.

**The value it is about to destroy.** The downgrade has to restore ``enabled``,
and restoring the wrong value would make the rollback a behaviour change of its
own — a flag switched on that was off, or the reverse. So the upgrade asserts
the row it deletes is exactly the row this migration was written against, and
the downgrade's value is then not a guess.
"""

from __future__ import annotations

import logging

import sqlalchemy as sa
from alembic import op

revision = "0067_shared_tenant_is_empty"
down_revision = "0066_last_rows_to_platform"
branch_labels = None
depends_on = None

log = logging.getLogger("alembic.runtime.migration")

SHARED = "_public"
PLATFORM = "_platform"

#: The one row, as read from production on 2026-08-17. The upgrade refuses if
#: what it finds differs, so the downgrade below can restore it exactly.
FLAG_NAME = "youtab_chat_enabled"
FLAG_WAS_ENABLED = True


def _scalar(bind, sql: str, **params) -> int:
    return int(bind.execute(sa.text(sql), params).scalar() or 0)


def upgrade() -> None:
    bind = op.get_bind()

    # Re-checked here, not trusted from the moment it was verified by hand.
    accounts = _scalar(bind, "SELECT count(*) FROM users WHERE org_id = :t", t=SHARED)
    sessions = _scalar(bind, "SELECT count(*) FROM user_sessions WHERE org_id = :t", t=SHARED)
    if accounts or sessions:
        raise RuntimeError(
            f"refusing to delete the shared tenant's feature flag: {accounts} account(s) "
            f"and {sessions} session(s) are still in {SHARED!r}. Deleting it would switch "
            "their Chat off without telling them. Move them out first."
        )

    rows = bind.execute(
        sa.text(
            "SELECT flag_name, enabled FROM cognitive_layer_flags "
            "WHERE tenant_id = :shared ORDER BY flag_name"
        ),
        {"shared": SHARED},
    ).fetchall()

    if not rows:
        log.info("0067: nothing to delete; the shared tenant holds no flags")
        return

    for flag_name, enabled in rows:
        duplicate = _scalar(
            bind,
            "SELECT count(*) FROM cognitive_layer_flags "
            "WHERE tenant_id = :platform AND flag_name = :flag",
            platform=PLATFORM,
            flag=flag_name,
        )
        if not duplicate:
            # Not a duplicate, so not this migration's business: it is a
            # setting the platform does not have, and deleting it would lose
            # something. 0064 moves what can be moved; this only removes copies.
            log.warning(
                "0067: %s is in %r and NOT in %r — left alone, it is not a duplicate",
                flag_name,
                SHARED,
                PLATFORM,
            )
            continue

        if flag_name != FLAG_NAME or bool(enabled) is not FLAG_WAS_ENABLED:
            raise RuntimeError(
                f"refusing to delete {flag_name!r} (enabled={enabled!r}): this migration "
                f"was written against {FLAG_NAME!r} (enabled={FLAG_WAS_ENABLED!r}), and its "
                "downgrade restores that exact value. Re-check the row and update the "
                "migration rather than losing a value the rollback cannot put back."
            )

        bind.execute(
            sa.text(
                "DELETE FROM cognitive_layer_flags "
                "WHERE tenant_id = :shared AND flag_name = :flag"
            ),
            {"shared": SHARED, "flag": flag_name},
        )
        log.info(
            "0067: deleted (%s, %s, enabled=%s) — a duplicate of the platform's own row",
            SHARED,
            flag_name,
            enabled,
        )

    left = _scalar(
        bind,
        "SELECT count(*) FROM cognitive_layer_flags WHERE tenant_id = :t",
        t=SHARED,
    )
    log.info("0067: %r now holds %d feature flag(s)", SHARED, left)


def downgrade() -> None:
    """Put the row back with the value it had, not a plausible one.

    The upgrade refused unless the row matched ``FLAG_NAME`` and
    ``FLAG_WAS_ENABLED``, so this is a restoration rather than a guess.
    ``ON CONFLICT DO NOTHING`` because a re-run must not fail on a row that is
    already there.
    """
    op.get_bind().execute(
        sa.text(
            "INSERT INTO cognitive_layer_flags (tenant_id, flag_name, enabled) "
            "VALUES (:shared, :flag, :enabled) "
            "ON CONFLICT (tenant_id, flag_name) DO NOTHING"
        ),
        {"shared": SHARED, "flag": FLAG_NAME, "enabled": FLAG_WAS_ENABLED},
    )
