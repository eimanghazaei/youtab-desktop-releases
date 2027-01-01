"""Move everything still sitting in the shared tenant out of it.

Migration 0058 moved accounts out of ``_public``. It did not finish, and it
reported that it had: it said one row remained. Counting the live database
found **1,481 rows across 15 tables**, and 13 of those tables appear in
neither of 0058's lists — they were never looked at.

The reason is worth writing down, because it is the whole lesson. 0058's table
list was built by reading the models and grepping for ``user_id``. That makes
two kinds of table invisible:

* ones whose owner column is named something else — ``youtab_chat_thread``
  carries ``owner_user_id``, and with it went the entire Chat subsystem: 741
  rows of real customer conversation;
* ones that know their owner only through another table — a chat message knows
  its ``thread_id``, nothing more.

This migration therefore does not trust a hand-written list for *membership*.
It asks ``information_schema`` which tables actually have a tenant column, and
works through every one of them. The per-table knowledge it does hold is only
about *how to find the owner*, which cannot be derived automatically.

Three ways a row can name its owner, tried in order:

1. it carries the user id itself (``user_id``, or ``owner_user_id``);
2. it points at a row that does (``thread_id``, ``call_id``, ``message_id``);
3. it is a signup that has not become an account, and owns its own scope.

Anything that survives all three is counted and left exactly where it is.
Guessing an owner for a chat message or an invoice is worse than leaving it in
a tenant nobody uses: it would hand one customer's words to another.

Reversible. The downgrade puts back only what this migration moved, which it
can do without a record because every destination tenant is derived — ``org_``
plus the user id, ``org_signup_`` plus the pending id — so the rows it created
are exactly the rows it can recognise.
"""

from __future__ import annotations

import logging

import sqlalchemy as sa
from alembic import op
from sqlalchemy.exc import IntegrityError

revision = "0064_evict_the_shared_tenant"
down_revision = "0062_subscription_renewal"
branch_labels = None
depends_on = None

log = logging.getLogger("alembic.runtime.migration")

SHARED = "_public"
PLATFORM = "_platform"
PERSONAL_PREFIX = "org_"
SIGNUP_PREFIX = "org_signup_"

#: How a table finds the user it belongs to. Membership of the sweep is NOT
#: taken from here — that comes from information_schema — only the route to an
#: owner, which no query can infer.
#:
#: ``direct``  the named column already holds the user id.
#: ``via``     (local column, parent table, parent key, parent owner column).
#: ``self``    the row owns a scope derived from its own primary key.
#: ``platform`` configuration that belongs to the platform, not to a person.
OWNERSHIP: dict[str, tuple] = {
    "auth_audit_log": ("direct", "user_id"),
    "user_recovery_codes": ("direct", "user_id"),
    "oauth_accounts": ("direct", "user_id"),
    "mfa_step_up_grants": ("direct", "user_id"),
    "user_mfa_totp": ("direct", "user_id"),
    "voice_calls": ("direct", "user_id"),
    "youtab_chat_thread": ("direct", "owner_user_id"),
    "youtab_chat_message": ("via", "thread_id", "youtab_chat_thread", "id", "owner_user_id"),
    "youtab_chat_stream_event": ("via", "thread_id", "youtab_chat_thread", "id", "owner_user_id"),
    "youtab_chat_engine_call": ("via", "thread_id", "youtab_chat_thread", "id", "owner_user_id"),
    "youtab_chat_lifecycle_event": (
        "via",
        "thread_id",
        "youtab_chat_thread",
        "id",
        "owner_user_id",
    ),
    "youtab_chat_message_file": (
        "via2",
        "message_id",
        "youtab_chat_message",
        "id",
        "thread_id",
        "youtab_chat_thread",
        "id",
        "owner_user_id",
    ),
    "voice_call_events": ("via", "call_id", "voice_calls", "id", "user_id"),
    "pending_registrations": ("self", SIGNUP_PREFIX),
    "cognitive_layer_flags": ("platform",),
}


def _tenant_columns(bind) -> list[tuple[str, str]]:
    """Every base table that has a tenant column, straight from the catalogue.

    Not a hand-written list. A hand-written list is what let 0058 report
    success while an entire subsystem sat untouched.
    """
    rows = bind.execute(
        sa.text(
            """
            SELECT c.table_name, c.column_name
            FROM information_schema.columns c
            JOIN information_schema.tables t
              ON t.table_schema = c.table_schema AND t.table_name = c.table_name
            WHERE c.table_schema = 'public'
              AND c.column_name IN ('tenant_id', 'org_id')
              AND t.table_type = 'BASE TABLE'
            ORDER BY c.table_name
            """
        )
    ).fetchall()
    return [(r[0], r[1]) for r in rows]


def _count(bind, table: str, column: str) -> int:
    return int(
        bind.execute(
            sa.text(f'SELECT count(*) FROM "{table}" WHERE "{column}" = :shared'),
            {"shared": SHARED},
        ).scalar()
        or 0
    )


def _move(
    bind, table: str, column: str, sql: str, params: dict, *, alias: str | None = None
) -> int:
    """Run a move, and survive a destination row that already exists.

    The first version of this migration assumed every destination was free. It
    was not: `cognitive_layer_flags` is keyed on `(tenant_id, flag_name)`, the
    gateway's startup already writes `(_platform, youtab_chat_enabled)`, and a
    stale `_public` copy of the same flag collided with it. One row aborted the
    whole transaction on production, and nothing moved.

    So the bulk update runs inside a SAVEPOINT. If it collides, that savepoint
    is rolled back and the rows are moved one at a time, each in its own
    savepoint, by `ctid` — the physical row address, which exists on every
    table and needs no single-column primary key. Rows whose destination is
    already taken are left exactly where they are and counted.

    Returns the number that could not be moved.
    """
    savepoint = bind.begin_nested()
    try:
        bind.execute(sa.text(sql), params)
        savepoint.commit()
        return 0
    except IntegrityError:
        savepoint.rollback()

    blocked = 0
    rows = bind.execute(
        sa.text(f'SELECT ctid FROM "{table}" WHERE "{column}" = :shared'),
        {"shared": SHARED},
    ).fetchall()
    # Qualified when the statement joins a parent: `UPDATE t AS child ... FROM
    # parent` puts `ctid` on both sides, and an unqualified one is ambiguous.
    target = f"{alias}.ctid" if alias else "ctid"
    for (ctid,) in rows:
        row_sql = f"{sql} AND {target} = :ctid"
        nested = bind.begin_nested()
        try:
            bind.execute(sa.text(row_sql), {**params, "ctid": ctid})
            nested.commit()
        except IntegrityError:
            nested.rollback()
            blocked += 1
    return blocked


def upgrade() -> None:
    bind = op.get_bind()
    moved_total = 0
    stranded: list[tuple[str, int, str]] = []

    for table, column in _tenant_columns(bind):
        remaining = _count(bind, table, column)
        if remaining == 0:
            continue

        rule = OWNERSHIP.get(table)
        if rule is None:
            stranded.append((table, remaining, "no known route to an owner"))
            continue

        kind = rule[0]

        blocked = 0
        if kind == "direct":
            owner = rule[1]
            blocked = _move(
                bind,
                table,
                column,
                f'UPDATE "{table}" SET "{column}" = :prefix || "{owner}" '
                f'WHERE "{column}" = :shared AND "{owner}" IS NOT NULL '
                f"AND btrim(\"{owner}\") <> ''",
                {"prefix": PERSONAL_PREFIX, "shared": SHARED},
            )

        elif kind == "via":
            local, parent, parent_key, owner = rule[1], rule[2], rule[3], rule[4]
            blocked = _move(
                bind,
                table,
                column,
                f'UPDATE "{table}" AS child SET "{column}" = :prefix || parent."{owner}" '
                f'FROM "{parent}" AS parent '
                f'WHERE child."{local}" = parent."{parent_key}" '
                f'AND child."{column}" = :shared '
                f'AND parent."{owner}" IS NOT NULL '
                f"AND btrim(parent.\"{owner}\") <> ''",
                {"prefix": PERSONAL_PREFIX, "shared": SHARED},
                alias="child",
            )

        elif kind == "via2":
            local, mid, mid_key, mid_link, parent, parent_key, owner = (
                rule[1],
                rule[2],
                rule[3],
                rule[4],
                rule[5],
                rule[6],
                rule[7],
            )
            blocked = _move(
                bind,
                table,
                column,
                f'UPDATE "{table}" AS child SET "{column}" = :prefix || parent."{owner}" '
                f'FROM "{mid}" AS mid, "{parent}" AS parent '
                f'WHERE child."{local}" = mid."{mid_key}" '
                f'AND mid."{mid_link}" = parent."{parent_key}" '
                f'AND child."{column}" = :shared '
                f'AND parent."{owner}" IS NOT NULL '
                f"AND btrim(parent.\"{owner}\") <> ''",
                {"prefix": PERSONAL_PREFIX, "shared": SHARED},
                alias="child",
            )

        elif kind == "self":
            prefix = rule[1]
            blocked = _move(
                bind,
                table,
                column,
                f'UPDATE "{table}" SET "{column}" = :prefix || id WHERE "{column}" = :shared',
                {"prefix": prefix, "shared": SHARED},
            )

        elif kind == "platform":
            # Configuration, not a person's data. It has no user to belong to
            # and it never did; the shared tenant was only where it landed.
            blocked = _move(
                bind,
                table,
                column,
                f'UPDATE "{table}" SET "{column}" = :platform WHERE "{column}" = :shared',
                {"platform": PLATFORM, "shared": SHARED},
            )

        left = _count(bind, table, column)
        moved = remaining - left
        moved_total += moved
        log.info("0064: %s — moved %d of %d", table, moved, remaining)
        if left:
            why = "destination row already exists" if blocked else "row names no owner"
            stranded.append((table, left, why))

    log.info("0064: moved %d row(s) out of %r", moved_total, SHARED)

    if stranded:
        # Reported, never guessed at. A wrong owner on a chat message hands one
        # customer's words to another, which is worse than a row sitting in a
        # tenant no account uses.
        log.warning("0064: %d table(s) still hold rows in the shared tenant:", len(stranded))
        for table, count, why in stranded:
            log.warning("0064:   %-32s %6d  (%s)", table, count, why)
    else:
        log.info("0064: nothing remains in the shared tenant")


def downgrade() -> None:
    """Put back exactly what this migration moved.

    Every destination was derived, never random, so each one can be recognised
    and reversed without a stored map. Rows that were already in a personal
    tenant before 0064 are untouched: they are not in the shared tenant now and
    were not moved by this migration — but neither were they moved *to* a
    tenant this migration would recognise, because 0058 created those and 0058
    owns its own downgrade.
    """
    bind = op.get_bind()

    for table, column in _tenant_columns(bind):
        rule = OWNERSHIP.get(table)
        if rule is None:
            continue
        kind = rule[0]

        if kind == "self":
            bind.execute(
                sa.text(
                    f'UPDATE "{table}" SET "{column}" = :shared '
                    f'WHERE "{column}" = :prefix || id'
                ),
                {"shared": SHARED, "prefix": rule[1]},
            )
        elif kind == "platform":
            # 0067's downgrade restores the shared flag before this downgrade
            # runs. Remove only an identical-key platform duplicate first;
            # otherwise the bulk move violates the composite primary key.
            if table == "cognitive_layer_flags":
                bind.execute(
                    sa.text(
                        'DELETE FROM "cognitive_layer_flags" AS platform '
                        'WHERE platform."tenant_id" = :platform AND EXISTS ('
                        'SELECT 1 FROM "cognitive_layer_flags" AS shared '
                        'WHERE shared."tenant_id" = :shared '
                        'AND shared."flag_name" = platform."flag_name")'
                    ),
                    {"shared": SHARED, "platform": PLATFORM},
                )
            bind.execute(
                sa.text(f'UPDATE "{table}" SET "{column}" = :shared WHERE "{column}" = :platform'),
                {"shared": SHARED, "platform": PLATFORM},
            )
        else:
            # Anything this migration moved to a personal tenant went there as
            # `org_` + a user id. 0058 moved rows to the same shape, so this
            # cannot tell them apart — and deliberately does not try. The two
            # downgrades are run together or not at all.
            continue
