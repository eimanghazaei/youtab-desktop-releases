"""A chat thread's tenant can be changed, and its messages follow.

Migration 0064 moved 43 rows out of the shared tenant and left 727 chat rows
where they were. It reported them as "destination row already exists", and that
was wrong — my error handling caught ``IntegrityError`` and assumed uniqueness.
The live constraints say otherwise:

    youtab_chat_message         FK (thread_id, tenant_id)
                                -> youtab_chat_thread(id, tenant_id) ON DELETE CASCADE
    youtab_chat_stream_event    FK (thread_id, tenant_id) -> youtab_chat_thread(...)
    youtab_chat_lifecycle_event FK (thread_id, tenant_id) -> youtab_chat_thread(...)
    youtab_chat_message_file    FK (message_id, tenant_id) -> youtab_chat_message(...)

Composite foreign keys with ``tenant_id`` inside them, and no ``ON UPDATE``
clause — so the default, ``NO ACTION``, applies. Moving a thread breaks the
reference from its own messages; moving a message before its thread breaks the
same reference from the other side. There is no order that works, and the rows
cannot be moved one at a time at all.

This is not only in the way of a migration. **A thread's tenant is currently
unchangeable by any means**, which is a latent defect the moment a workspace
needs to move — exactly what the Workspace and Membership Authority of ADR 0039
is authorized to do.

``SET CONSTRAINTS ALL DEFERRED`` is not available: none of the four is declared
``DEFERRABLE``.

So each is recreated with ``ON UPDATE CASCADE`` added and ``ON DELETE CASCADE``
kept. After that a single update of ``youtab_chat_thread`` carries its messages,
stream events, lifecycle events and — through the message chain — its files.

The tenant is only ever moved for a thread that names its owner. A thread with
``owner_user_id IS NULL`` is left in the shared tenant and counted; a chat
transcript belongs to a person, and guessing which person is worse than leaving
it somewhere nobody reads.
"""

from __future__ import annotations

import logging

import sqlalchemy as sa
from alembic import op

revision = "0065_a_thread_can_change_tenant"
down_revision = "0064_evict_the_shared_tenant"
branch_labels = None
depends_on = None

log = logging.getLogger("alembic.runtime.migration")

SHARED = "_public"
PERSONAL_PREFIX = "org_"

#: The move itself, named so the tests can execute the real statement rather
#: than a copy of it. A control that edited this file changed no test result
#: while the tests carried their own duplicate — coverage of a paraphrase.
MOVE_THREADS = (
    "UPDATE youtab_chat_thread SET tenant_id = :prefix || owner_user_id "
    "WHERE tenant_id = :shared "
    "AND owner_user_id IS NOT NULL AND btrim(owner_user_id) <> ''"
)

#: (child table, constraint name, child columns, parent table, parent columns)
CASCADES = (
    (
        "youtab_chat_message",
        "fk_youtab_chat_message_thread_tenant",
        ("thread_id", "tenant_id"),
        "youtab_chat_thread",
        ("id", "tenant_id"),
    ),
    (
        "youtab_chat_stream_event",
        "fk_youtab_chat_stream_event_thread_tenant",
        ("thread_id", "tenant_id"),
        "youtab_chat_thread",
        ("id", "tenant_id"),
    ),
    (
        "youtab_chat_lifecycle_event",
        "fk_youtab_chat_lifecycle_event_thread_tenant",
        ("thread_id", "tenant_id"),
        "youtab_chat_thread",
        ("id", "tenant_id"),
    ),
    (
        "youtab_chat_message_file",
        "fk_youtab_chat_message_file_message_tenant",
        ("message_id", "tenant_id"),
        "youtab_chat_message",
        ("id", "tenant_id"),
    ),
)


def _cols(names: tuple[str, ...]) -> str:
    return ", ".join(f'"{n}"' for n in names)


def _recreate(bind, *, on_update: str) -> None:
    """Rewrite the four foreign keys with the requested ON UPDATE behaviour.

    Dropped and added in the same transaction, so there is no window in which
    a chat row is unreferenced.
    """
    for child, name, child_cols, parent, parent_cols in CASCADES:
        bind.execute(sa.text(f'ALTER TABLE "{child}" DROP CONSTRAINT "{name}"'))
        bind.execute(
            sa.text(
                f'ALTER TABLE "{child}" ADD CONSTRAINT "{name}" '
                f"FOREIGN KEY ({_cols(child_cols)}) "
                f'REFERENCES "{parent}" ({_cols(parent_cols)}) '
                f"ON UPDATE {on_update} ON DELETE CASCADE"
            )
        )


def upgrade() -> None:
    bind = op.get_bind()

    _recreate(bind, on_update="CASCADE")
    log.info("0065: four chat foreign keys now cascade on update")

    before = bind.execute(
        sa.text("SELECT count(*) FROM youtab_chat_thread WHERE tenant_id = :shared"),
        {"shared": SHARED},
    ).scalar()

    # One statement. The children follow through the cascades, including
    # message_file, which reaches the thread through its message.
    bind.execute(
        sa.text(MOVE_THREADS),
        {"prefix": PERSONAL_PREFIX, "shared": SHARED},
    )

    after = bind.execute(
        sa.text("SELECT count(*) FROM youtab_chat_thread WHERE tenant_id = :shared"),
        {"shared": SHARED},
    ).scalar()
    log.info("0065: threads moved out of %r: %d of %d", SHARED, before - after, before)

    for table in (
        "youtab_chat_message",
        "youtab_chat_stream_event",
        "youtab_chat_lifecycle_event",
        "youtab_chat_message_file",
    ):
        left = bind.execute(
            sa.text(f'SELECT count(*) FROM "{table}" WHERE tenant_id = :shared'),
            {"shared": SHARED},
        ).scalar()
        log.info("0065: %s — %d row(s) still in %r", table, left, SHARED)

    if after:
        # A thread with no owner. Counted, never guessed at: a transcript
        # belongs to a person and the wrong person is worse than none.
        log.warning("0065: %d thread(s) remain in %r because they name no owner", after, SHARED)


def downgrade() -> None:
    """Put the foreign keys back as they were.

    The rows are not moved back. They are where they belong now, and the tenant
    they came from is one no account uses; returning a customer's conversation
    to a shared container to undo a schema change would be the wrong trade.
    """
    _recreate(op.get_bind(), on_update="NO ACTION")
