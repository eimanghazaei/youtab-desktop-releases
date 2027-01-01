"""Give durable memory a real erasure substrate.

``MemoryStore.soft_forget`` wrote one ``memory_audit`` row with
``action="forget"`` and mutated nothing else, deferring the actual removal to a
weekly ``forgetting_sweep`` that is a stub with no caller, which in turn defers
to a workflow engine that does not exist. The memory stayed fully recallable
while the audit trail attested that it was gone.

This revision adds the columns that make the removal real, in the shape already
used for chat erasure by ``0044_chat_lifecycle_runtime``: a lifecycle-state
discriminator plus the ``forgotten_at`` / ``tombstone_id`` /
``content_erased_at`` triple, guarded by an all-or-nothing CHECK constraint so
a half-written tombstone cannot commit.

Purely additive. Every existing row reads back as ``active`` with no tombstone,
which is precisely what it is — nothing in the old code ever marked one.

Revision ID: 0083_a_forgotten_memory_is_gone
Revises: 0081_mfa_recovery_outbox
Create Date: 2026-08-17
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "0083_a_forgotten_memory_is_gone"
down_revision = "0082_harden_approval_digests"
branch_labels = None
depends_on = None


#: Tables that gain the substrate. Both feed the recall candidate pool
#: (``fetch_episodic_candidates`` / ``fetch_reflection_candidates``), so both
#: need to be excludable. ``memory_semantic`` and ``memory_procedural`` have no
#: erasure path yet and are deliberately left alone rather than given columns
#: nothing writes.
_TABLES: tuple[str, ...] = ("memory_episodic", "memory_reflective")

_STATES: tuple[str, ...] = ("active", "archived", "forgotten")


def _state_domain() -> str:
    return ", ".join(f"'{state}'" for state in _STATES)


def upgrade() -> None:
    for table in _TABLES:
        op.add_column(
            table,
            sa.Column(
                "memory_lifecycle_state",
                sa.String(length=16),
                nullable=False,
                server_default="active",
            ),
        )
        op.add_column(
            table,
            sa.Column("forgotten_at", sa.DateTime(timezone=True), nullable=True),
        )
        op.add_column(
            table,
            sa.Column("tombstone_id", sa.String(length=64), nullable=True),
        )
        op.add_column(
            table,
            sa.Column("content_erased_at", sa.DateTime(timezone=True), nullable=True),
        )

        # CONTRACT: the state domain is closed. A typo in application code
        # cannot invent a fourth state that the read-path predicates
        # (which test for equality with 'active') would silently exclude
        # from retrieval without anyone noticing.
        op.create_check_constraint(
            f"ck_{table}_lifecycle_state",
            table,
            f"memory_lifecycle_state IN ({_state_domain()})",
        )

        # CONTRACT: the tombstone is all-or-nothing, same shape as
        # ck_youtab_chat_thread_tombstone_shape in 0044. A row cannot claim
        # 'forgotten' without recording when it was forgotten, under which
        # tombstone, and when its content was destroyed — nor carry those
        # values while still claiming to be active. This is what makes a
        # crash mid-erasure unable to leave a false attestation behind.
        op.create_check_constraint(
            f"ck_{table}_tombstone_shape",
            table,
            "(memory_lifecycle_state = 'forgotten' "
            "AND forgotten_at IS NOT NULL "
            "AND tombstone_id IS NOT NULL "
            "AND content_erased_at IS NOT NULL) "
            "OR (memory_lifecycle_state <> 'forgotten' "
            "AND forgotten_at IS NULL "
            "AND tombstone_id IS NULL "
            "AND content_erased_at IS NULL)",
        )

        # Every read path filters on (tenant_id, memory_lifecycle_state).
        op.create_index(
            f"ix_{table}_tenant_lifecycle",
            table,
            ["tenant_id", "memory_lifecycle_state"],
        )


def downgrade() -> None:
    """Drop the substrate.

    Downgrading discards the tombstone record itself: a row erased under this
    revision keeps its emptied content (that destruction is not reversible)
    but loses the columns proving *why* it is empty. The audit rows written by
    ``MemoryStore.erase`` survive in ``memory_audit`` and remain the durable
    record of each disposition.
    """
    for table in reversed(_TABLES):
        op.drop_index(f"ix_{table}_tenant_lifecycle", table_name=table)
        op.drop_constraint(f"ck_{table}_tombstone_shape", table, type_="check")
        op.drop_constraint(f"ck_{table}_lifecycle_state", table, type_="check")
        for column in (
            "content_erased_at",
            "tombstone_id",
            "forgotten_at",
            "memory_lifecycle_state",
        ):
            op.drop_column(table, column)
