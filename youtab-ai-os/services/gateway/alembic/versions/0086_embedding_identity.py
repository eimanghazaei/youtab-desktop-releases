"""embedding space identity, coexistence and re-index checkpointing

Revision ID: 0086_embedding_identity
Revises: 0085_consolidation_provenance

Backs ADR-0058. Every stored vector gains a durable ``embedding_space_id`` so a
vector from one engine/model/normalisation can never be cosine-compared against
a vector from another by accident. The change is **expand-only**: it adds a
nullable column and a NOT-VALID check constraint (so existing vectors are never
invalidated, yet a *new* vector with a null space id is rejected), and it
creates two new tables — the identity/coexistence store and the re-index cursor.

Never-silently-mix-vector-spaces invariant
-------------------------------------------
The load-bearing guarantee is that a query embedded in space B is never scored
against a space-A vector as if the two were commensurable. The schema enables
that guarantee two ways: ``memory_episodic``/``memory_reflective`` carry the
space id as an indexed equality token the recall query filters on before LIMIT,
and ``memory_embedding_identity`` keys a vector to ``(object, space)`` so two
embedding versions of the same object coexist and can be routed apart.

Migration numbering
-------------------
This revision is renumbered to sit directly above the current live head off
``main``: its ``down_revision`` is ``0072_durable_agent_goal_runs`` and its own id
is ``0086_embedding_identity``. It therefore adds exactly one migration above
main's head and keeps the graph single-headed (it passes the head guard). If
several in-flight migrations land together, the integration owner re-linearizes
the numbers. Tests do not depend on the Alembic chain resolving — the schema
under test is built from the ORM via ``scripts/ops/bootstrap_schema.py``
(``Base.metadata.create_all``), and this migration is additionally proven in
isolation (upgrade → constraint → downgrade) against a dedicated PostgreSQL on
CI, which has Docker/PostgreSQL that the offline suite does not.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0086_embedding_identity"
down_revision = "0085_consolidation_provenance"
branch_labels = None
depends_on = None


_VECTOR_TABLES = ("memory_episodic", "memory_reflective")


def upgrade() -> None:
    # --- 1. expand the vector-bearing tables with a space id ---------------
    for table in _VECTOR_TABLES:
        op.add_column(table, sa.Column("embedding_space_id", sa.String(), nullable=True))
        op.create_index(
            f"ix_{table}_embedding_space_id",
            table,
            ["embedding_space_id"],
        )
        # NOT VALID: enforce the invariant on every new/updated row without
        # scanning — and therefore without invalidating — any pre-existing
        # vector. Expand-only, exactly as the ADR requires.
        op.execute(
            f"ALTER TABLE {table} "
            f"ADD CONSTRAINT ck_{table}_vector_has_space "
            "CHECK (embedding IS NULL OR embedding_space_id IS NOT NULL) NOT VALID"
        )

    # --- 2. the identity / coexistence store -------------------------------
    op.create_table(
        "memory_embedding_identity",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("object_kind", sa.String(), nullable=False),
        sa.Column("object_id", sa.String(), nullable=False),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=True),
        sa.Column("agent_id", sa.String(), nullable=True),
        sa.Column("embedding_space_id", sa.String(), nullable=False),
        sa.Column("provider", sa.String(), nullable=False),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("dim", sa.Integer(), nullable=False),
        sa.Column("normalization", sa.String(), nullable=False),
        sa.Column("preprocess_ver", sa.String(), nullable=False),
        sa.Column("descriptor_version", sa.String(), nullable=False),
        sa.Column("is_semantic", sa.Boolean(), nullable=False),
        sa.Column("source_hash", sa.String(), nullable=False),
        sa.Column("vector", sa.JSON(), nullable=True),
        sa.Column("generated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint(
            "object_kind",
            "object_id",
            "embedding_space_id",
            name="uq_memory_embedding_identity_object_space",
        ),
    )
    op.create_index(
        "ix_memory_embedding_identity_tenant_id",
        "memory_embedding_identity",
        ["tenant_id"],
    )
    op.create_index(
        "ix_memory_embedding_identity_scope_space",
        "memory_embedding_identity",
        ["tenant_id", "user_id", "embedding_space_id"],
    )
    op.create_index(
        "ix_memory_embedding_identity_object",
        "memory_embedding_identity",
        ["object_kind", "object_id"],
    )
    op.create_index(
        "ix_memory_embedding_identity_space_object",
        "memory_embedding_identity",
        ["embedding_space_id", "object_id"],
    )

    # --- 3. the re-index cursor -------------------------------------------
    op.create_table(
        "memory_embedding_reindex_cursor",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("object_kind", sa.String(), nullable=False),
        sa.Column("tenant_id", sa.String(), nullable=True),
        sa.Column("from_space_id", sa.String(), nullable=False),
        sa.Column("to_space_id", sa.String(), nullable=False),
        sa.Column("to_provider", sa.String(), nullable=False),
        sa.Column("to_model", sa.String(), nullable=False),
        sa.Column("to_dim", sa.Integer(), nullable=False),
        sa.Column("last_object_id", sa.String(), nullable=True),
        sa.Column("status", sa.String(), nullable=False, server_default="running"),
        sa.Column("processed_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("total_estimate", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_memory_embedding_reindex_direction",
        "memory_embedding_reindex_cursor",
        ["object_kind", "from_space_id", "to_space_id"],
    )


def downgrade() -> None:
    # Expand-only reversibility: dropping the column and constraint returns to
    # the prior behaviour and destroys no vector (the ``embedding`` columns and
    # every row are untouched).
    op.drop_index(
        "ix_memory_embedding_reindex_direction",
        table_name="memory_embedding_reindex_cursor",
    )
    op.drop_table("memory_embedding_reindex_cursor")

    op.drop_index(
        "ix_memory_embedding_identity_space_object",
        table_name="memory_embedding_identity",
    )
    op.drop_index(
        "ix_memory_embedding_identity_object",
        table_name="memory_embedding_identity",
    )
    op.drop_index(
        "ix_memory_embedding_identity_scope_space",
        table_name="memory_embedding_identity",
    )
    op.drop_index(
        "ix_memory_embedding_identity_tenant_id",
        table_name="memory_embedding_identity",
    )
    op.drop_table("memory_embedding_identity")

    for table in _VECTOR_TABLES:
        op.execute(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS ck_{table}_vector_has_space")
        op.drop_index(f"ix_{table}_embedding_space_id", table_name=table)
        op.drop_column(table, "embedding_space_id")
