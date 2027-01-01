"""Phase 7.U Commit 7.U.1 — youtab_chat Layer 1 substrate schema.

Lands 3 new tables per PHASE_07_U_DESIGN.md §10 + the architecture review
pass on 2026-05-28 (which adopted P1, P2, P3, P4 schema decisions):

* ``youtab_chat_thread``        — conversation thread
* ``youtab_chat_message``       — ordered messages (user/assistant/system)
* ``youtab_chat_message_file``  — file attachments (multimodal C1)

------------------------------------------------------------
P1 — ``content`` is NULLABLE on youtab_chat_message
------------------------------------------------------------
Youtab is multimodal: a user can attach a file with no caption. A
file-only message has ``content=NULL`` and one or more rows in
``youtab_chat_message_file``. ``NOT NULL`` would have closed the slot
(forcing synthetic empty-string sentinel or rejecting the insert).
NULL is semantically distinct from '' and preserves the C1 slot from
PHASE design §6.

No defense depends on ``content NOT NULL``: the role-isolation /
prompt-injection defense is the CHECK on ``role``, and history-
reconstruction renders a NULL content as ``[N file attachments]``. The
"message has content OR at least one file" invariant is enforced in
the repository layer (Phase 7.U.4) — a CHECK across child tables would
need a trigger, which would complicate rollback.

The file-attachment table's columns (``storage_ref``, ``file_name``,
``file_size``, ``file_type``) are NOT NULL — inverse of content. The
table only exists because there IS a file.

------------------------------------------------------------
P2 — composite FK (DB-level tenant-consistency invariant)
------------------------------------------------------------
``youtab_chat_message.(thread_id, tenant_id)`` is a composite FK to
``youtab_chat_thread.(id, tenant_id)``. The DB rejects any INSERT
whose ``tenant_id`` diverges from the parent thread's ``tenant_id``
with ``ForeignKeyViolation`` — structural close of the OWASP A01
read-leak class fixed at the application layer in commit a2e9673.

For the composite FK to be valid in Postgres, the parent column set
must be uniquely indexed. Hence ``UNIQUE (id, tenant_id)`` on the
parent table (logically redundant since ``id`` is PK, but Postgres
requires the explicit constraint as FK target).

Same pattern applied to ``youtab_chat_message_file.(message_id,
tenant_id)`` -> message.

------------------------------------------------------------
P3 — ``tenant_id`` is a plain UUID-shaped column, NOT a foreign key
------------------------------------------------------------
``tenant_id`` is a ``String(length=64)`` column on all three tables,
NOT a foreign key to ``tenants.id`` or any host-owned identity table.
This is deliberate:

(1) PORTABILITY (load-bearing): ``app/youtab_chat/`` is a host-agnostic
    portable module per ADR 0017 decision 2. A hard FK to ``tenants.id``
    would couple the chat module to the standalone-Youtab host's tenant
    table shape, blocking embedding by YoutabSocial (Phase 7.5) or any
    future host that carries its own identity surface.

(2) CLEAN ROLLBACK: no outbound FK from chat tables into host-owned
    tables means downgrade() drops the chat tables without cascading
    or RESTRICTing against host data.

``tenant_id`` validity is guaranteed at the application layer by the
JWT-validated ``user["tenant_id"]`` convention (post-commit-a2e9673),
NOT by a database FK. Cross-tenant ROW consistency is enforced at the
database layer by the composite FK ``(thread_id, tenant_id)`` ->
``youtab_chat_thread(id, tenant_id)``.

------------------------------------------------------------
P4 — race-condition mitigation deferred to 7.U.4 (schema neutral)
------------------------------------------------------------
The UNIQUE index ``ux_youtab_chat_message_thread_id_sequence`` is the
safety net for both viable mitigation shapes (serializable txn +
row-lock OR retry-on-conflict). The mitigation choice is deferred to
Phase 7.U.4's repository layer; the schema is mitigation-neutral.

------------------------------------------------------------
P5 — UUID-shaped IDs as ``String(length=64)``, not native ``UUID``
------------------------------------------------------------
All ``id``, ``thread_id``, ``message_id``, ``tenant_id`` columns are
``sa.String(length=64)`` rather than ``sa.dialects.postgresql.UUID``.
This matches the established convention across every Phase 6.x
migration (0023 through 0031) and was reaffirmed by Hotfix #185
(pre-staged 2026-05-21), which explicitly aligned
``cognitive_layer_flags.updated_by_user_id`` from ``UUID`` *down* to
``String(length=64)`` — a deliberate codebase decision to standardize
identity columns on String(64).

PHASE_07_U_DESIGN.md §10 uses "UUID" to describe the LOGICAL type of
these columns (UUID-shaped strings); this migration ships the
codebase-canonical PHYSICAL type. The two are reconciled by treating
"UUID" in §10 as the value SHAPE and ``String(length=64)`` as the
column DEFINITION. Application code generates IDs via
``str(uuid.uuid4())``; ``user["tenant_id"]`` is a string from the JWT.

Trade-offs accepted with eyes open:

1. **DB-level UUID-shape validation NOT enforced.** A malformed
   string (e.g. ``id='not-a-uuid'``) is accepted by the DB.
   Mitigation: 7.U.2's Pydantic schemas validate UUID shape at the
   API boundary for every inbound id/thread_id reference; the route
   layer rejects malformed shapes before they reach the repository.
   The chat tables do not add a new exposure surface beyond what
   every other ``String(64)`` identity column in the codebase
   already has.

2. **Per-row storage cost is ~40 bytes per id vs 16 bytes native
   UUID.** For Layer-1 traffic (bounded by
   ``MAX_MESSAGES_PER_THREAD = 5000`` and
   ``MAX_THREADS_PER_TENANT = 10000`` per
   ``app.youtab_chat.limits``), the per-id cost is small relative
   to ``content`` payloads (up to 32 KiB each) and file metadata.
   Indexes on these columns are correspondingly larger but stay
   sub-second for the projected access patterns. Acceptable.

3. **No code path depends on Python ``uuid.UUID`` objects.** ORM
   reads/writes use ``str``. The 7.U.4 repositories accept strings
   from ``user["tenant_id"]`` directly with no conversion. Pydantic
   schemas in 7.U.2 declare these fields as ``str`` with UUID-shape
   validators, not as ``UUID4``.

If a future migration determines the storage cost or validation
deficit matters (e.g. when chat becomes the load-bearing surface
for millions of tenants), the column-type swap is recoverable via
a forward-only migration. The cost of getting it wrong here is
bounded.

------------------------------------------------------------
SLOT-L1 items landing here (per YOUTAB_3_HIDDEN_SLOTS_APPROVAL.md)
------------------------------------------------------------
* SLOT-L1 #1 (per-message ``model_identity``): three columns on the
  message table — ``model_provider``, ``model_name``,
  ``model_sovereignty_class`` — all nullable (assistant rows fill them,
  user/system rows leave them NULL).
* SLOT-L1 #2 (conversation context retention): ``role`` column + CHECK
  constraint enforcing one of (``assistant``, ``system``, ``user``);
  explicit ``sequence INTEGER`` column with ``UNIQUE (thread_id,
  sequence)`` as the canonical sort key. ``created_at`` is telemetry-
  only, never used for ordering reconstruction.
* SLOT-L1 #3 (truncation-ready schema): ``schema_version INTEGER``
  column on every table with ``server_default 1``. Future evolution
  bumps the version + adds columns without a hostile rewrite.

------------------------------------------------------------
SQL safety
------------------------------------------------------------
Uses only ``op.create_table()`` + ``op.create_index()`` +
``sa.ForeignKeyConstraint`` + ``sa.UniqueConstraint`` +
``sa.CheckConstraint`` objects. NO raw ``op.execute()``. Literal
values in CHECK constraints are hand-coded constants in this module;
never user input.

------------------------------------------------------------
Reversibility
------------------------------------------------------------
``downgrade()`` drops all 3 tables in reverse FK order. No data
migration; production tenants land on the new schema with all 3
tables empty (the ``youtab_chat_enabled`` flag is added in migration
0033 and remains default-false at every tenant until 7.U.7).

------------------------------------------------------------
Per Commit 0.1 ratchet (task #58), MUST be exercised via
``scripts/ops/dry_run_0032_on_vps.sh`` against the production-schema
sandbox before push. For Phase 7.U.1 prove-local, the migration was
exercised against a throwaway pgvector/pgvector:pg16 container on the
operator's Docker Desktop, matching production engine + version.

Revision ID: 0032_youtab_chat_layer1_tables
Revises: 0031_flags_safety_reviewer_auto
Create Date: 2026-05-28
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "0032_youtab_chat_layer1_tables"
down_revision = "0031_flags_safety_reviewer_auto"
branch_labels = None
depends_on = None


# ---------------------------------------------------------------------------
# Canonical role values (mirrored to app.youtab_chat.orm._ROLE_VALUES).
# Three-way lockstep enforced by tests/migrations/test_0032_youtab_chat.py.
# ---------------------------------------------------------------------------
_ROLE_VALUES: tuple[str, ...] = (
    "assistant",
    "system",
    "user",
)


def _role_check_expression() -> str:
    """Build ``role IN ('assistant', 'system', 'user')`` sorted for stability."""
    quoted = ", ".join(f"'{v}'" for v in sorted(_ROLE_VALUES))
    return f"role IN ({quoted})"


def upgrade() -> None:
    # -----------------------------------------------------------------
    # 1. youtab_chat_thread — parent table.
    # -----------------------------------------------------------------
    op.create_table(
        "youtab_chat_thread",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "schema_version",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("1"),
        ),
        # P2 FK target: child youtab_chat_message references
        # (thread_id, tenant_id) -> (id, tenant_id). Postgres requires
        # this column pair be uniquely-constrained as the FK reference.
        sa.UniqueConstraint(
            "id",
            "tenant_id",
            name="uq_youtab_chat_thread_id_tenant",
        ),
    )
    op.create_index(
        "ix_youtab_chat_thread_tenant_created",
        "youtab_chat_thread",
        ["tenant_id", "created_at"],
    )

    # -----------------------------------------------------------------
    # 2. youtab_chat_message — ordered messages (the persistence
    #    backbone of the chat substrate). Composite FK on
    #    (thread_id, tenant_id) is the P2 security proof.
    # -----------------------------------------------------------------
    op.create_table(
        "youtab_chat_message",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("thread_id", sa.String(length=64), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        # P1 multimodal: file-only messages have content=NULL.
        sa.Column("content", sa.Text(), nullable=True),
        # SLOT-L1 #1: per-message model identity (assistant rows fill).
        sa.Column("model_provider", sa.String(length=64), nullable=True),
        sa.Column("model_name", sa.String(length=255), nullable=True),
        sa.Column(
            "model_sovereignty_class",
            sa.String(length=64),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "schema_version",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("1"),
        ),
        # P2 composite FK: tenant-consistency invariant. The DB rejects
        # any insert whose tenant_id diverges from the parent thread's.
        sa.ForeignKeyConstraint(
            ["thread_id", "tenant_id"],
            ["youtab_chat_thread.id", "youtab_chat_thread.tenant_id"],
            name="fk_youtab_chat_message_thread_tenant",
            ondelete="CASCADE",
        ),
        # P2 FK target for child youtab_chat_message_file.
        sa.UniqueConstraint(
            "id",
            "tenant_id",
            name="uq_youtab_chat_message_id_tenant",
        ),
        # SLOT-L1 #2: role enforcement via CHECK (prompt-injection
        # defense — assistant text cannot be smuggled as system on
        # subsequent turns).
        sa.CheckConstraint(
            _role_check_expression(),
            name="ck_youtab_chat_message_role",
        ),
        # SLOT-L1 #2: explicit sequence as canonical sort key.
        # Race-condition mitigation deferred to 7.U.4; schema neutral.
        sa.UniqueConstraint(
            "thread_id",
            "sequence",
            name="ux_youtab_chat_message_thread_id_sequence",
        ),
    )
    op.create_index(
        "ix_youtab_chat_message_tenant_created",
        "youtab_chat_message",
        ["tenant_id", "created_at"],
    )

    # -----------------------------------------------------------------
    # 3. youtab_chat_message_file — file attachments (multimodal C1).
    # -----------------------------------------------------------------
    op.create_table(
        "youtab_chat_message_file",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("message_id", sa.String(length=64), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("storage_ref", sa.Text(), nullable=False),
        sa.Column("file_name", sa.String(length=255), nullable=False),
        sa.Column("file_size", sa.BigInteger(), nullable=False),
        sa.Column("file_type", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "schema_version",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("1"),
        ),
        # P2 composite FK: tenant-consistency invariant.
        sa.ForeignKeyConstraint(
            ["message_id", "tenant_id"],
            ["youtab_chat_message.id", "youtab_chat_message.tenant_id"],
            name="fk_youtab_chat_message_file_message_tenant",
            ondelete="CASCADE",
        ),
    )
    op.create_index(
        "ix_youtab_chat_message_file_message_id",
        "youtab_chat_message_file",
        ["message_id"],
    )
    op.create_index(
        "ix_youtab_chat_message_file_tenant_created",
        "youtab_chat_message_file",
        ["tenant_id", "created_at"],
    )


def downgrade() -> None:
    """Reverse the upgrade.

    Three ``op.drop_table()`` calls in reverse FK dependency order. All
    constraints, indexes, and FKs drop with their parent tables (Postgres
    handles dependent-object cleanup atomically per DROP TABLE).

    No data preservation hazard: all three tables are net-new in this
    migration; there is nothing in them at downgrade time unless
    production already wrote rows via the 7.U.3+ endpoint (which is
    flag-gated and was dormant during the 7.U.1 → 7.U.6 chain).
    """
    op.drop_table("youtab_chat_message_file")
    op.drop_table("youtab_chat_message")
    op.drop_table("youtab_chat_thread")
