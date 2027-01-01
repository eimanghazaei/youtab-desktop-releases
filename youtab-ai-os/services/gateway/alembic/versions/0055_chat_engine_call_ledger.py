"""chat engine-call ledger: one row per provider invocation, billed or not

Revision ID: 0055_chat_engine_call_ledger
Revises: 0054_agent_call_billing_exempt

Purely additive: one new table, no existing table touched, no data rewritten.

The gap this closes
-------------------
``youtab_chat_message`` records answers. A metered provider charges for
requests. Those two populations differ by every turn that failed, returned
empty, burned its completion budget on hidden reasoning, or was abandoned when
the user closed the tab — each of which was invoiced in full and recorded
nowhere. A production account showed twelve assistant rows against a provider
bill two orders of magnitude larger, and there was no query that could explain
the difference, because the evidence had never been written down.

Deliberately NOT a foreign key
------------------------------
Every other child table in the chat schema hangs off
``(thread_id, tenant_id)`` with ``ON DELETE CASCADE``, which is right for
content. It is wrong for spend: deleting a conversation must erase what was
said, never the fact that it cost money. So ``thread_id`` is an ordinary
nullable column here. The row survives the thread, and it can be retained
safely after an erasure request because it holds no content to erase — counts,
identifiers, an outcome enum and nothing else.

``tokens_reported``
-------------------
Stored as a real column rather than inferred, because the difference between a
measured number and an estimated one is the difference between an audit and a
guess. ``1`` means the provider's own usage object supplied these values; ``0``
means the call died before that object arrived and the gateway estimated them.
Recording an estimate that reads as a measurement would rebuild the original
problem one layer down.

Downgrade drops the table. That is a genuine loss of audit history, so it is
guarded: it refuses while rows exist unless the operator sets
``YOUTAB_ALLOW_LEDGER_DROP=1``, matching the fail-closed shape of 0048/0049.
"""

import os

import sqlalchemy as sa
from alembic import op

revision = "0055_chat_engine_call_ledger"
down_revision = "0054_agent_call_billing_exempt"
branch_labels = None
depends_on = None

TABLE = "youtab_chat_engine_call"

#: Lockstep with ``app.youtab_chat.orm.ENGINE_CALL_OUTCOMES``. Sorted, because
#: the ORM builds its CHECK expression from a sorted tuple and the two literals
#: must match character for character or the model and the database disagree
#: about what a legal row is.
OUTCOMES: tuple[str, ...] = (
    "answered",
    "cancelled",
    "empty",
    "failed",
    "reasoning_only",
)


def _outcome_check() -> str:
    quoted = ", ".join(f"'{v}'" for v in sorted(OUTCOMES))
    return f"outcome IN ({quoted})"


def upgrade() -> None:
    op.create_table(
        TABLE,
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        # Correlation only. No FK, no cascade — see the module docstring.
        sa.Column("thread_id", sa.String(length=64), nullable=True),
        sa.Column("actor_user_id", sa.String(length=64), nullable=True),
        # RAW substrate identity, mirroring the Q2(a) lock already applied to
        # youtab_chat_message: persistence keeps provenance, egress translates.
        sa.Column("engine_provider", sa.String(length=64), nullable=False),
        sa.Column("engine_model", sa.String(length=255), nullable=False),
        sa.Column("branded_tier", sa.String(length=64), nullable=True),
        sa.Column("outcome", sa.String(length=32), nullable=False),
        sa.Column("http_status", sa.Integer(), nullable=True),
        sa.Column("failure_kind", sa.String(length=64), nullable=True),
        sa.Column("prompt_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("completion_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("reasoning_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("cached_prompt_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("tokens_reported", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("reasoning_effort", sa.String(length=16), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("schema_version", sa.Integer(), nullable=False, server_default="1"),
        sa.CheckConstraint(_outcome_check(), name="ck_youtab_chat_engine_call_outcome"),
        sa.CheckConstraint(
            "prompt_tokens >= 0 AND completion_tokens >= 0 "
            "AND reasoning_tokens >= 0 AND cached_prompt_tokens >= 0",
            name="ck_youtab_chat_engine_call_non_negative",
        ),
        sa.CheckConstraint(
            "cached_prompt_tokens <= prompt_tokens",
            name="ck_youtab_chat_engine_call_cache_subset",
        ),
    )
    # The two questions asked during a cost incident, one index each, plus the
    # tenant roll-up the Admin surface reads.
    op.create_index(
        "ix_youtab_chat_engine_call_actor_created",
        TABLE,
        ["actor_user_id", "created_at"],
    )
    op.create_index(
        "ix_youtab_chat_engine_call_engine_created",
        TABLE,
        ["engine_model", "created_at"],
    )
    op.create_index(
        "ix_youtab_chat_engine_call_tenant_created",
        TABLE,
        ["tenant_id", "created_at"],
    )


def downgrade() -> None:
    bind = op.get_bind()
    rows = bind.execute(sa.text(f"SELECT count(*) FROM {TABLE}")).scalar_one()
    if rows and os.environ.get("YOUTAB_ALLOW_LEDGER_DROP") != "1":
        raise RuntimeError(
            f"refusing to drop {TABLE}: {rows} spend records would be lost. "
            "Export them first, then re-run with YOUTAB_ALLOW_LEDGER_DROP=1."
        )
    op.drop_index("ix_youtab_chat_engine_call_tenant_created", table_name=TABLE)
    op.drop_index("ix_youtab_chat_engine_call_engine_created", table_name=TABLE)
    op.drop_index("ix_youtab_chat_engine_call_actor_created", table_name=TABLE)
    op.drop_table(TABLE)
