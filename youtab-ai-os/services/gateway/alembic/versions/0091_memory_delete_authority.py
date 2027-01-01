"""Admit explicit lifecycle-delete evidence at the Memory authority boundary.

Revision ID: 0091_memory_delete_authority
Revises: 0090_memory_authority
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0091_memory_delete_authority"
down_revision = "0090_memory_authority"
branch_labels = None
depends_on = None

_OPERATION_CHECK = "ck_memory_authority_operation"
_PURPOSE_CHECK = "ck_memory_authority_purpose"
_TABLE = "memory_authority_decisions"
_OUTBOX_TABLE = "memory_outbox"

_PREVIOUS_OPERATION_DOMAIN = "operation IN ('write','reflect')"
_EXPANDED_OPERATION_DOMAIN = "operation IN ('write','reflect','delete')"
_PREVIOUS_PURPOSE_DOMAIN = (
    "purpose IN ('personal_continuity','conversation_continuity',"
    "'call_continuity','reflection','consolidation','legacy_unresolved')"
)
_EXPANDED_PURPOSE_DOMAIN = (
    "purpose IN ('personal_continuity','conversation_continuity',"
    "'call_continuity','reflection','consolidation','lifecycle','legacy_unresolved')"
)


def _replace_domains(*, operation: str, purpose: str) -> None:
    op.drop_constraint(_OPERATION_CHECK, _TABLE, type_="check")
    op.drop_constraint(_PURPOSE_CHECK, _TABLE, type_="check")
    op.create_check_constraint(_OPERATION_CHECK, _TABLE, operation)
    op.create_check_constraint(_PURPOSE_CHECK, _TABLE, purpose)


def upgrade() -> None:
    _replace_domains(
        operation=_EXPANDED_OPERATION_DOMAIN,
        purpose=_EXPANDED_PURPOSE_DOMAIN,
    )
    op.add_column(_OUTBOX_TABLE, sa.Column("refused_at", sa.DateTime(timezone=True)))
    op.add_column(_OUTBOX_TABLE, sa.Column("refusal_reason", sa.String(length=64)))
    op.create_check_constraint(
        "ck_memory_outbox_refusal_evidence_complete",
        _OUTBOX_TABLE,
        "(refused_at IS NULL) = (refusal_reason IS NULL)",
    )
    op.create_check_constraint(
        "ck_memory_outbox_delivery_or_refusal",
        _OUTBOX_TABLE,
        "NOT (processed_at IS NOT NULL AND refused_at IS NOT NULL)",
    )


def downgrade() -> None:
    bind = op.get_bind()
    retained_delete_evidence = int(
        bind.execute(
            sa.text(
                "SELECT count(*) FROM memory_authority_decisions "
                "WHERE operation = 'delete' OR purpose = 'lifecycle'"
            )
        ).scalar_one()
    )
    if retained_delete_evidence:
        # A downgrade must never make retained lifecycle evidence invalid or
        # tempt an operator to erase immutable authority history to proceed.
        raise RuntimeError(
            "0091 downgrade refused: retained Memory lifecycle-delete authority "
            "evidence requires the expanded domains"
        )

    retained_refusal_evidence = int(
        bind.execute(
            sa.text("SELECT count(*) FROM memory_outbox WHERE refused_at IS NOT NULL")
        ).scalar_one()
    )
    if retained_refusal_evidence:
        raise RuntimeError(
            "0091 downgrade refused: retained Memory outbox refusal evidence "
            "requires the refusal columns"
        )

    op.drop_constraint("ck_memory_outbox_delivery_or_refusal", _OUTBOX_TABLE, type_="check")
    op.drop_constraint("ck_memory_outbox_refusal_evidence_complete", _OUTBOX_TABLE, type_="check")
    op.drop_column(_OUTBOX_TABLE, "refusal_reason")
    op.drop_column(_OUTBOX_TABLE, "refused_at")

    _replace_domains(
        operation=_PREVIOUS_OPERATION_DOMAIN,
        purpose=_PREVIOUS_PURPOSE_DOMAIN,
    )
