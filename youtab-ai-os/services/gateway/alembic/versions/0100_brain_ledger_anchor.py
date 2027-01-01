"""Cognitive Ledger: persisted signed-anchor + signing-key metadata.

Revision ID: 0100_brain_ledger_anchor
Revises: 0099_brain_trace_correction

Two metadata tables (never the private key, never a second Ledger):

* ``brain_ledger_signing_key`` — PUBLIC key material only (key_id, algorithm,
  PEM public key, fingerprint, status, created/revoked timestamps). This drives
  the offline verification keyring and rotation/revocation. Private keys live
  only in the file-based secret mount, never here.
* ``brain_ledger_anchor`` — the signed-root evidence pointer: tenant/run/epoch,
  Merkle root, event count, prev-anchor link, key id + fingerprint, signature,
  and the AnchorStore key + readback SHA-256. Append-only (BEFORE UPDATE
  trigger); one anchor per (run, epoch); tenant-scoped reads.

Fail-closed downgrade: refuses to drop ``brain_ledger_anchor`` while anchors
exist — signed evidence is never silently destroyed.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0100_brain_ledger_anchor"
down_revision = "0099_brain_trace_correction"
branch_labels = None
depends_on = None


def _pg_guard() -> tuple[str, ...]:
    return (
        """
        CREATE OR REPLACE FUNCTION brain_ledger_anchor_is_immutable()
        RETURNS TRIGGER AS $$
        BEGIN
            RAISE EXCEPTION USING ERRCODE='raise_exception',
                MESSAGE='brain_ledger_anchor ' || OLD.anchor_id
                    || ' is append-only; signed anchors are immutable';
        END;
        $$ LANGUAGE plpgsql;
        """,
        """
        CREATE TRIGGER trg_brain_ledger_anchor_is_immutable
        BEFORE UPDATE ON brain_ledger_anchor
        FOR EACH ROW EXECUTE FUNCTION brain_ledger_anchor_is_immutable();
        """,
    )


def _sqlite_guard() -> tuple[str, ...]:
    return (
        """
        CREATE TRIGGER trg_brain_ledger_anchor_is_immutable
        BEFORE UPDATE ON brain_ledger_anchor
        FOR EACH ROW
        BEGIN
            SELECT RAISE(ABORT, 'brain_ledger_anchor is append-only; signed anchors are immutable');
        END;
        """,
    )


def _guard(dialect: str) -> tuple[str, ...]:
    return (
        _pg_guard() if dialect == "postgresql" else _sqlite_guard() if dialect == "sqlite" else ()
    )


def _drop_guard(dialect: str) -> tuple[str, ...]:
    if dialect == "postgresql":
        return (
            "DROP TRIGGER IF EXISTS trg_brain_ledger_anchor_is_immutable ON brain_ledger_anchor",
            "DROP FUNCTION IF EXISTS brain_ledger_anchor_is_immutable()",
        )
    if dialect == "sqlite":
        return ("DROP TRIGGER IF EXISTS trg_brain_ledger_anchor_is_immutable",)
    return ()


def upgrade() -> None:
    op.create_table(
        "brain_ledger_signing_key",
        sa.Column("key_id", sa.String(64), primary_key=True),
        sa.Column("algorithm", sa.String(32), nullable=False),
        sa.Column("public_key_pem", sa.Text, nullable=False),
        sa.Column("fingerprint", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="active"),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('active','rotated','revoked')", name="ck_signing_key_status"
        ),
    )
    op.create_table(
        "brain_ledger_anchor",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("anchor_id", sa.String(80), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column(
            "brain_run_id",
            sa.String(64),
            sa.ForeignKey("brain_run.brain_run_id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("epoch", sa.Integer, nullable=False),
        sa.Column("merkle_root", sa.String(64), nullable=False),
        sa.Column("event_count", sa.Integer, nullable=False),
        sa.Column("prev_anchor_sha256", sa.String(64), nullable=True),
        sa.Column("key_id", sa.String(64), nullable=False),
        sa.Column("fingerprint", sa.String(64), nullable=False),
        sa.Column("signed_at", sa.String(40), nullable=False),
        sa.Column("hash_version", sa.SmallInteger, nullable=False),
        sa.Column("signature_hex", sa.Text, nullable=False),
        sa.Column("store_key", sa.Text, nullable=False),
        sa.Column("store_sha256", sa.String(64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index("ux_brain_ledger_anchor_id", "brain_ledger_anchor", ["anchor_id"], unique=True)
    op.create_index(
        "ux_brain_ledger_anchor_run_epoch",
        "brain_ledger_anchor",
        ["brain_run_id", "epoch"],
        unique=True,
    )
    op.create_index("ix_brain_ledger_anchor_tenant", "brain_ledger_anchor", ["tenant_id"])
    bind = op.get_bind()
    for stmt in _guard(bind.dialect.name):
        op.execute(stmt)


def downgrade() -> None:
    bind = op.get_bind()
    existing = bind.execute(sa.text("SELECT COUNT(*) FROM brain_ledger_anchor")).scalar()
    if existing:
        raise RuntimeError(
            f"refusing to downgrade 0100: {existing} signed anchor(s) exist; dropping "
            "brain_ledger_anchor would destroy tamper-evidence. Remove them explicitly first."
        )
    for stmt in _drop_guard(bind.dialect.name):
        op.execute(stmt)
    op.drop_index("ix_brain_ledger_anchor_tenant", table_name="brain_ledger_anchor")
    op.drop_index("ux_brain_ledger_anchor_run_epoch", table_name="brain_ledger_anchor")
    op.drop_index("ux_brain_ledger_anchor_id", table_name="brain_ledger_anchor")
    op.drop_table("brain_ledger_anchor")
    op.drop_table("brain_ledger_signing_key")
