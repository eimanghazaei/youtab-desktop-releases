"""Grant ADR-0068 claim-worker authority after the claim tables exist.

Migration 0117 creates the claim relations and their maintenance-role RLS
policies, but the deployment reconciles the maintenance role before migrations
run.  That necessarily cannot grant privileges on relations that do not yet
exist.  This follow-up migration converges the new relations to the same
closed, least-privilege grant set declared for the worker.
"""

from __future__ import annotations

from alembic import op


revision = "0118_memory_claim_maintenance_grants"
down_revision = "0117_memory_claims"
branch_labels = None
depends_on = None


_ROLE = "youtab_memory_maintenance"
_TABLE_PRIVILEGES = {
    "memory_claim_extraction_jobs": ("SELECT", "UPDATE"),
    "memory_claim_assertions": ("SELECT", "INSERT", "UPDATE"),
    "memory_semantic_facts": ("SELECT", "INSERT", "UPDATE"),
    "memory_claim_authority_decisions": ("SELECT", "INSERT"),
    "memory_claim_supersession_events": ("SELECT", "INSERT"),
    "memory_claim_lifecycle_events": ("SELECT", "INSERT"),
    "memory_claim_derivations": ("SELECT", "INSERT"),
    "memory_claim_projection_outbox": ("SELECT", "INSERT", "UPDATE"),
    # The projection worker creates and locks this per-point cursor before
    # acknowledging the corresponding outbox row.  It is therefore part of the
    # same maintenance-only delivery authority, not merely derived state.
    "memory_claim_projection_state": ("SELECT", "INSERT", "UPDATE"),
    "memory_claim_embedding_jobs": ("SELECT", "INSERT", "UPDATE"),
    "memory_claim_erasure_events": ("SELECT", "UPDATE"),
}
_SEQUENCE = "memory_claim_projection_outbox_id_seq"


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return

    for table, privileges in _TABLE_PRIVILEGES.items():
        # Replace rather than add grants so a previously interrupted deployment
        # cannot leave the worker with a broader authority set.
        op.execute(f"REVOKE ALL PRIVILEGES ON TABLE {table} FROM {_ROLE}")
        op.execute(f"GRANT {', '.join(privileges)} ON TABLE {table} TO {_ROLE}")
    op.execute(f"REVOKE ALL PRIVILEGES ON SEQUENCE {_SEQUENCE} FROM {_ROLE}")
    op.execute(f"GRANT SELECT, USAGE ON SEQUENCE {_SEQUENCE} TO {_ROLE}")


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return

    for table in _TABLE_PRIVILEGES:
        op.execute(f"REVOKE ALL PRIVILEGES ON TABLE {table} FROM {_ROLE}")
    op.execute(f"REVOKE ALL PRIVILEGES ON SEQUENCE {_SEQUENCE} FROM {_ROLE}")
