"""Enforce principal- and Workspace-aware Memory isolation in PostgreSQL.

Revision ID: 0096_principal_memory_rls
Revises: 0095_governed_derived_memory
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0096_principal_memory_rls"
down_revision = "0095_governed_derived_memory"
branch_labels = None
depends_on = None

_TABLES = (
    "memory_episodic",
    "memory_reflective",
    "memory_short_term",
    "memory_semantic",
    "memory_procedural",
)

_AUTHORITY_TABLE = "memory_authority_decisions"


def _authority_personal_predicate() -> str:
    """Bind personal authority evidence to the transaction principal only."""

    return """
        (
          memory_authority_decisions.tenant_id =
              current_setting('youtab.tenant_id', true)
          AND memory_authority_decisions.workspace_id IS NULL
          AND (
            (
              memory_authority_decisions.user_id IS NOT NULL
              AND memory_authority_decisions.user_id =
                  NULLIF(current_setting('youtab.user_id', true), '')
              AND (
                memory_authority_decisions.agent_id IS NULL
                OR memory_authority_decisions.agent_id =
                    NULLIF(current_setting('youtab.agent_id', true), '')
              )
            )
            OR (
              memory_authority_decisions.user_id IS NULL
              AND memory_authority_decisions.agent_id IS NOT NULL
              AND memory_authority_decisions.agent_id =
                  NULLIF(current_setting('youtab.agent_id', true), '')
            )
            OR (
              memory_authority_decisions.user_id IS NULL
              AND memory_authority_decisions.agent_id IS NULL
              AND NULLIF(current_setting('youtab.user_id', true), '') IS NULL
              AND NULLIF(current_setting('youtab.agent_id', true), '') IS NULL
            )
          )
        )
    """


def _authority_workspace_read_predicate() -> str:
    """Admit current members without consulting a canonical Memory table.

    Keeping this policy dependent only on Workspace authority makes the graph
    acyclic: canonical Memory may consult authority evidence, but authority
    evidence never consults canonical Memory.
    """

    return """
        (
          memory_authority_decisions.tenant_id =
              current_setting('youtab.tenant_id', true)
          AND memory_authority_decisions.workspace_id =
              NULLIF(current_setting('youtab.workspace_id', true), '')
          AND EXISTS (
            SELECT 1
            FROM workspace_memberships decision_member
            JOIN workspace_memberships current_member
              ON current_member.tenant_id = decision_member.tenant_id
             AND current_member.workspace_id = decision_member.workspace_id
            JOIN workspaces w
              ON w.id = decision_member.workspace_id
             AND w.tenant_id = decision_member.tenant_id
            WHERE decision_member.id = memory_authority_decisions.membership_id
              AND decision_member.tenant_id = memory_authority_decisions.tenant_id
              AND decision_member.workspace_id =
                  memory_authority_decisions.workspace_id
              AND decision_member.generation =
                  memory_authority_decisions.membership_generation
              AND decision_member.authorization_version =
                  memory_authority_decisions.workspace_authorization_version
              AND current_member.user_id =
                  NULLIF(current_setting('youtab.user_id', true), '')
              AND current_member.state = 'active'
              AND w.state = 'active'
              AND w.authority_epoch = memory_authority_decisions.workspace_epoch
          )
        )
    """


def _authority_workspace_insert_predicate() -> str:
    """Require the authenticated actor's current Workspace authority stamp."""

    return """
        (
          memory_authority_decisions.tenant_id =
              current_setting('youtab.tenant_id', true)
          AND memory_authority_decisions.workspace_id =
              NULLIF(current_setting('youtab.workspace_id', true), '')
          AND memory_authority_decisions.user_id =
              NULLIF(current_setting('youtab.user_id', true), '')
          AND (
            memory_authority_decisions.agent_id IS NULL
            OR memory_authority_decisions.agent_id =
                NULLIF(current_setting('youtab.agent_id', true), '')
          )
          AND memory_authority_decisions.actor_id =
              NULLIF(current_setting('youtab.user_id', true), '')
          AND memory_authority_decisions.decision = 'allow'
          AND EXISTS (
            SELECT 1
            FROM workspace_memberships actor_member
            JOIN workspaces w
              ON w.id = actor_member.workspace_id
             AND w.tenant_id = actor_member.tenant_id
            WHERE actor_member.id = memory_authority_decisions.membership_id
              AND actor_member.tenant_id = memory_authority_decisions.tenant_id
              AND actor_member.workspace_id = memory_authority_decisions.workspace_id
              AND actor_member.user_id =
                  NULLIF(current_setting('youtab.user_id', true), '')
              AND actor_member.generation =
                  memory_authority_decisions.membership_generation
              AND actor_member.authorization_version =
                  memory_authority_decisions.workspace_authorization_version
              AND actor_member.state = 'active'
              AND w.state = 'active'
              AND w.authority_epoch = memory_authority_decisions.workspace_epoch
          )
        )
    """


def _principal_predicate(table: str, *, require_decision_actor: bool) -> str:
    derived_workspace_null = (
        f"AND {table}.workspace_id IS NULL"
        if table in {"memory_semantic", "memory_procedural"}
        else ""
    )
    derived_workspace_match = (
        f"AND {table}.workspace_id = d.workspace_id"
        if table in {"memory_semantic", "memory_procedural"}
        else ""
    )
    decision_actor = ""
    if require_decision_actor:
        decision_actor = """
                    AND (
                      d.user_id = NULLIF(current_setting('youtab.user_id', true), '')
                      OR (d.user_id IS NULL AND d.agent_id =
                          NULLIF(current_setting('youtab.agent_id', true), ''))
                    )
        """
    # ``table`` comes only from the closed constant above, never from input.
    return f"""
        (
          {table}.tenant_id = current_setting('youtab.tenant_id', true)
          AND (
            (
              EXISTS (
                SELECT 1 FROM memory_authority_decisions d
                WHERE d.id = {table}.authority_decision_id
                  AND d.tenant_id = {table}.tenant_id
                  AND d.workspace_id IS NULL
                  {derived_workspace_null}
                  AND (
                    ({table}.user_id IS NOT NULL
                     AND d.user_id = {table}.user_id
                     AND d.agent_id IS NOT DISTINCT FROM {table}.agent_id)
                    OR
                    ({table}.user_id IS NULL
                     AND {table}.agent_id IS NOT NULL
                     AND d.user_id IS NULL
                     AND d.agent_id = {table}.agent_id)
                    OR
                    ({table}.user_id IS NULL
                     AND {table}.agent_id IS NULL
                     AND d.user_id IS NULL
                     AND d.agent_id IS NULL)
                  )
              )
              AND (
                ({table}.user_id IS NOT NULL AND {table}.user_id =
                 NULLIF(current_setting('youtab.user_id', true), '')
                 AND ({table}.agent_id IS NULL OR {table}.agent_id =
                      NULLIF(current_setting('youtab.agent_id', true), '')))
                OR
                ({table}.user_id IS NULL AND {table}.agent_id IS NOT NULL
                 AND {table}.agent_id =
                     NULLIF(current_setting('youtab.agent_id', true), ''))
                OR
                ({table}.user_id IS NULL AND {table}.agent_id IS NULL
                 AND NULLIF(current_setting('youtab.user_id', true), '') IS NULL
                 AND NULLIF(current_setting('youtab.agent_id', true), '') IS NULL)
              )
            )
            OR EXISTS (
              SELECT 1
              FROM memory_authority_decisions d
              JOIN workspace_memberships decision_member
                ON decision_member.id = d.membership_id
               AND decision_member.tenant_id = d.tenant_id
               AND decision_member.workspace_id = d.workspace_id
               AND decision_member.generation = d.membership_generation
               AND decision_member.authorization_version =
                   d.workspace_authorization_version
              JOIN workspace_memberships current_member
                ON current_member.tenant_id = d.tenant_id
               AND current_member.workspace_id = d.workspace_id
              JOIN workspaces w
                ON w.id = d.workspace_id AND w.tenant_id = d.tenant_id
              WHERE d.id = {table}.authority_decision_id
                AND d.tenant_id = {table}.tenant_id
                AND d.workspace_id =
                    NULLIF(current_setting('youtab.workspace_id', true), '')
                {derived_workspace_match}
                AND current_member.user_id =
                    NULLIF(current_setting('youtab.user_id', true), '')
                AND current_member.state = 'active'
                AND w.state = 'active'
                AND w.authority_epoch = d.workspace_epoch
                {decision_actor}
            )
          )
        )
    """  # noqa: S608 -- table is selected only from the closed _TABLES tuple.


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return
    role = bind.execute(
        sa.text(
            "SELECT rolsuper, rolbypassrls FROM pg_roles "
            "WHERE rolname='youtab_memory_maintenance'"
        )
    ).one_or_none()
    if role is None or role.rolsuper or role.rolbypassrls:
        raise RuntimeError(
            "0096 refused: provision youtab_memory_maintenance as "
            "NOSUPERUSER NOBYPASSRLS before enabling FORCE RLS"
        )
    authority_personal = _authority_personal_predicate()
    authority_workspace_read = _authority_workspace_read_predicate()
    authority_workspace_insert = _authority_workspace_insert_predicate()
    op.execute(f"ALTER TABLE {_AUTHORITY_TABLE} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {_AUTHORITY_TABLE} FORCE ROW LEVEL SECURITY")
    op.execute(
        f"""
        CREATE POLICY memory_authority_decisions_principal_read
        ON {_AUTHORITY_TABLE} FOR SELECT
        USING ({authority_personal} OR {authority_workspace_read})
        """
    )
    op.execute(
        f"""
        CREATE POLICY memory_authority_decisions_principal_insert
        ON {_AUTHORITY_TABLE} FOR INSERT
        WITH CHECK (
          memory_authority_decisions.decision = 'allow'
          AND (
            ({authority_personal}
             AND memory_authority_decisions.actor_id = COALESCE(
               NULLIF(current_setting('youtab.user_id', true), ''),
               NULLIF(current_setting('youtab.agent_id', true), '')
             ))
            OR {authority_workspace_insert}
          )
        )
        """
    )
    # Maintenance is deliberately read-only at this evidence boundary.  The
    # exact login may inspect all immutable decisions but cannot manufacture
    # authority evidence through its global visibility credential.
    op.execute(
        f"""
        CREATE POLICY memory_authority_decisions_maintenance_read
        ON {_AUTHORITY_TABLE} FOR SELECT TO youtab_memory_maintenance
        USING (current_user = 'youtab_memory_maintenance')
        """
    )
    for table in _TABLES:
        read_predicate = _principal_predicate(table, require_decision_actor=False)
        write_predicate = _principal_predicate(table, require_decision_actor=True)
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        # PostgreSQL applies an ALL-policy USING expression to UPDATE target
        # selection and DELETE.  Keep shared visibility SELECT-only; every
        # mutation must prove the stricter decision-actor binding.
        op.execute(
            f"CREATE POLICY {table}_principal_select ON {table} "
            f"FOR SELECT USING ({read_predicate})"
        )
        op.execute(
            f"CREATE POLICY {table}_principal_insert ON {table} "
            f"FOR INSERT WITH CHECK ({write_predicate})"
        )
        op.execute(
            f"CREATE POLICY {table}_principal_update ON {table} "
            f"FOR UPDATE USING ({write_predicate}) WITH CHECK ({write_predicate})"
        )
        op.execute(
            f"CREATE POLICY {table}_principal_delete ON {table} "
            f"FOR DELETE USING ({write_predicate})"
        )
        # Exact-role policy: neither the table owner nor a member of this role
        # is admitted. The maintenance login must connect as itself, and the
        # convergent provisioner proves it has no membership edges.
        for command in ("SELECT", "INSERT", "UPDATE", "DELETE"):
            suffix = command.lower()
            if command == "INSERT":
                clause = "WITH CHECK (current_user = 'youtab_memory_maintenance')"
            elif command == "UPDATE":
                clause = (
                    "USING (current_user = 'youtab_memory_maintenance') "
                    "WITH CHECK (current_user = 'youtab_memory_maintenance')"
                )
            else:
                clause = "USING (current_user = 'youtab_memory_maintenance')"
            op.execute(
                f"CREATE POLICY {table}_maintenance_{suffix} ON {table} "
                f"FOR {command} TO youtab_memory_maintenance {clause}"
            )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return
    populated: list[str] = []
    protected_tables = (*_TABLES, _AUTHORITY_TABLE)
    for table in protected_tables:
        # PostgreSQL's FORCE RLS correctly constrains the table-owning
        # migrator, so it cannot inspect row existence while FORCE remains
        # active.  Relax FORCE only inside this transactional downgrade;
        # PostgreSQL holds the DDL lock and a refusal rolls the transaction
        # back, leaving serving sessions under the original enforcement.  The
        # authority table is part of this refusal because retained principal
        # and grant evidence is sensitive even without a canonical child row.
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        if bind.scalar(sa.text(f"SELECT EXISTS (SELECT 1 FROM {table})")):  # noqa: S608
            populated.append(table)
    if populated:
        raise RuntimeError(
            "0096 downgrade refused: protected Memory or authority evidence exists in "
            + ", ".join(populated)
        )
    for table in reversed(_TABLES):
        for family in ("maintenance", "principal"):
            for command in ("select", "insert", "update", "delete"):
                op.execute(f"DROP POLICY IF EXISTS {table}_{family}_{command} ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    op.execute(
        "DROP POLICY IF EXISTS memory_authority_decisions_maintenance_read "
        f"ON {_AUTHORITY_TABLE}"
    )
    op.execute(
        "DROP POLICY IF EXISTS memory_authority_decisions_principal_insert "
        f"ON {_AUTHORITY_TABLE}"
    )
    op.execute(
        "DROP POLICY IF EXISTS memory_authority_decisions_principal_read " f"ON {_AUTHORITY_TABLE}"
    )
    op.execute(f"ALTER TABLE {_AUTHORITY_TABLE} NO FORCE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {_AUTHORITY_TABLE} DISABLE ROW LEVEL SECURITY")
