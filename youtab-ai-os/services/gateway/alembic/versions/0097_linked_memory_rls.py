"""Enforce PostgreSQL isolation for linked and derived Memory data.

Revision ID: 0097_linked_memory_rls
Revises: 0096_principal_memory_rls

The canonical rows protected by 0096 remain the visibility authority.  This
revision makes every linked row follow its visible parent instead of trusting
request code to remember the same join.  It intentionally preserves the base
tables and all durable content; RLS changes authority, never retention.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0097_linked_memory_rls"
down_revision = "0096_principal_memory_rls"
branch_labels = None
depends_on = None

_CANONICAL_KINDS = {
    "episodic": "memory_episodic",
    "reflective": "memory_reflective",
    "short_term": "memory_short_term",
    "semantic": "memory_semantic",
    "procedural": "memory_procedural",
}

_RLS_TABLES = (
    "memory_preference",
    "memory_emotional_contextual",
    "memory_supersession",
    "memory_reflection_grant_consumptions",
    "memory_embedding_identity",
    "memory_artifact",
    "memory_engineering",
    "memory_temporal",
    "memory_project_assignment",
    "memory_lineage_edge",
    "memory_reflection_link",
    "memory_entities",
    "memory_relational_evolution",
    "memory_audit",
    "memory_outbox",
)

_MAINTENANCE_ONLY_TABLES = (
    "memory_graph_projection",
    "memory_consolidation_cursor",
    "memory_consolidation_provenance",
    "memory_learning_stage",
    "memory_compaction_audit",
    "memory_embedding_reindex_cursor",
    "memory_legacy_backfill_state",
    "memory_legacy_ownership_quarantine",
    "memory_records",
)


def _visible_parent(*, id_sql: str, tenant_sql: str, kind_sql: str | None = None) -> str:
    alternatives = []
    for kind, table in _CANONICAL_KINDS.items():
        kind_guard = f"{kind_sql} = '{kind}' AND " if kind_sql else ""
        alternatives.append(
            f"({kind_guard}EXISTS (SELECT 1 FROM {table} p "  # noqa: S608
            f"WHERE p.id = {id_sql} AND p.tenant_id = {tenant_sql}))"
        )
    return "(" + " OR ".join(alternatives) + ")"


def _writable_parent(*, id_sql: str, tenant_sql: str, kind_sql: str | None = None) -> str:
    alternatives = []
    for kind, table in _CANONICAL_KINDS.items():
        kind_guard = f"{kind_sql} = '{kind}' AND " if kind_sql else ""
        alternatives.append(
            f"({kind_guard}EXISTS (SELECT 1 FROM {table} p "  # noqa: S608
            f"WHERE p.id = {id_sql} AND p.tenant_id = {tenant_sql} AND "
            "((p.user_id IS NOT NULL AND p.user_id = "
            "NULLIF(current_setting('youtab.user_id', true), '') AND "
            "(p.agent_id IS NULL OR p.agent_id = "
            "NULLIF(current_setting('youtab.agent_id', true), ''))) OR "
            "(p.user_id IS NULL AND p.agent_id IS NOT NULL AND p.agent_id = "
            "NULLIF(current_setting('youtab.agent_id', true), '')))))"
        )
    return "(" + " OR ".join(alternatives) + ")"


def _principal(table: str, *, user: str = "user_id", workspace: str | None = None) -> str:
    workspace_branch = ""
    if workspace:
        workspace_branch = f"""
          OR ({table}.{workspace} IS NOT NULL
              AND {table}.{workspace} = NULLIF(current_setting('youtab.workspace_id', true), '')
              AND EXISTS (
                SELECT 1 FROM workspace_memberships wm
                JOIN workspaces w ON w.id = wm.workspace_id AND w.tenant_id = wm.tenant_id
                WHERE wm.tenant_id = {table}.tenant_id
                  AND wm.workspace_id = {table}.{workspace}
                  AND wm.user_id = NULLIF(current_setting('youtab.user_id', true), '')
                  AND wm.state = 'active' AND w.state = 'active'))
        """  # noqa: S608 -- identifiers are closed migration constants.
    return f"""
      ({table}.tenant_id = current_setting('youtab.tenant_id', true)
       AND (({table}.{user} IS NOT NULL
             AND {table}.{user} = NULLIF(current_setting('youtab.user_id', true), ''))
            OR ({table}.{user} IS NULL
                AND NULLIF(current_setting('youtab.user_id', true), '') IS NULL)
            {workspace_branch}))
    """


def _principal_write(table: str, *, workspace: str | None = None) -> str:
    workspace_guard = ""
    if workspace:
        workspace_guard = f"""
          AND ({table}.{workspace} IS NULL OR (
            {table}.{workspace} = NULLIF(current_setting('youtab.workspace_id', true), '')
            AND EXISTS (
              SELECT 1 FROM workspace_memberships wm
              JOIN workspaces w ON w.id = wm.workspace_id AND w.tenant_id = wm.tenant_id
              WHERE wm.tenant_id = {table}.tenant_id
                AND wm.workspace_id = {table}.{workspace}
                AND wm.user_id = NULLIF(current_setting('youtab.user_id', true), '')
                AND wm.state = 'active' AND w.state = 'active')))
        """  # noqa: S608 -- identifiers are closed migration constants.
    return f"""
      ({table}.tenant_id = current_setting('youtab.tenant_id', true)
       AND {table}.user_id = NULLIF(current_setting('youtab.user_id', true), '')
       {workspace_guard})
    """


def _install(table: str, predicate: str, *, insert_predicate: str | None = None) -> None:
    write_predicate = insert_predicate or predicate
    op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
    op.execute(f"CREATE POLICY {table}_linked_select ON {table} " f"FOR SELECT USING ({predicate})")
    op.execute(
        f"CREATE POLICY {table}_linked_insert ON {table} "
        f"FOR INSERT WITH CHECK ({write_predicate})"
    )
    op.execute(
        f"CREATE POLICY {table}_linked_update ON {table} "
        f"FOR UPDATE USING ({write_predicate}) WITH CHECK ({write_predicate})"
    )
    op.execute(
        f"CREATE POLICY {table}_linked_delete ON {table} " f"FOR DELETE USING ({write_predicate})"
    )
    # Keep governed worker capability, but never let a broad ALL policy blur
    # read authority into mutation authority.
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


def _maintenance_only(table: str, privileges: str) -> None:
    bind = op.get_bind()
    if bind.scalar(sa.text("SELECT 1 FROM pg_roles WHERE rolname='youtab_app_runtime'")):
        op.execute(f"REVOKE ALL PRIVILEGES ON TABLE {table} FROM youtab_app_runtime")
    if bind.scalar(sa.text("SELECT 1 FROM pg_roles WHERE rolname='youtab_memory_maintenance'")):
        op.execute(f"GRANT {privileges} ON TABLE {table} TO youtab_memory_maintenance")


def _writable_entity(*, id_sql: str, tenant_sql: str) -> str:
    return f"""
      EXISTS (
        SELECT 1 FROM memory_entities e
        WHERE e.id = {id_sql} AND e.tenant_id = {tenant_sql}
          AND ((e.owner_user_id IS NOT NULL AND e.owner_user_id =
                   NULLIF(current_setting('youtab.user_id', true), ''))
               OR (e.owner_user_id IS NULL AND e.owner_agent_id IS NOT NULL
                   AND e.owner_agent_id =
                       NULLIF(current_setting('youtab.agent_id', true), ''))
               OR EXISTS (
                 SELECT 1 FROM memory_semantic s
                 WHERE s.tenant_id = e.tenant_id
                   AND (s.subject_id = e.id OR s.object_id = e.id)
                   AND ((s.user_id IS NOT NULL AND s.user_id =
                            NULLIF(current_setting('youtab.user_id', true), ''))
                        OR (s.user_id IS NULL AND s.agent_id IS NOT NULL
                            AND s.agent_id =
                                NULLIF(current_setting('youtab.agent_id', true), ''))))))
    """  # noqa: S608 -- expressions are closed migration constants.


def _install_global_canonical_identity() -> None:
    # 0096 FORCE RLS constrains the table-owning NOBYPASSRLS migrator. Hold an
    # ACCESS EXCLUSIVE lock while FORCE is relaxed so no serving transaction
    # can observe or write through the temporary state. PostgreSQL transactional
    # DDL restores FORCE automatically if backfill/uniqueness fails.
    for table in _CANONICAL_KINDS.values():
        op.execute(f"LOCK TABLE {table} IN ACCESS EXCLUSIVE MODE")
    for table in _CANONICAL_KINDS.values():
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
    op.create_table(
        "memory_canonical_identity",
        sa.Column("memory_id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("memory_kind", sa.String(), nullable=False),
        sa.CheckConstraint(
            "memory_kind IN ('episodic','reflective','short_term','semantic','procedural')",
            name="ck_memory_canonical_identity_kind",
        ),
    )
    op.create_index(
        "ix_memory_canonical_identity_tenant_id",
        "memory_canonical_identity",
        ["tenant_id"],
    )
    # The primary key is the authority invariant: a collision across kinds or
    # tenants aborts migration instead of making a kindless link ambiguous.
    union = " UNION ALL ".join(
        f"SELECT id, tenant_id, '{kind}' FROM {table}"  # noqa: S608
        for kind, table in _CANONICAL_KINDS.items()
    )
    op.execute("INSERT INTO memory_canonical_identity (memory_id,tenant_id,memory_kind) " + union)
    op.execute(
        """
        CREATE FUNCTION youtab_sync_memory_canonical_identity()
        RETURNS trigger
        LANGUAGE plpgsql
        SECURITY DEFINER
        SET search_path = pg_catalog, public
        AS $$
        BEGIN
          IF TG_OP = 'DELETE' OR
             (TG_OP = 'UPDATE' AND
              (OLD.id IS DISTINCT FROM NEW.id OR OLD.tenant_id IS DISTINCT FROM NEW.tenant_id))
          THEN
            EXECUTE format(
              'DELETE FROM %I.memory_canonical_identity '
              'WHERE memory_id = $1 AND tenant_id = $2 AND memory_kind = $3',
              TG_TABLE_SCHEMA
            ) USING OLD.id, OLD.tenant_id, TG_ARGV[0];
          END IF;
          IF TG_OP = 'INSERT' OR
             (TG_OP = 'UPDATE' AND
              (OLD.id IS DISTINCT FROM NEW.id OR OLD.tenant_id IS DISTINCT FROM NEW.tenant_id))
          THEN
            EXECUTE format(
              'INSERT INTO %I.memory_canonical_identity'
              '(memory_id,tenant_id,memory_kind) VALUES ($1,$2,$3)',
              TG_TABLE_SCHEMA
            ) USING NEW.id, NEW.tenant_id, TG_ARGV[0];
          END IF;
          RETURN CASE WHEN TG_OP = 'DELETE' THEN OLD ELSE NEW END;
        END
        $$
        """
    )
    for kind, table in _CANONICAL_KINDS.items():
        op.execute(
            f"CREATE TRIGGER {table}_global_identity "
            f"AFTER INSERT OR UPDATE OF id, tenant_id OR DELETE ON {table} "
            f"FOR EACH ROW EXECUTE FUNCTION youtab_sync_memory_canonical_identity('{kind}')"
        )
    for table in _CANONICAL_KINDS.values():
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
    _maintenance_only("memory_canonical_identity", "SELECT")


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    _install_global_canonical_identity()

    # 0096 owns authority policies. 0097 only converges the exact maintenance
    # grant so no stale fleet ACL can manufacture authority evidence.
    op.execute(
        "REVOKE INSERT, UPDATE, DELETE ON TABLE memory_authority_decisions "
        "FROM youtab_memory_maintenance"
    )
    op.execute("GRANT SELECT ON TABLE memory_authority_decisions TO youtab_memory_maintenance")

    # New entities need a creation-time principal before their semantic parent
    # exists. Existing entities remain reachable through every authorized
    # semantic parent, so no lossy ownership backfill or deduplication occurs.
    op.add_column("memory_entities", sa.Column("owner_user_id", sa.String(), nullable=True))
    op.add_column("memory_entities", sa.Column("owner_agent_id", sa.String(), nullable=True))
    op.add_column("memory_entities", sa.Column("workspace_id", sa.String(), nullable=True))
    op.create_index("ix_memory_entities_owner_user_id", "memory_entities", ["owner_user_id"])
    op.create_index("ix_memory_entities_owner_agent_id", "memory_entities", ["owner_agent_id"])
    op.create_index("ix_memory_entities_workspace_id", "memory_entities", ["workspace_id"])

    # Directly-owned cognitive overlays.
    for table in ("memory_preference", "memory_emotional_contextual"):
        _install(table, _principal(table))
    _install(
        "memory_supersession",
        _principal("memory_supersession", workspace="workspace_id"),
        insert_predicate=_principal_write("memory_supersession", workspace="workspace_id"),
    )
    _install(
        "memory_reflection_grant_consumptions",
        _principal("memory_reflection_grant_consumptions", workspace="workspace_id"),
        insert_predicate=_principal_write(
            "memory_reflection_grant_consumptions", workspace="workspace_id"
        ),
    )

    embedding_parent = _visible_parent(
        id_sql="memory_embedding_identity.object_id",
        tenant_sql="memory_embedding_identity.tenant_id",
        kind_sql="memory_embedding_identity.object_kind",
    )
    _install(
        "memory_embedding_identity",
        embedding_parent,
        insert_predicate=_writable_parent(
            id_sql="memory_embedding_identity.object_id",
            tenant_sql="memory_embedding_identity.tenant_id",
            kind_sql="memory_embedding_identity.object_kind",
        ),
    )

    artifact_parent = _visible_parent(
        id_sql="memory_artifact.memory_id", tenant_sql="memory_artifact.tenant_id"
    )
    _install(
        "memory_artifact",
        artifact_parent,
        insert_predicate=_writable_parent(
            id_sql="memory_artifact.memory_id", tenant_sql="memory_artifact.tenant_id"
        ),
    )
    for table in ("memory_engineering", "memory_temporal", "memory_project_assignment"):
        _install(
            table,
            _visible_parent(id_sql=f"{table}.memory_id", tenant_sql=f"{table}.tenant_id"),
            insert_predicate=_writable_parent(
                id_sql=f"{table}.memory_id", tenant_sql=f"{table}.tenant_id"
            ),
        )

    source_visible = _visible_parent(
        id_sql="memory_lineage_edge.source_id", tenant_sql="memory_lineage_edge.tenant_id"
    )
    consumer_visible = _visible_parent(
        id_sql="memory_lineage_edge.consumer_id", tenant_sql="memory_lineage_edge.tenant_id"
    )
    _install(
        "memory_lineage_edge",
        f"{source_visible} AND {consumer_visible}",
        insert_predicate=(
            _writable_parent(
                id_sql="memory_lineage_edge.source_id",
                tenant_sql="memory_lineage_edge.tenant_id",
            )
            + " AND "
            + _writable_parent(
                id_sql="memory_lineage_edge.consumer_id",
                tenant_sql="memory_lineage_edge.tenant_id",
            )
        ),
    )

    reflection_source = _visible_parent(
        id_sql="memory_reflection_link.source_memory_id",
        tenant_sql="memory_reflection_link.tenant_id",
    )
    reflection_target = (
        "EXISTS (SELECT 1 FROM memory_reflective p "
        "WHERE p.id = memory_reflection_link.reflection_id "
        "AND p.tenant_id = memory_reflection_link.tenant_id)"
    )
    _install(
        "memory_reflection_link",
        f"{reflection_source} AND {reflection_target}",
        insert_predicate=(
            _writable_parent(
                id_sql="memory_reflection_link.source_memory_id",
                tenant_sql="memory_reflection_link.tenant_id",
            )
            + " AND "
            + _writable_parent(
                id_sql="memory_reflection_link.reflection_id",
                tenant_sql="memory_reflection_link.tenant_id",
                kind_sql="'reflective'",
            )
        ),
    )

    # Entity visibility is inherited from either its creation authority or any
    # visible semantic fact. The latter preserves legitimate sharing when one
    # concept participates in facts owned by several authorized principals.
    entity_visible = """
      (memory_entities.tenant_id = current_setting('youtab.tenant_id', true)
       AND (((memory_entities.owner_user_id IS NOT NULL
              AND memory_entities.owner_user_id =
                  NULLIF(current_setting('youtab.user_id', true), ''))
             OR (memory_entities.owner_user_id IS NULL
                 AND memory_entities.owner_agent_id IS NOT NULL
                 AND memory_entities.owner_agent_id =
                     NULLIF(current_setting('youtab.agent_id', true), ''))
             OR (memory_entities.workspace_id IS NOT NULL
                 AND memory_entities.workspace_id =
                     NULLIF(current_setting('youtab.workspace_id', true), '')
                 AND EXISTS (
                   SELECT 1 FROM workspace_memberships wm
                   JOIN workspaces w
                     ON w.id = wm.workspace_id AND w.tenant_id = wm.tenant_id
                   WHERE wm.tenant_id = memory_entities.tenant_id
                     AND wm.workspace_id = memory_entities.workspace_id
                     AND wm.user_id =
                         NULLIF(current_setting('youtab.user_id', true), '')
                     AND wm.state = 'active' AND w.state = 'active')))
            OR EXISTS (
              SELECT 1 FROM memory_semantic s
              WHERE s.tenant_id = memory_entities.tenant_id
                AND (s.subject_id = memory_entities.id OR s.object_id = memory_entities.id))))
    """
    entity_insert = """
      (memory_entities.tenant_id = current_setting('youtab.tenant_id', true)
       AND ((memory_entities.owner_user_id IS NOT NULL
             AND memory_entities.owner_user_id =
                 NULLIF(current_setting('youtab.user_id', true), '')
             AND (memory_entities.workspace_id IS NULL OR (
               memory_entities.workspace_id =
                   NULLIF(current_setting('youtab.workspace_id', true), '')
               AND EXISTS (
                 SELECT 1 FROM workspace_memberships wm
                 JOIN workspaces w
                   ON w.id = wm.workspace_id AND w.tenant_id = wm.tenant_id
                 WHERE wm.tenant_id = memory_entities.tenant_id
                   AND wm.workspace_id = memory_entities.workspace_id
                   AND wm.user_id =
                       NULLIF(current_setting('youtab.user_id', true), '')
                   AND wm.state = 'active' AND w.state = 'active'))))
            OR (memory_entities.owner_user_id IS NULL
                AND memory_entities.owner_agent_id IS NOT NULL
                AND memory_entities.owner_agent_id =
                    NULLIF(current_setting('youtab.agent_id', true), ''))))
    """
    _install("memory_entities", entity_visible, insert_predicate=entity_insert)

    relational_visible = (
        "EXISTS (SELECT 1 FROM memory_entities e WHERE e.id = "
        "memory_relational_evolution.subject_entity_id AND e.tenant_id = "
        "memory_relational_evolution.tenant_id) AND EXISTS (SELECT 1 FROM "
        "memory_entities e WHERE e.id = memory_relational_evolution.object_entity_id "
        "AND e.tenant_id = memory_relational_evolution.tenant_id)"
    )
    _install(
        "memory_relational_evolution",
        relational_visible,
        insert_predicate=(
            _writable_entity(
                id_sql="memory_relational_evolution.subject_entity_id",
                tenant_sql="memory_relational_evolution.tenant_id",
            )
            + " AND "
            + _writable_entity(
                id_sql="memory_relational_evolution.object_entity_id",
                tenant_sql="memory_relational_evolution.tenant_id",
            )
        ),
    )

    # Consolidation provenance and learning stages are written only by the
    # dedicated maintenance worker; request traffic receives no base access.

    audit_visible = (
        "EXISTS (SELECT 1 FROM memory_authority_decisions d "
        "WHERE d.id = memory_audit.authority_decision_id "
        "AND d.tenant_id = memory_audit.tenant_id)"
    )
    audit_writable = audit_visible[:-1] + (
        " AND d.actor_id = COALESCE(NULLIF(current_setting('youtab.user_id', true), ''), "
        "NULLIF(current_setting('youtab.agent_id', true), '')))"
    )
    _install("memory_audit", audit_visible, insert_predicate=audit_writable)
    outbox_visible = (
        "EXISTS (SELECT 1 FROM memory_authority_decisions d "
        "WHERE d.id = memory_outbox.authority_decision_id "
        "AND d.tenant_id = memory_outbox.tenant_id)"
    )
    outbox_writable = outbox_visible[:-1] + (
        " AND d.actor_id = COALESCE(NULLIF(current_setting('youtab.user_id', true), ''), "
        "NULLIF(current_setting('youtab.agent_id', true), '')))"
    )
    _install(
        "memory_outbox",
        outbox_visible,
        insert_predicate=outbox_writable,
    )
    if bind.scalar(sa.text("SELECT 1 FROM pg_roles WHERE rolname='youtab_app_runtime'")):
        op.execute("REVOKE SELECT, UPDATE, DELETE ON TABLE memory_outbox FROM youtab_app_runtime")
        op.execute("GRANT INSERT ON TABLE memory_outbox TO youtab_app_runtime")

    _maintenance_only("memory_graph_projection", "SELECT, INSERT, DELETE")
    _maintenance_only("memory_consolidation_cursor", "SELECT, INSERT, UPDATE")
    _maintenance_only("memory_consolidation_provenance", "SELECT, INSERT")
    _maintenance_only("memory_learning_stage", "SELECT, INSERT, UPDATE")
    _maintenance_only("memory_compaction_audit", "SELECT, INSERT")
    _maintenance_only("memory_embedding_reindex_cursor", "SELECT, INSERT, UPDATE")
    _maintenance_only("memory_legacy_backfill_state", "SELECT, INSERT, UPDATE")
    _maintenance_only("memory_legacy_ownership_quarantine", "SELECT, INSERT")

    # This legacy table has no trustworthy tenant ownership.  It cannot be
    # made safe with a guessed tenant predicate, so request traffic loses base
    # access while the exact maintenance identity retains migration access.
    _maintenance_only("memory_records", "SELECT")


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return
    for table in _RLS_TABLES:
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
    populated = [
        table
        for table in (*_RLS_TABLES, *_MAINTENANCE_ONLY_TABLES, "memory_canonical_identity")
        if bind.scalar(sa.text(f"SELECT EXISTS (SELECT 1 FROM {table})"))  # noqa: S608
    ]
    if populated:
        raise RuntimeError(
            "0097 downgrade refused: protected linked Memory exists in " + ", ".join(populated)
        )

    for table in reversed(_RLS_TABLES):
        for family in ("maintenance", "linked"):
            for command in ("select", "insert", "update", "delete"):
                op.execute(f"DROP POLICY IF EXISTS {table}_{family}_{command} ON {table}")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    for _kind, table in _CANONICAL_KINDS.items():
        op.execute(f"DROP TRIGGER IF EXISTS {table}_global_identity ON {table}")
    op.execute("DROP FUNCTION IF EXISTS youtab_sync_memory_canonical_identity()")
    op.drop_table("memory_canonical_identity")
    op.drop_index("ix_memory_entities_workspace_id", table_name="memory_entities")
    op.drop_index("ix_memory_entities_owner_agent_id", table_name="memory_entities")
    op.drop_index("ix_memory_entities_owner_user_id", table_name="memory_entities")
    op.drop_column("memory_entities", "workspace_id")
    op.drop_column("memory_entities", "owner_agent_id")
    op.drop_column("memory_entities", "owner_user_id")

    # Restore only the pre-0097 request grants. Authority maintenance remains
    # SELECT-only because that is the 0096 contract.
    if bind.scalar(sa.text("SELECT 1 FROM pg_roles WHERE rolname='youtab_app_runtime'")):
        for table in _MAINTENANCE_ONLY_TABLES:
            op.execute(
                f"GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE {table} " "TO youtab_app_runtime"
            )
        op.execute(
            "GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE memory_outbox TO youtab_app_runtime"
        )
