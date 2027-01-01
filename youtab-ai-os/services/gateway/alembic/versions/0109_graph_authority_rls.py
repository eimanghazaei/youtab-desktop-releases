"""Enforce principal-aware PostgreSQL RLS across the Knowledge Fabric.

Revision ID: 0109_graph_authority_rls
Revises: 0108_agent_session_runs

The runtime role is never an authority source.  Every policy consumes only
transaction-local, server-authenticated tenant/owner coordinates and canonical
domain/grant rows.  Grant source ownership is denormalized by a guarded trigger
to keep domain/grant policies acyclic; it is a projection of the canonical
domain tuple, never caller-supplied authority.

This revision and the constructor-bound PostgreSQL adapters establish the DB
enforcement boundary.  They do not activate a production Knowledge route:
activation belongs to the future canonical composition root, which must build
each adapter from its server-authenticated ``KnowledgeDomainScope``.  No
request-derived fallback exists in this revision.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0109_graph_authority_rls"
down_revision = "0108_agent_session_runs"
branch_labels = None
depends_on = None

_TABLES = (
    "knowledge_domain",
    "knowledge_sharing_grant",
    "knowledge_graph_node",
    "knowledge_graph_edge",
    "knowledge_sync_event",
    "knowledge_audit_event",
)
_GRAPH_TABLES = ("knowledge_graph_node", "knowledge_graph_edge")
_SOURCE_OWNER_COLUMNS = (
    "source_owner_type",
    "source_organization_id",
    "source_user_id",
    "source_project_id",
    "source_agent_id",
)


def _setting(name: str) -> str:
    return f"NULLIF(current_setting('youtab.{name}', true), '')"


def _authenticated() -> str:
    tenant = _setting("tenant_id")
    owner_type = _setting("owner_type")
    user = _setting("user_id")
    agent = _setting("agent_id")
    return f"""
        ({tenant} IS NOT NULL
         AND {owner_type} IN ('simorgh', 'agent', 'owner_memory')
         AND (({owner_type} = 'agent' AND {agent} IS NOT NULL)
              OR ({owner_type} = 'owner_memory' AND {user} IS NOT NULL)
              OR {owner_type} = 'simorgh'))
    """


def _owner_tuple(
    *,
    tenant: str,
    owner_type: str,
    organization: str,
    user: str,
    project: str,
    agent: str,
) -> str:
    return f"""
        ({_authenticated()}
         AND {tenant} = {_setting('tenant_id')}
         AND {owner_type} = {_setting('owner_type')}
         AND {organization} IS NOT DISTINCT FROM {_setting('organization_id')}
         AND {user} IS NOT DISTINCT FROM {_setting('user_id')}
         AND {project} IS NOT DISTINCT FROM {_setting('project_id')}
         AND {agent} IS NOT DISTINCT FROM {_setting('agent_id')})
    """


def _domain_owner(alias: str) -> str:
    return _owner_tuple(
        tenant=f"{alias}.tenant_id",
        owner_type=f"{alias}.owner_type",
        organization=f"{alias}.organization_id",
        user=f"{alias}.user_id",
        project=f"{alias}.project_id",
        agent=f"{alias}.agent_id",
    )


def _grant_source_owner(alias: str) -> str:
    return _owner_tuple(
        tenant=f"{alias}.tenant_id",
        owner_type=f"{alias}.source_owner_type",
        organization=f"{alias}.source_organization_id",
        user=f"{alias}.source_user_id",
        project=f"{alias}.source_project_id",
        agent=f"{alias}.source_agent_id",
    )


def _grant_reader(alias: str) -> str:
    """Match the application sharing contract without widening cross-owner scope."""

    return f"""
        ({_authenticated()}
         AND {alias}.tenant_id = {_setting('tenant_id')}
         AND {alias}.revoked_at IS NULL
         AND ({alias}.expires_at IS NULL OR {alias}.expires_at > CURRENT_TIMESTAMP)
         AND (
           {alias}.scope = 'tenant'
           OR ({alias}.scope = 'simorgh_shared'
               AND {_setting('owner_type')} = 'simorgh')
           OR ({alias}.scope = 'selected_agents'
               AND {_setting('owner_type')} = 'agent'
               AND {alias}.grantee_agent_id = {_setting('agent_id')}
               AND {alias}.source_organization_id IS NOT DISTINCT FROM
                   {_setting('organization_id')}
               AND {alias}.source_user_id IS NOT DISTINCT FROM {_setting('user_id')}
               AND {alias}.source_project_id IS NOT DISTINCT FROM {_setting('project_id')})
           OR ({alias}.scope = 'project'
               AND {_setting('project_id')} IS NOT NULL
               AND {alias}.grantee_project_id = {_setting('project_id')}
               AND {alias}.source_organization_id IS NOT DISTINCT FROM
                   {_setting('organization_id')})
           OR {alias}.scope = 'global'
         ))
    """


def _domain_read(alias: str) -> str:
    return f"""
        ({_domain_owner(alias)} OR EXISTS (
          SELECT 1 FROM knowledge_sharing_grant graph_grant
          WHERE graph_grant.source_domain_id = {alias}.domain_id
            AND graph_grant.tenant_id = {alias}.tenant_id
            AND graph_grant.scope = {alias}.sharing_scope
            AND {_grant_reader('graph_grant')}
        ))
    """  # noqa: S608 -- alias is selected only from closed migration identifiers.


def _linked_domain(*, table: str, domain_column: str, writable: bool) -> str:
    access = _domain_owner("graph_domain") if writable else _domain_read("graph_domain")
    return f"""
        EXISTS (
          SELECT 1 FROM knowledge_domain graph_domain
          WHERE graph_domain.domain_id = {table}.{domain_column}
            AND graph_domain.tenant_id = {table}.tenant_id
            AND graph_domain.lifecycle_state = 'active'
            AND {access}
        )
    """  # noqa: S608 -- identifiers are closed migration constants.


def _graph_domain(*, table: str, writable: bool) -> str:
    access = _domain_owner("graph_domain") if writable else _domain_read("graph_domain")
    return f"""
        EXISTS (
          SELECT 1 FROM knowledge_domain graph_domain
          WHERE graph_domain.domain_id = {table}.domain_id
            AND graph_domain.tenant_id = {table}.tenant_id
            AND graph_domain.graph_namespace = {table}.graph_namespace
            AND graph_domain.lifecycle_state = 'active'
            AND {access}
        )
    """  # noqa: S608 -- table is selected only from _GRAPH_TABLES.


def _audit_actor(alias: str) -> str:
    return f"""
        ({_authenticated()}
         AND {alias}.tenant_id = {_setting('tenant_id')}
         AND ({alias}.actor_owner_type IS NULL
              OR {alias}.actor_owner_type = {_setting('owner_type')})
         AND {alias}.actor_user_id IS NOT DISTINCT FROM {_setting('user_id')}
         AND {alias}.actor_agent_id IS NOT DISTINCT FROM {_setting('agent_id')})
    """


def _assert_runtime_nobypassrls(bind: sa.Connection) -> None:
    row = bind.execute(
        sa.text("SELECT rolsuper, rolbypassrls FROM pg_roles " "WHERE rolname='youtab_app_runtime'")
    ).one_or_none()
    if row is not None and (row.rolsuper or row.rolbypassrls):
        raise RuntimeError("0109 refused: youtab_app_runtime must be NOSUPERUSER NOBYPASSRLS")


def _refuse_invalid_existing_rows(bind: sa.Connection) -> None:
    orphans = bind.scalar(
        sa.text(
            "SELECT count(*) FROM knowledge_sharing_grant g "
            "LEFT JOIN knowledge_domain d ON d.domain_id=g.source_domain_id "
            "AND d.tenant_id=g.tenant_id WHERE d.domain_id IS NULL"
        )
    )
    if orphans:
        raise RuntimeError(
            f"0109 refused: {orphans} sharing grant row(s) lack a canonical source domain"
        )
    for table in _GRAPH_TABLES:
        invalid = bind.scalar(
            sa.text(
                f"SELECT count(*) FROM {table} row "  # noqa: S608
                "LEFT JOIN knowledge_domain d ON d.domain_id=row.domain_id "
                "AND d.tenant_id=row.tenant_id "
                "AND d.graph_namespace=row.graph_namespace "
                "WHERE d.domain_id IS NULL"
            )
        )
        if invalid:
            raise RuntimeError(
                f"0109 refused: {invalid} {table} row(s) mismatch their canonical domain"
            )
    for table, columns in (
        ("knowledge_sync_event", ("origin_domain_id", "current_domain_id")),
        ("knowledge_audit_event", ("source_domain_id",)),
    ):
        for column in columns:
            null_ok = (
                "row.source_domain_id IS NOT NULL AND" if table == "knowledge_audit_event" else ""
            )
            invalid = bind.scalar(
                sa.text(
                    f"SELECT count(*) FROM {table} row WHERE {null_ok} NOT EXISTS ("  # noqa: S608
                    f"SELECT 1 FROM knowledge_domain d WHERE d.domain_id=row.{column} "
                    "AND d.tenant_id=row.tenant_id)"
                )
            )
            if invalid:
                raise RuntimeError(
                    f"0109 refused: {invalid} {table}.{column} row(s) lack a canonical domain"
                )


def _install(
    table: str, *, select: str, insert: str, update: str | None = None, delete: str | None = None
) -> None:
    op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
    op.execute(f"CREATE POLICY {table}_principal_select ON {table} FOR SELECT USING ({select})")
    op.execute(
        f"CREATE POLICY {table}_principal_insert ON {table} FOR INSERT WITH CHECK ({insert})"
    )
    if update is not None:
        op.execute(
            f"CREATE POLICY {table}_principal_update ON {table} FOR UPDATE "
            f"USING ({update}) WITH CHECK ({update})"
        )
    if delete is not None:
        op.execute(f"CREATE POLICY {table}_principal_delete ON {table} FOR DELETE USING ({delete})")


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return
    _assert_runtime_nobypassrls(bind)
    _refuse_invalid_existing_rows(bind)

    op.add_column(
        "knowledge_sharing_grant",
        sa.Column("source_owner_type", sa.String(length=16), nullable=True),
    )
    grant_columns = {
        column["name"] for column in sa.inspect(bind).get_columns("knowledge_sharing_grant")
    }
    if "expires_at" not in grant_columns:
        op.add_column(
            "knowledge_sharing_grant",
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        )
    for column in _SOURCE_OWNER_COLUMNS[1:]:
        op.add_column(
            "knowledge_sharing_grant",
            sa.Column(column, sa.String(length=64), nullable=True),
        )
    op.execute(
        """
        UPDATE knowledge_sharing_grant g SET
          source_owner_type=d.owner_type,
          source_organization_id=d.organization_id,
          source_user_id=d.user_id,
          source_project_id=d.project_id,
          source_agent_id=d.agent_id
        FROM knowledge_domain d
        WHERE d.domain_id=g.source_domain_id AND d.tenant_id=g.tenant_id
        """
    )
    op.alter_column(
        "knowledge_sharing_grant",
        "source_owner_type",
        existing_type=sa.String(length=16),
        nullable=False,
    )

    op.execute(
        """
        CREATE FUNCTION youtab_bind_knowledge_grant_source() RETURNS trigger
        LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
        DECLARE source knowledge_domain%ROWTYPE;
        BEGIN
          SELECT * INTO source FROM knowledge_domain
          WHERE domain_id=NEW.source_domain_id AND tenant_id=NEW.tenant_id;
          IF NOT FOUND THEN
            RAISE EXCEPTION 'knowledge grant source domain is unavailable';
          END IF;
          NEW.source_owner_type := source.owner_type;
          NEW.source_organization_id := source.organization_id;
          NEW.source_user_id := source.user_id;
          NEW.source_project_id := source.project_id;
          NEW.source_agent_id := source.agent_id;
          RETURN NEW;
        END $$
        """
    )
    op.execute(
        """
        CREATE FUNCTION youtab_guard_knowledge_grant_identity() RETURNS trigger
        LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
        BEGIN
          IF ROW(NEW.grant_id, NEW.source_domain_id, NEW.tenant_id, NEW.scope,
                 NEW.grantee_agent_id, NEW.grantee_project_id, NEW.expires_at,
                 NEW.source_owner_type, NEW.source_organization_id,
                 NEW.source_user_id, NEW.source_project_id, NEW.source_agent_id)
             IS DISTINCT FROM
             ROW(OLD.grant_id, OLD.source_domain_id, OLD.tenant_id, OLD.scope,
                 OLD.grantee_agent_id, OLD.grantee_project_id, OLD.expires_at,
                 OLD.source_owner_type, OLD.source_organization_id,
                 OLD.source_user_id, OLD.source_project_id, OLD.source_agent_id) THEN
            RAISE EXCEPTION 'knowledge grant identity is immutable; revoke and replace';
          END IF;
          RETURN NEW;
        END $$
        """
    )
    op.execute(
        "CREATE TRIGGER knowledge_grant_bind_source BEFORE INSERT ON "
        "knowledge_sharing_grant FOR EACH ROW EXECUTE FUNCTION "
        "youtab_bind_knowledge_grant_source()"
    )
    op.execute(
        "CREATE TRIGGER knowledge_grant_immutable_identity BEFORE UPDATE ON "
        "knowledge_sharing_grant FOR EACH ROW EXECUTE FUNCTION "
        "youtab_guard_knowledge_grant_identity()"
    )
    op.execute(
        """
        CREATE FUNCTION youtab_guard_knowledge_domain_identity() RETURNS trigger
        LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
        BEGIN
          IF ROW(NEW.domain_id, NEW.owner_type, NEW.tenant_id, NEW.organization_id,
                 NEW.user_id, NEW.project_id, NEW.agent_id, NEW.graph_namespace,
                 NEW.vector_namespace)
             IS DISTINCT FROM
             ROW(OLD.domain_id, OLD.owner_type, OLD.tenant_id, OLD.organization_id,
                 OLD.user_id, OLD.project_id, OLD.agent_id, OLD.graph_namespace,
                 OLD.vector_namespace) THEN
            RAISE EXCEPTION 'knowledge domain authority identity is immutable';
          END IF;
          RETURN NEW;
        END $$
        """
    )
    op.execute(
        "CREATE TRIGGER knowledge_domain_immutable_identity BEFORE UPDATE ON "
        "knowledge_domain FOR EACH ROW EXECUTE FUNCTION "
        "youtab_guard_knowledge_domain_identity()"
    )
    op.execute(
        """
        CREATE FUNCTION youtab_guard_knowledge_sync_identity() RETURNS trigger
        LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
        BEGIN
          IF ROW(NEW.event_id, NEW.idempotency_key, NEW.tenant_id,
                 NEW.origin_domain_id, NEW.current_domain_id, NEW.source_hash)
             IS DISTINCT FROM
             ROW(OLD.event_id, OLD.idempotency_key, OLD.tenant_id,
                 OLD.origin_domain_id, OLD.current_domain_id, OLD.source_hash) THEN
            RAISE EXCEPTION 'knowledge sync identity is immutable';
          END IF;
          RETURN NEW;
        END $$
        """
    )
    op.execute(
        "CREATE TRIGGER knowledge_sync_immutable_identity BEFORE UPDATE ON "
        "knowledge_sync_event FOR EACH ROW EXECUTE FUNCTION "
        "youtab_guard_knowledge_sync_identity()"
    )

    domain_owner = _domain_owner("knowledge_domain")
    domain_read = _domain_read("knowledge_domain")
    _install(
        "knowledge_domain",
        select=domain_read,
        insert=domain_owner,
        update=domain_owner,
    )

    grant_owner = _grant_source_owner("knowledge_sharing_grant")
    grant_read = f"({grant_owner} OR {_grant_reader('knowledge_sharing_grant')})"
    _install(
        "knowledge_sharing_grant",
        select=grant_read,
        insert=grant_owner,
        update=grant_owner,
    )

    for table in _GRAPH_TABLES:
        read = _graph_domain(table=table, writable=False)
        write = _graph_domain(table=table, writable=True)
        _install(table, select=read, insert=write, delete=write)

    sync_read = (
        "("
        + _linked_domain(
            table="knowledge_sync_event", domain_column="origin_domain_id", writable=False
        )
        + " OR "
        + _linked_domain(
            table="knowledge_sync_event", domain_column="current_domain_id", writable=False
        )
        + ")"
    )
    sync_write = _linked_domain(
        table="knowledge_sync_event", domain_column="origin_domain_id", writable=True
    )
    _install(
        "knowledge_sync_event",
        select=sync_read,
        insert=sync_write,
        update=sync_write,
    )

    _install(
        "knowledge_audit_event",
        select=_audit_actor("knowledge_audit_event"),
        insert=_audit_actor("knowledge_audit_event"),
    )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return
    # This rollback removes enforcement only; all six tables and every durable
    # graph, federation and audit row remain intact for a corrected re-upgrade.
    for table in reversed(_TABLES):
        for command in ("delete", "update", "insert", "select"):
            op.execute(f"DROP POLICY IF EXISTS {table}_principal_{command} ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    op.execute(
        "DROP TRIGGER IF EXISTS knowledge_grant_immutable_identity " "ON knowledge_sharing_grant"
    )
    op.execute("DROP TRIGGER IF EXISTS knowledge_grant_bind_source ON knowledge_sharing_grant")
    op.execute("DROP TRIGGER IF EXISTS knowledge_domain_immutable_identity ON knowledge_domain")
    op.execute("DROP TRIGGER IF EXISTS knowledge_sync_immutable_identity ON knowledge_sync_event")
    op.execute("DROP FUNCTION IF EXISTS youtab_guard_knowledge_sync_identity()")
    op.execute("DROP FUNCTION IF EXISTS youtab_guard_knowledge_domain_identity()")
    op.execute("DROP FUNCTION IF EXISTS youtab_guard_knowledge_grant_identity()")
    op.execute("DROP FUNCTION IF EXISTS youtab_bind_knowledge_grant_source()")
    for column in reversed(_SOURCE_OWNER_COLUMNS):
        op.drop_column("knowledge_sharing_grant", column)
    op.drop_column("knowledge_sharing_grant", "expires_at")
