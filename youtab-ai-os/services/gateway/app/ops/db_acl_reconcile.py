"""Bring a database to the declared policy, or say exactly what it would do.

Convergent, not additive
------------------------
The plan is computed by *diffing* the live inventory against the policy, so it
revokes as readily as it grants. A reconciler that only grants converges on
"everything anybody ever granted, plus what we wanted" — which passes a
sufficiency check and fails an equality one.

Complete in one pass
--------------------
The plan is built from *effective* privileges, not explicit ones: every ACL the
inventory reads is normalised through ``acldefault``, so PostgreSQL's implicit
grants — PUBLIC's ``CONNECT`` and ``TEMPORARY`` on a database whose ``datacl``
is still NULL, most of all — are in the first plan rather than appearing only
after something else has materialised an ACL.

This is what makes one transaction sufficient. Reading raw columns, the first
apply could not see the implicit PUBLIC grants; it granted something, that
materialised a ``datacl``, and only then could a second pass plan the revoke.
Multi-pass reconciliation was never a property of the database — it was an
artefact of reading the catalogue wrongly.

Transactional
-------------
The whole plan runs inside one transaction. A partial reconcile is the worst
outcome available: ownership transferred but privileges not yet narrowed leaves
the runtime holding grants on relations it no longer owns, and the operator has
no way to know where it stopped. Either the database matches the policy or it is
untouched.

Authority, and what it refuses
------------------------------
A ``GRANT`` or ``REVOKE`` is accepted only from the owner of the object it
names. The reconciler runs as the migration identity, which owns the relations
it created and — by policy — owns neither the database nor the schema. So the
plan separates what the policy requires from what this identity may legally do,
and a required statement it cannot run is an unmet **precondition**: reported
with the exact repair and the identity that must perform it, with nothing
applied. Reconciling the runnable subset and reporting success is how a database
drifts while every check stays green.

What it will not do
-------------------
* create or drop a database;
* drop a role — a dropped role takes its owned objects with it, and this tool
  cannot know what an operator attached to a role by hand;
* print a password or a DSN;
* accept a password on the command line.

Role names are inputs. Nothing here contains one.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field

from app.ops import db_acl_policy as policy
from app.ops.db_acl_inventory import PUBLIC_GRANTEE, Inventory, RoleMembership, read_inventory
from app.ops.db_identifiers import assert_distinct_roles, quote_identifier, quote_qualified
from sqlalchemy import text
from sqlalchemy.engine import Connection

#: What authority a statement needs before PostgreSQL will accept it. A GRANT or
#: REVOKE is legal only for the owner of the object it names.
DATABASE_AUTHORITY = "database"
SCHEMA_AUTHORITY = "schema"
RELATION_AUTHORITY = "relation"
ROLE_AUTHORITY = "role"
DEFAULT_ACL_AUTHORITY = "default_privileges"
FUNCTION_AUTHORITY = "function"
FUNCTION_OWNERSHIP_AUTHORITY = "function_ownership"
RELATION_OWNERSHIP_AUTHORITY = "relation_ownership"
ACL_GRANTOR_AUTHORITY = "acl_grantor"


@dataclass(frozen=True)
class Statement:
    """One SQL statement, with the reason it is in the plan."""

    sql: str
    reason: str
    #: Which object's ownership PostgreSQL will check before accepting this.
    authority: str = RELATION_AUTHORITY
    #: The object named, so an unmet precondition can say which one.
    subject: str = ""
    target_role: str = ""
    target_schema: str = ""
    #: ACL revokes are grantor-specific. PostgreSQL also requires the actor to
    #: be able to SET ROLE to this grantor (unless it is superuser).
    grantor: str = ""

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"{self.sql}  -- {self.reason}"


@dataclass
class Plan:
    statements: list[Statement] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    #: True when the plan is empty because it *could not* be computed, rather
    #: than because there is nothing to do. Reporting the two the same way is
    #: how "no changes needed" comes to mean "we never looked".
    blocked: bool = False
    #: Statements the policy requires that the acting identity may not legally
    #: run, plus their dependency-ordered runnable siblings. When one authority
    #: is missing the entire repair moves here as an atomic operator bundle.
    preconditions: list[Statement] = field(default_factory=list)
    #: Exact number of statements in the operator bundle that the planning
    #: identity itself could not execute.
    unmet_precondition_count: int = 0

    def add(
        self,
        sql: str,
        reason: str,
        *,
        authority: str = RELATION_AUTHORITY,
        subject: str = "",
        target_role: str = "",
        target_schema: str = "",
        grantor: str = "",
    ) -> None:
        self.statements.append(
            Statement(sql, reason, authority, subject, target_role, target_schema, grantor)
        )

    @property
    def empty(self) -> bool:
        return not self.statements

    @property
    def satisfiable(self) -> bool:
        """Every required statement can be run by the identity that planned it."""
        return self.unmet_precondition_count == 0 and not self.preconditions

    def fingerprint(self) -> str:
        """A canonical, comparable description of the WHOLE plan.

        Two plans with the same fingerprint describe the same required work:
        the same statements, in the same order, for the same reasons, with the
        same blocked state and the same unmet preconditions.

        This exists because comparing *counts* is not a comparison of state. A
        rollback check that only counted would accept a database in which one
        REVOKE had landed and one unrelated GRANT had become newly necessary —
        the count is unchanged, the database is not, and the tool would report
        "rolled back: unchanged" about a database somebody now has to inspect by
        hand. Notes are excluded on purpose: they are prose for an operator, not
        state.
        """
        return json.dumps(
            {
                "blocked": self.blocked,
                "statements": [
                    [s.sql, s.reason, s.authority, s.subject, s.grantor]
                    for s in self.statements
                ],
                "preconditions": [
                    [s.sql, s.reason, s.authority, s.subject, s.grantor]
                    for s in self.preconditions
                ],
                "unmet_precondition_count": self.unmet_precondition_count,
            },
            sort_keys=True,
        )

    def render(self) -> str:
        if self.blocked:
            return "no plan: a precondition is unmet (see the notes below)"
        if not self.satisfiable:
            return (
                f"no executable subset: {self.unmet_precondition_count} unmet authority "
                f"check(s); the complete ordered {len(self.preconditions)}-statement repair "
                "requires an operator"
            )
        if self.empty:
            return "no changes: the database already matches the declared policy"
        return "\n".join(str(statement) for statement in self.statements)

    def render_preconditions(self, *, acting_user: str, database_owner: str) -> str:
        """What an operator must run, as whom, before this can be reconciled.

        The planner's dependency-safe order is preserved. Regrouping by object
        kind can remove a grantor's authority before its delegated rows are
        revoked. Each statement still names the authority an operator needs.
        """
        explanation = {
            DATABASE_AUTHORITY: (
                f"Database-level. Accepted only from the database owner ({database_owner!r}) or a "
                "superuser. Provisioned once, before any deployment — see "
                "docs/ops/PRODUCTION_DB_ROLE_SEPARATION.md §6."
            ),
            SCHEMA_AUTHORITY: (
                "Schema-level. Accepted only from the schema's owner or a superuser. Also part of "
                "the one-time provisioning in PRODUCTION_DB_ROLE_SEPARATION.md §6."
            ),
            RELATION_AUTHORITY: (
                "Relation-level. Accepted only from the relation's owner. The migration identity "
                "owns what it created, so a relation it cannot change was given to someone else."
            ),
            ROLE_AUTHORITY: (
                "Role-level. Requires the exact membership grantor with sufficient role "
                "authority or a superuser; CREATEROLE alone is not treated as sufficient."
            ),
            ACL_GRANTOR_AUTHORITY: (
                "Grantor-level ACL repair. PostgreSQL requires grantor=CURRENT_USER; the actor "
                "must be that grantor or be able to SET LOCAL ROLE to it. Object ownership and "
                "CREATEROLE alone are insufficient."
            ),
            DEFAULT_ACL_AUTHORITY: (
                "Default privileges. ALTER DEFAULT PRIVILEGES FOR ROLE X is accepted only from X "
                "itself or a member of X."
            ),
            FUNCTION_AUTHORITY: (
                "Function-level. GRANT/REVOKE requires the routine owner, a role that can "
                "administer that owner, or a superuser."
            ),
            FUNCTION_OWNERSHIP_AUTHORITY: (
                "Routine ownership transfer. The actor must administer the current owner, may "
                "SET ROLE to the target owner, and the target must have CREATE on the schema."
            ),
            RELATION_OWNERSHIP_AUTHORITY: (
                "Relation ownership transfer. The actor must administer the current owner, may "
                "SET ROLE to the target owner, and the target must have CREATE on the schema."
            ),
        }
        lines = [
            f"UNMET PRECONDITION: {self.unmet_precondition_count} statement(s) in this "
            f"{len(self.preconditions)}-statement ordered repair cannot be run by "
            f"{acting_user!r}. Nothing was applied.",
            "",
            "A GRANT or REVOKE is accepted only from the owner of the object it names, so these",
            "are not this tool's to perform. Run them as the identity named below, then re-run",
            "the deployment: the phase is idempotent and never downgrades.",
            "",
            "BEGIN;",
        ]
        restore_snapshot = f"; SET LOCAL ROLE {_quote_catalog_identifier(acting_user)}"
        previous_authority = ""
        for statement in self.preconditions:
            if statement.authority != previous_authority:
                lines += ["", explanation[statement.authority]]
                previous_authority = statement.authority
            operator_sql = statement.sql
            if operator_sql.endswith(restore_snapshot):
                operator_sql = operator_sql.removesuffix(restore_snapshot) + "; RESET ROLE"
            lines.append(f"  {operator_sql};  -- {statement.reason}")
        lines += ["", "COMMIT;"]
        return "\n".join(lines)


def _privilege_list(privileges: Iterable[str]) -> str:
    """A comma-separated privilege list, validated against the vocabulary.

    Privilege names are keywords, not identifiers, so they cannot be quoted —
    which makes validating them against a closed vocabulary the only defence.
    """
    ordered = sorted(privileges)
    unknown = set(ordered) - (
        policy.ALL_TABLE_PRIVILEGES
        | policy.ALL_SEQUENCE_PRIVILEGES
        | {"USAGE", "CONNECT", "CREATE", "TEMPORARY", "EXECUTE"}
    )
    if unknown:
        raise ValueError(f"unknown privilege name(s): {sorted(unknown)}")
    return ", ".join(ordered)


def _acl_grantee_sql(grantee: str) -> str:
    return "PUBLIC" if grantee == PUBLIC_GRANTEE else _quote_catalog_identifier(grantee)


def _plan_membership_revoke(
    plan: Plan,
    inventory: Inventory,
    edge: RoleMembership,
    *,
    reason: str,
    subject: str,
) -> None:
    cascade = " CASCADE" if edge.admin else ""
    revoke = (
        f"REVOKE {_quote_catalog_identifier(edge.granted)} FROM "
        f"{_quote_catalog_identifier(edge.member)} GRANTED BY "
        f"{_quote_catalog_identifier(edge.grantor)}{cascade}"
    )
    sql = revoke
    if edge.grantor != inventory.current_user:
        sql = (
            f"SET LOCAL ROLE {_quote_catalog_identifier(edge.grantor)}; {revoke}; "
            f"SET LOCAL ROLE {_quote_catalog_identifier(inventory.current_user)}"
        )
    plan.add(
        sql,
        reason,
        authority=ACL_GRANTOR_AUTHORITY,
        subject=subject,
        grantor=edge.grantor,
    )


def _membership_edges_leaf_first(
    edges: list[RoleMembership],
) -> list[RoleMembership]:
    """Remove delegated members before the ADMIN edge that authorized them."""
    remaining = list(edges)
    ordered: list[RoleMembership] = []
    while remaining:
        members = {edge.member for edge in remaining}
        active_grantors = {edge.grantor for edge in remaining if edge.grantor in members}
        leaf_members = members - active_grantors
        if not leaf_members:
            leaf_members = {min(members)}
        batch = sorted(
            (edge for edge in remaining if edge.member in leaf_members),
            key=lambda item: (item.member, item.granted, item.grantor),
        )
        ordered.extend(batch)
        selected = set(batch)
        remaining = [edge for edge in remaining if edge not in selected]
    return ordered


def _acl_grantees_leaf_first(
    inventory: Inventory,
    scope: str,
    object_name: str,
    grantees: set[str],
    *,
    column: str = "",
) -> list[str]:
    """Order delegated leaves before grantors so parent CASCADE cannot strand a revoke."""
    remaining = set(grantees)
    ordered: list[str] = []
    grants = [
        grant
        for grant in inventory.acl_grants
        if grant.scope == scope
        and grant.object_name == object_name
        and grant.column == column
    ]
    while remaining:
        active_grantors = {
            grant.grantor
            for grant in grants
            if grant.grantee in remaining and grant.grantor in remaining
        }
        leaves = sorted(remaining - active_grantors)
        if not leaves:
            leaves = [min(remaining)]
        ordered.extend(leaves)
        remaining.difference_update(leaves)
    return ordered


def _acl_dependency_cycles(inventory: Inventory) -> list[str]:
    """Return ACL objects whose grantor→grantee delegation graph is cyclic."""
    grouped: dict[tuple[str, str, str, str], set[tuple[str, str]]] = {}
    for grant in inventory.acl_grants:
        if grant.grantee == PUBLIC_GRANTEE or grant.grantor == grant.grantee:
            continue
        grouped.setdefault(
            (grant.scope, grant.object_name, grant.column, grant.privilege), set()
        ).add((grant.grantor, grant.grantee))
    cycles: list[str] = []
    for (scope, object_name, column, privilege), edges in sorted(grouped.items()):
        nodes = {role for edge in edges for role in edge}
        remaining = set(edges)
        while nodes:
            incoming = {target for _source, target in remaining}
            roots = nodes - incoming
            if not roots:
                label = (
                    f"{scope}:{object_name}{f'.{column}' if column else ''}:{privilege}"
                )
                cycles.append(label)
                break
            nodes.difference_update(roots)
            remaining = {
                (source, target)
                for source, target in remaining
                if source not in roots and target not in roots
            }
    return cycles


def _plan_acl_exact(
    plan: Plan,
    inventory: Inventory,
    *,
    scope: str,
    object_name: str,
    grantee: str,
    expected: frozenset[str],
    target: str,
    authority: str,
    subject: str,
    reason: str,
    canonical_grantor: str,
    column: str = "",
    mode: str = "both",
    force_grant: bool = False,
) -> None:
    """Reconcile one ACL without collapsing grantors or GRANT OPTION.

    A safe row is both declared and non-delegable. Every other physical row is
    revoked from its actual grantor; a declared privilege is then granted back
    when removing a grantable row would otherwise remove its only safe source.
    """
    grants = inventory.grants_for(scope, object_name, grantee, column=column)
    safe = {
        grant.privilege
        for grant in grants
        if not grant.grantable
        and grant.privilege in expected
        and grant.grantor == canonical_grantor
    }
    who = _acl_grantee_sql(grantee)
    if mode not in {"both", "revoke", "grant"}:
        raise ValueError(f"unknown ACL planning mode: {mode!r}")
    if mode in {"both", "revoke"}:
        for grant in sorted(grants, key=lambda item: (item.privilege, item.grantor)):
            if (
                grant.privilege in expected
                and not grant.grantable
                and grant.grantor == canonical_grantor
            ):
                continue
            privilege = _privilege_list({grant.privilege})
            column_clause = (
                f" ({quote_identifier(column, kind='column')})" if column else ""
            )
            cascade = " CASCADE" if grant.grantable else ""
            revoke = (
                f"REVOKE {privilege}{column_clause} ON {target} FROM {who} "
                f"GRANTED BY {_quote_catalog_identifier(grant.grantor)}{cascade}"
            )
            sql = revoke
            if grant.grantor != inventory.current_user:
                grantor_sql = _quote_catalog_identifier(grant.grantor)
                original_sql = _quote_catalog_identifier(inventory.current_user)
                sql = (
                    f"SET LOCAL ROLE {grantor_sql}; {revoke}; "
                    f"SET LOCAL ROLE {original_sql}"
                )
            plan.add(
                sql,
                reason,
                authority=ACL_GRANTOR_AUTHORITY if grant.grantor else authority,
                subject=subject,
                grantor=grant.grantor,
            )
    repair_may_cascade = any(
        grant.grantable
        for grant in inventory.acl_grants
        if grant.scope == scope
        and grant.object_name == object_name
        and grant.column == column
    )
    missing: frozenset[str]
    if mode == "revoke":
        missing = frozenset()
    elif mode == "grant" and (force_grant or repair_may_cascade):
        missing = expected
    else:
        missing = expected - safe
    if missing:
        column_clause = (
            f" ({quote_identifier(column, kind='column')})" if column else ""
        )
        grant_sql = f"GRANT {_privilege_list(missing)}{column_clause} ON {target} TO {who}"
        sql = grant_sql
        if canonical_grantor != inventory.current_user:
            grantor_sql = _quote_catalog_identifier(canonical_grantor)
            original_sql = _quote_catalog_identifier(inventory.current_user)
            sql = f"SET LOCAL ROLE {grantor_sql}; {grant_sql}; SET LOCAL ROLE {original_sql}"
        plan.add(
            sql,
            reason,
            authority=ACL_GRANTOR_AUTHORITY if canonical_grantor else authority,
            subject=subject,
            grantor=canonical_grantor,
        )


def build_plan(
    connection: Connection,
    *,
    runtime_role: str,
    migration_role: str,
    commerce_admin_role: str | None = None,
    schema: str = policy.APPLICATION_SCHEMA,
) -> Plan:
    """Diff the live database against the policy and return the statements."""
    assert_distinct_roles(runtime_role, migration_role, commerce_admin_role)
    problems = policy.policy_self_check()
    if problems:
        raise ValueError(
            "the ACL policy is incoherent; refusing to reconcile: " + "; ".join(problems)
        )

    inventory = read_inventory(
        connection,
        schema=schema,
        default_acl_roles=(migration_role,),
        ownership_target_roles=(migration_role,),
        schema_creator_roles=(migration_role,),
        trusted_schema_creator_roles=policy.ALLOWED_SCHEMA_CREATOR_ROLES,
    )
    plan = Plan()

    acl_cycles = _acl_dependency_cycles(inventory)
    if acl_cycles:
        plan.blocked = True
        plan.notes.append(
            "cyclic ACL delegation cannot be safely linearized; remove the cycle as an "
            f"administrator before deploy: {acl_cycles}"
        )
        return plan

    # A statement naming a role that does not exist fails, and a plan that fails
    # halfway is the one outcome the transaction boundary exists to prevent. So a
    # missing identity produces a note and no statements about it: create it
    # first (provision_db_roles.py --apply --create-missing-roles --password-file),
    # then reconcile.
    roles = [role for role in (runtime_role, migration_role, commerce_admin_role) if role]
    missing_roles = [role for role in roles if role not in inventory.role_attributes]
    if missing_roles:
        plan.notes.append(
            f"role(s) {missing_roles} do not exist; nothing is planned for them. Create them "
            "with: provision_db_roles.py --apply --create-missing-roles --password-file <file>"
        )
        plan.blocked = True
        return plan

    _plan_schema_creators(plan, inventory, migration_role=migration_role, schema=schema)
    _plan_relation_privileges(
        plan,
        inventory,
        runtime_role=runtime_role,
        migration_role=migration_role,
        commerce_admin_role=commerce_admin_role,
        schema=schema,
        mode="revoke",
    )
    _plan_sequences(
        plan,
        inventory,
        runtime_role=runtime_role,
        migration_role=migration_role,
        schema=schema,
        mode="revoke",
    )
    _plan_function_privileges(
        plan,
        inventory,
        runtime_role=runtime_role,
        migration_role=migration_role,
        mode="revoke",
    )
    _plan_ownership(plan, inventory, migration_role=migration_role, schema=schema)
    _plan_function_ownership(plan, inventory, migration_role=migration_role)
    _plan_relation_privileges(
        plan,
        inventory,
        runtime_role=runtime_role,
        migration_role=migration_role,
        commerce_admin_role=commerce_admin_role,
        schema=schema,
        mode="grant",
    )
    _plan_sequences(
        plan,
        inventory,
        runtime_role=runtime_role,
        migration_role=migration_role,
        schema=schema,
        mode="grant",
    )
    _plan_function_privileges(
        plan,
        inventory,
        runtime_role=runtime_role,
        migration_role=migration_role,
        mode="grant",
    )
    _plan_default_privileges(
        plan, inventory, runtime_role=runtime_role, migration_role=migration_role, schema=schema
    )
    # Schema/database closure is deliberately last. A delegated object grantor
    # may need its current schema USAGE to revoke its own table/routine rows;
    # removing that reachability first makes the later exact revoke impossible.
    _plan_database_and_schema(
        plan, inventory, runtime_role=runtime_role, migration_role=migration_role, schema=schema
    )
    # Authority-removing role changes are last: ACL revokes, ownership
    # transfers and canonical grants may still need the current SET ROLE paths.
    _plan_runtime_inbound_memberships(
        plan,
        inventory,
        runtime_role=runtime_role,
        migration_role=migration_role,
        commerce_admin_role=commerce_admin_role,
    )
    _plan_roles(plan, inventory, runtime_role=runtime_role, migration_role=migration_role)
    _plan_commerce_admin(
        plan,
        inventory,
        commerce_admin_role=commerce_admin_role,
        runtime_role=runtime_role,
        schema=schema,
    )
    _split_out_preconditions(plan, inventory, schema=schema)
    return plan


def _may_execute(statement: Statement, inventory: Inventory, *, schema: str) -> bool:
    """Will PostgreSQL accept this statement from the identity that planned it?

    Ownership, not role name: a superuser or a member of the owner is accepted
    too, and both are read from the server via ``pg_has_role``.
    """
    if inventory.current_user_is_superuser:
        return True
    if statement.grantor:
        # A grantor can always revoke its own ACL row. PostgreSQL requires that
        # grantor to be CURRENT_USER, so apply wraps the revoke in SET LOCAL
        # ROLE; the only precondition is the ability to assume that identity.
        return inventory.role_administrable.get(statement.grantor, False)
    if statement.authority == DATABASE_AUTHORITY:
        return inventory.database_administrable
    if statement.authority == SCHEMA_AUTHORITY:
        return inventory.schema_administrable.get(statement.subject or schema, False)
    if statement.authority == ROLE_AUTHORITY:
        # ALTER ROLE and REVOKE <role> need CREATEROLE or superuser; the
        # migration identity deliberately has neither, so a role attribute that
        # drifted is an operator's job, not this tool's.
        return False
    if statement.authority == DEFAULT_ACL_AUTHORITY:
        # ALTER DEFAULT PRIVILEGES FOR ROLE X is accepted only from X itself or
        # a member of X.
        return inventory.default_acl_administrable.get(statement.subject, False)
    if statement.authority == FUNCTION_AUTHORITY:
        return inventory.function_administrable(statement.subject or "")
    if statement.authority == FUNCTION_OWNERSHIP_AUTHORITY:
        return (
            inventory.function_administrable(statement.subject or "")
            and inventory.role_administrable.get(statement.target_role, False)
            and inventory.role_schema_create.get(
                (statement.target_role, statement.target_schema), False
            )
        )
    if statement.authority == RELATION_OWNERSHIP_AUTHORITY:
        return (
            inventory.relation_administrable(statement.subject or "")
            and inventory.role_administrable.get(statement.target_role, False)
            and inventory.role_schema_create.get(
                (statement.target_role, statement.target_schema), False
            )
        )
    return inventory.relation_administrable(statement.subject) if statement.subject else True


def _split_out_preconditions(plan: Plan, inventory: Inventory, *, schema: str) -> None:
    """Separate what must change from what this identity may change.

    Both halves are required by the policy. Only one of them can be reconciled
    here, and running a subset while reporting success is how a database drifts
    while every check stays green — so the caller refuses to apply at all when
    this list is non-empty.
    """
    ordered = list(plan.statements)
    unmet = [
        statement
        for statement in ordered
        if not _may_execute(statement, inventory, schema=schema)
    ]
    if unmet:
        plan.unmet_precondition_count = len(unmet)
        plan.preconditions = ordered
        plan.statements = []
        plan.notes.append(
            f"{len(unmet)} statement(s) need an authority {inventory.current_user!r} does not "
            f"hold; the complete ordered {len(ordered)}-statement repair was moved to the "
            "operator bundle and nothing will be applied"
        )


def _plan_roles(
    plan: Plan, inventory: Inventory, *, runtime_role: str, migration_role: str
) -> None:
    runtime = quote_identifier(runtime_role, kind="runtime role")
    attributes = inventory.role_attributes[runtime_role]
    wanted = []
    if attributes.get("rolsuper"):
        wanted.append("NOSUPERUSER")
    if attributes.get("rolcreatedb"):
        wanted.append("NOCREATEDB")
    if attributes.get("rolcreaterole"):
        wanted.append("NOCREATEROLE")
    if attributes.get("rolreplication"):
        wanted.append("NOREPLICATION")
    if attributes.get("rolbypassrls"):
        wanted.append("NOBYPASSRLS")
    if not attributes.get("rolcanlogin"):
        wanted.append("LOGIN")
    if wanted:
        plan.add(
            f"ALTER ROLE {runtime} {' '.join(wanted)}",
            "runtime role must be an unprivileged login identity",
            authority=ROLE_AUTHORITY,
            subject=runtime_role,
        )

    migrator_attributes = inventory.role_attributes[migration_role]
    migrator_wanted = [
        keyword
        for attribute, keyword in (
            ("rolsuper", "NOSUPERUSER"),
            ("rolcreatedb", "NOCREATEDB"),
            ("rolcreaterole", "NOCREATEROLE"),
            ("rolreplication", "NOREPLICATION"),
            ("rolbypassrls", "NOBYPASSRLS"),
        )
        if migrator_attributes.get(attribute)
    ]
    if migrator_wanted:
        plan.add(
            f"ALTER ROLE {quote_identifier(migration_role, kind='migration role')} "
            f"{' '.join(migrator_wanted)}",
            "the migration identity runs DDL and needs nothing beyond ownership",
            authority=ROLE_AUTHORITY,
            subject=migration_role,
        )

def _plan_commerce_admin(
    plan: Plan,
    inventory: Inventory,
    *,
    commerce_admin_role: str | None,
    runtime_role: str,
    schema: str,
) -> None:
    """The commerce-admin identity attributes and one entitlement write.

    Its runtime membership is reconciled with every other edge into runtime by
    ``_plan_runtime_inbound_memberships``. Only the commerce delta is granted
    directly here — and only that, by equality.
    """
    if not commerce_admin_role:
        return
    ca = quote_identifier(commerce_admin_role, kind="commerce-admin role")
    attributes = inventory.role_attributes[commerce_admin_role]
    wanted = []
    for attribute, keyword in (
        ("rolsuper", "NOSUPERUSER"),
        ("rolcreatedb", "NOCREATEDB"),
        ("rolcreaterole", "NOCREATEROLE"),
        ("rolreplication", "NOREPLICATION"),
        ("rolbypassrls", "NOBYPASSRLS"),
    ):
        if attributes.get(attribute):
            wanted.append(keyword)
    if not attributes.get("rolcanlogin"):
        wanted.append("LOGIN")
    if not attributes.get("rolinherit"):
        wanted.append("INHERIT")
    if wanted:
        plan.add(
            f"ALTER ROLE {ca} {' '.join(wanted)}",
            "the commerce-admin identity must be an unprivileged, inheriting login role",
            authority=ROLE_AUTHORITY,
            subject=commerce_admin_role,
        )

def _plan_runtime_inbound_memberships(
    plan: Plan,
    inventory: Inventory,
    *,
    runtime_role: str,
    migration_role: str,
    commerce_admin_role: str | None,
) -> None:
    """Make the complete physical topology into runtime exactly declared.

    PostgreSQL stores one row per grantor. A permitted commerce-admin row can
    depend on an undeclared parent's ADMIN edge, while commerce-admin can itself
    have delegated downstream rows. On any drift, remove the entire graph
    leaf-first and only then create the single canonical edge.
    """
    protected = {runtime_role, migration_role}
    if commerce_admin_role is not None:
        protected.add(commerce_admin_role)
    edges = [
        edge
        for edge in inventory.role_membership_edges
        if edge.member in protected or edge.granted in protected
    ]
    expected = policy.EXPECTED_COMMERCE_ADMIN_RUNTIME_MEMBERSHIP_OPTIONS
    exact = (
        commerce_admin_role is not None
        and len(edges) == 1
        and edges[0].member == commerce_admin_role
        and edges[0].granted == runtime_role
        and expected
        == {
            "inherit": edges[0].inherit,
            "set": edges[0].set,
            "admin": edges[0].admin,
        }
    ) or (commerce_admin_role is None and not edges)
    if exact:
        return

    for edge in _membership_edges_leaf_first(edges):
        _plan_membership_revoke(
            plan,
            inventory,
            edge,
            reason="remove the drifted protected-role graph before rebuilding its closed topology",
            subject=edge.granted,
        )
    if commerce_admin_role is not None:
        plan.add(
            f"GRANT {quote_identifier(runtime_role, kind='role')} TO "
            f"{quote_identifier(commerce_admin_role, kind='commerce-admin role')} "
            f"WITH ADMIN {'TRUE' if expected['admin'] else 'FALSE'}, "
            f"INHERIT {'TRUE' if expected['inherit'] else 'FALSE'}, "
            f"SET {'TRUE' if expected['set'] else 'FALSE'}",
            "the only runtime member is the exact commerce-admin edge",
            authority=ROLE_AUTHORITY,
            subject=runtime_role,
        )


def _plan_database_and_schema(
    plan: Plan, inventory: Inventory, *, runtime_role: str, migration_role: str, schema: str
) -> None:
    database = quote_identifier(inventory.database, kind="database")
    schema_ident = quote_identifier(schema, kind="schema")

    database_grantees = set(inventory.database_acls) | {
        runtime_role,
        migration_role,
        PUBLIC_GRANTEE,
    }
    if policy.MEMORY_MAINTENANCE_ROLE in inventory.role_attributes:
        database_grantees.add(policy.MEMORY_MAINTENANCE_ROLE)
    # These identities are part of the same closed ACL policy as the HTTP and
    # maintenance identities.  Omitting them here made the generic reconciler
    # revoke the grants that the dedicated Learning provisioners had just
    # verified, producing a false PASS followed by failure on the next deploy.
    for learning_role in policy.LEARNING_AUTHORITY_ROLES:
        if learning_role in inventory.role_attributes:
            database_grantees.add(learning_role)
    if inventory.database_owner not in {runtime_role, migration_role}:
        database_grantees.discard(inventory.database_owner)
    for grantee in _acl_grantees_leaf_first(
        inventory, "database", inventory.database, database_grantees
    ):
        expected = {
            runtime_role: policy.EXPECTED_DATABASE_PRIVILEGES,
            migration_role: policy.EXPECTED_MIGRATOR_DATABASE_PRIVILEGES,
            PUBLIC_GRANTEE: policy.EXPECTED_PUBLIC_DATABASE_PRIVILEGES,
            policy.MEMORY_MAINTENANCE_ROLE: policy.EXPECTED_DATABASE_PRIVILEGES,
            policy.LEARNING_ADOPTION_ROLE: policy.EXPECTED_DATABASE_PRIVILEGES,
            policy.LEARNING_PRODUCER_ROLE: policy.EXPECTED_DATABASE_PRIVILEGES,
            policy.LEARNING_VERIFIER_ROLE: policy.EXPECTED_DATABASE_PRIVILEGES,
        }.get(grantee, frozenset())
        _plan_acl_exact(
            plan,
            inventory,
            scope="database",
            object_name=inventory.database,
            grantee=grantee,
            expected=expected,
            target=f"DATABASE {database}",
            authority=DATABASE_AUTHORITY,
            subject=inventory.database,
            reason="database grantees and privileges must equal the declared set",
            canonical_grantor=inventory.database_owner,
        )

    schema_grantees = set(inventory.schema_acls.get(schema, {})) | {
        runtime_role,
        migration_role,
        PUBLIC_GRANTEE,
    }
    if policy.MEMORY_MAINTENANCE_ROLE in inventory.role_attributes:
        schema_grantees.add(policy.MEMORY_MAINTENANCE_ROLE)
    for learning_role in policy.LEARNING_AUTHORITY_ROLES:
        if learning_role in inventory.role_attributes:
            schema_grantees.add(learning_role)
    schema_grantees.discard(inventory.schema_owners.get(schema))
    schema_grantees.difference_update(policy.ALLOWED_SCHEMA_CREATOR_ROLES)
    for grantee in _acl_grantees_leaf_first(inventory, "schema", schema, schema_grantees):
        expected = {
            runtime_role: policy.EXPECTED_SCHEMA_PRIVILEGES,
            migration_role: policy.EXPECTED_MIGRATOR_SCHEMA_PRIVILEGES,
            PUBLIC_GRANTEE: policy.EXPECTED_PUBLIC_SCHEMA_PRIVILEGES,
            policy.MEMORY_MAINTENANCE_ROLE: policy.EXPECTED_SCHEMA_PRIVILEGES,
            policy.LEARNING_ADOPTION_ROLE: policy.EXPECTED_SCHEMA_PRIVILEGES,
            policy.LEARNING_PRODUCER_ROLE: policy.EXPECTED_SCHEMA_PRIVILEGES,
            policy.LEARNING_VERIFIER_ROLE: policy.EXPECTED_SCHEMA_PRIVILEGES,
        }.get(grantee, frozenset())
        _plan_acl_exact(
            plan,
            inventory,
            scope="schema",
            object_name=schema,
            grantee=grantee,
            expected=expected,
            target=f"SCHEMA {schema_ident}",
            authority=SCHEMA_AUTHORITY,
            subject=schema,
            reason="schema grantees and privileges must equal the declared set",
            canonical_grantor=inventory.schema_owners[schema],
        )


def _plan_ownership(plan: Plan, inventory: Inventory, *, migration_role: str, schema: str) -> None:
    migrator = quote_identifier(migration_role, kind="migration role")
    kinds = {
        "r": "TABLE",
        "p": "TABLE",
        "v": "VIEW",
        "m": "MATERIALIZED VIEW",
        "f": "FOREIGN TABLE",
        "S": "SEQUENCE",
    }
    for relation in inventory.relations:
        keyword = kinds.get(relation.kind)
        if keyword is None:
            continue
        if relation.owner == migration_role:
            continue
        plan.add(
            f"ALTER {keyword} {quote_qualified(schema, relation.name)} OWNER TO {migrator}",
            f"ownership must sit with the migration identity (currently {relation.owner!r})",
            authority=RELATION_OWNERSHIP_AUTHORITY,
            subject=relation.name,
            target_role=migration_role,
            target_schema=schema,
        )


def _plan_schema_creators(
    plan: Plan,
    inventory: Inventory,
    *,
    migration_role: str,
    schema: str,
) -> None:
    """Remove undeclared non-root identities that can create future routines."""
    for creator, is_superuser in sorted(inventory.schema_creators.items()):
        if (
            creator == migration_role
            or is_superuser
            or creator in policy.ALLOWED_SCHEMA_CREATOR_ROLES
            or creator == inventory.database_owner
        ):
            continue
        if inventory.schema_owners.get(schema) == creator:
            plan.blocked = True
            plan.notes.append(
                f"schema {schema!r} is owned by undeclared non-superuser creator {creator!r}; "
                "transfer it to a database trust-root role or the declared migration role"
            )
            continue
        direct_create = "CREATE" in inventory.schema_acls.get(schema, {}).get(
            creator, frozenset()
        )
        # The exact schema ACL planner runs last, after this creator has used
        # its current USAGE to revoke any delegated object grants. It removes
        # both CREATE and any other undeclared schema privilege there.
        migration_edges = [
            edge
            for edge in inventory.role_membership_edges
            if edge.member == creator and edge.granted == migration_role
            and (edge.inherit or edge.set or edge.admin)
        ]
        direct_migration_authority = bool(migration_edges)
        can_set_migrator = migration_role in inventory.schema_creator_set_targets.get(
            creator, frozenset()
        )
        if not direct_create and not direct_migration_authority and can_set_migrator:
            plan.blocked = True
            plan.notes.append(
                f"role {creator!r} can SET ROLE to migration creator {migration_role!r} through "
                "an unresolved transitive membership path; remove that path before deploy"
            )
        elif not direct_create and not direct_migration_authority:
            plan.blocked = True
            plan.notes.append(
                f"role {creator!r} has effective CREATE on schema {schema!r} through an "
                "unresolved authority path; remove that authority before deploy"
            )


def _plan_relation_privileges(
    plan: Plan,
    inventory: Inventory,
    *,
    runtime_role: str,
    migration_role: str,
    commerce_admin_role: str | None,
    schema: str,
    mode: str,
) -> None:
    for relation in inventory.relations_of_kind(policy.ACL_BEARING_TABLE_KINDS):
        classification = policy.classify_table(relation.name, relation.kind)
        target = quote_qualified(schema, relation.name)

        if not classification.classified:
            grantees = set(inventory.table_acls.get(relation.name, {})) | {
                runtime_role,
                PUBLIC_GRANTEE,
            }
            grantees.discard(relation.owner)
            for grantee in _acl_grantees_leaf_first(
                inventory, "relation", relation.name, grantees
            ):
                _plan_acl_exact(
                    plan,
                    inventory,
                    scope="relation",
                    object_name=relation.name,
                    grantee=grantee,
                    expected=frozenset(),
                    target=f"TABLE {target}",
                    authority=RELATION_AUTHORITY,
                    subject=relation.name,
                    reason="unclassified relation: no non-owner receives privileges",
                    canonical_grantor=migration_role,
                    mode=mode,
                    force_grant=relation.owner != migration_role,
                )
            plan.notes.append(
                f"{relation.name}: unclassified — nothing granted. {classification.reason}"
            )
            continue

        grantees = set(inventory.table_acls.get(relation.name, {})) | {
            runtime_role,
            PUBLIC_GRANTEE,
        }
        if policy.MEMORY_MAINTENANCE_ROLE in inventory.role_attributes:
            grantees.add(policy.MEMORY_MAINTENANCE_ROLE)
        for learning_role in policy.LEARNING_AUTHORITY_ROLES:
            if learning_role in inventory.role_attributes:
                grantees.add(learning_role)
        if commerce_admin_role:
            grantees.add(commerce_admin_role)
        grantees.discard(relation.owner)
        for grantee in _acl_grantees_leaf_first(
            inventory, "relation", relation.name, grantees
        ):
            if grantee == runtime_role:
                expected = classification.privileges
            elif grantee == commerce_admin_role:
                expected = policy.COMMERCE_ADMIN_TABLE_PRIVILEGES.get(
                    relation.name, frozenset()
                )
            elif grantee == policy.MEMORY_MAINTENANCE_ROLE:
                expected = policy.MEMORY_MAINTENANCE_TABLE_PRIVILEGES.get(
                    relation.name, frozenset()
                )
            elif grantee in policy.LEARNING_AUTHORITY_TABLE_PRIVILEGES:
                expected = policy.LEARNING_AUTHORITY_TABLE_PRIVILEGES[grantee].get(
                    relation.name, frozenset()
                )
            else:
                expected = frozenset()
            _plan_acl_exact(
                plan,
                inventory,
                scope="relation",
                object_name=relation.name,
                grantee=grantee,
                expected=expected,
                target=f"TABLE {target}",
                authority=RELATION_AUTHORITY,
                subject=relation.name,
                reason=f"{classification.category}: closed grantee and privilege set",
                canonical_grantor=migration_role,
                mode=mode,
                force_grant=relation.owner != migration_role,
            )

        actual_columns = inventory.column_acls.get(relation.name, {})
        declared_columns = policy.EXPECTED_COLUMN_PRIVILEGES.get(relation.name, {})
        for column in sorted(set(actual_columns) | set(declared_columns)):
            declared = frozenset(declared_columns.get(column, frozenset()))
            column_grantees = set(actual_columns.get(column, {})) | {
                runtime_role,
                PUBLIC_GRANTEE,
            }
            column_grantees.discard(relation.owner)
            for grantee in _acl_grantees_leaf_first(
                inventory,
                "column",
                relation.name,
                column_grantees,
                column=column,
            ):
                _plan_acl_exact(
                    plan,
                    inventory,
                    scope="column",
                    object_name=relation.name,
                    grantee=grantee,
                    expected=declared if grantee == runtime_role else frozenset(),
                    target=f"TABLE {target}",
                    authority=RELATION_AUTHORITY,
                    subject=relation.name,
                    reason="column grants must equal the declared set",
                    canonical_grantor=migration_role,
                    column=column,
                    mode=mode,
                    force_grant=relation.owner != migration_role,
                )


def _plan_sequences(
    plan: Plan,
    inventory: Inventory,
    *,
    runtime_role: str,
    migration_role: str,
    schema: str,
    mode: str,
) -> None:
    for sequence in inventory.relations_of_kind({"S"}):
        expected = policy.expected_sequence_privileges(inventory.sequence_owners.get(sequence.name))
        target = quote_qualified(schema, sequence.name)
        grantees = set(inventory.table_acls.get(sequence.name, {})) | {
            runtime_role,
            PUBLIC_GRANTEE,
        }
        if policy.MEMORY_MAINTENANCE_ROLE in inventory.role_attributes:
            grantees.add(policy.MEMORY_MAINTENANCE_ROLE)
        for learning_role in policy.LEARNING_AUTHORITY_ROLES:
            if learning_role in inventory.role_attributes:
                grantees.add(learning_role)
        grantees.discard(sequence.owner)
        for grantee in _acl_grantees_leaf_first(
            inventory, "relation", sequence.name, grantees
        ):
            if grantee == runtime_role:
                declared = expected
            elif (
                grantee == policy.MEMORY_MAINTENANCE_ROLE
                and inventory.sequence_owners.get(sequence.name)
                in policy.MEMORY_MAINTENANCE_SEQUENCE_TABLES
            ):
                declared = policy.EXPECTED_SEQUENCE_PRIVILEGES
            else:
                declared = frozenset()
            _plan_acl_exact(
                plan,
                inventory,
                scope="relation",
                object_name=sequence.name,
                grantee=grantee,
                expected=declared,
                target=f"SEQUENCE {target}",
                authority=RELATION_AUTHORITY,
                subject=sequence.name,
                reason="sequence grantees and privileges must equal the declared set",
                canonical_grantor=migration_role,
                mode=mode,
                force_grant=sequence.owner != migration_role,
            )


def _plan_function_privileges(
    plan: Plan,
    inventory: Inventory,
    *,
    runtime_role: str,
    migration_role: str,
    mode: str,
) -> None:
    """Make application function ownership and callable authority exact."""
    runtime_sql = quote_identifier(runtime_role, kind="runtime role")
    for function in inventory.functions:
        expected_owner = migration_role if function.extension is None else function.extension_owner
        if expected_owner is None:
            raise ValueError(
                f"extension function {function.identity!r} has no extension owner; refusing"
            )
        grantees = inventory.function_acls.get(function.identity, {})
        protected = {
            runtime_role: (runtime_sql, "runtime"),
            PUBLIC_GRANTEE: ("PUBLIC", "PUBLIC"),
        }
        targets = set(grantees) | set(protected)
        targets.discard(function.owner)
        grant_type = "PROCEDURE" if function.object_type == "PROCEDURE" else "FUNCTION"
        for grantee in _acl_grantees_leaf_first(
            inventory, "function", function.identity, targets
        ):
            principal = protected[grantee][1] if grantee in protected else None
            expected = (
                policy.expected_function_privileges(
                    function.identity,
                    principal,
                    extension=function.extension,
                    security_definer=function.security_definer,
                )
                if principal is not None
                else frozenset()
            )
            _plan_acl_exact(
                plan,
                inventory,
                scope="function",
                object_name=function.identity,
                grantee=grantee,
                expected=expected,
                target=f"{grant_type} {function.identity}",
                authority=FUNCTION_AUTHORITY,
                subject=function.identity,
                reason="function execution must equal the closed declaration",
                canonical_grantor=expected_owner,
                mode=mode,
                force_grant=function.owner != expected_owner,
            )


def _plan_function_ownership(
    plan: Plan,
    inventory: Inventory,
    *,
    migration_role: str,
) -> None:
    migrator_sql = quote_identifier(migration_role, kind="migration role")
    for function in inventory.functions:
        expected_owner = migration_role if function.extension is None else function.extension_owner
        if expected_owner is None:
            raise ValueError(
                f"extension function {function.identity!r} has no extension owner; refusing"
            )
        if function.owner == expected_owner:
            continue
        owner_sql = (
            migrator_sql
            if expected_owner == migration_role
            else _quote_catalog_identifier(expected_owner)
        )
        plan.add(
            f"ALTER {function.object_type} {function.identity} OWNER TO {owner_sql}",
            "routine ownership is exact; drift is mutable authority over executable code",
            authority=FUNCTION_OWNERSHIP_AUTHORITY,
            subject=function.identity,
            target_role=expected_owner,
            target_schema=function.schema,
        )


def _quote_catalog_identifier(identifier: str) -> str:
    """Quote an identifier returned by PostgreSQL, including unusual role names."""
    return '"' + identifier.replace('"', '""') + '"'


def _plan_default_privileges(
    plan: Plan,
    inventory: Inventory,
    *,
    runtime_role: str,
    migration_role: str,
    schema: str,
) -> None:
    """Make future objects deterministic: nothing, for everyone.

    The alternative — a default GRANT to the runtime — hands DML on tables that
    do not exist yet to the identity that parses untrusted input, which is
    precisely the decision the closed classification exists to force a human to
    make.
    """
    runtime = quote_identifier(runtime_role, kind="runtime role")
    objtypes = {"r": "TABLES", "S": "SEQUENCES", "f": "FUNCTIONS", "T": "TYPES"}

    if inventory.default_acl_grantor_mismatches:
        plan.blocked = True
        plan.notes.append(
            "default ACL catalogue rows have a grantor different from their defining role; "
            "ALTER DEFAULT PRIVILEGES cannot safely target that state"
        )
        return

    for (defining_role, schema_name, objtype), grantees in sorted(inventory.default_acls.items()):
        keyword = objtypes.get(objtype)
        if keyword is None:
            plan.notes.append(
                f"default ACL for object type {objtype!r} defined by {defining_role!r} is not "
                "understood by this reconciler and was left untouched"
            )
            continue
        for grantee, privileges in sorted(grantees.items()):
            learning_self_acl = (
                defining_role == grantee
                and defining_role in policy.LEARNING_AUTHORITY_ROLES
            )
            if grantee == defining_role and not learning_self_acl:
                continue
            if grantee == PUBLIC_GRANTEE:
                who = "PUBLIC"
            elif grantee == runtime_role:
                who = runtime
            else:
                who = _quote_catalog_identifier(grantee)
            in_schema = (
                f" IN SCHEMA {quote_identifier(schema_name, kind='schema')}" if schema_name else ""
            )
            plan.add(
                f"ALTER DEFAULT PRIVILEGES FOR ROLE "
                f"{quote_identifier(defining_role, kind='role')}{in_schema} "
                f"REVOKE {_privilege_list(privileges)} ON {keyword} FROM {who}",
                "future objects must be created with no privileges; classification is deliberate",
                authority=DEFAULT_ACL_AUTHORITY,
                subject=defining_role,
            )

    plan.notes.append(
        f"default privileges for {migration_role!r} in schema {schema} are left empty on purpose: "
        f"a relation created later is unclassified until a human classifies it, and "
        f"{runtime_role!r} receives nothing automatically"
    )


def apply_plan(connection: Connection, plan: Plan) -> int:
    """Execute the plan inside the caller's transaction. Returns statements run.

    The caller owns the transaction so that a failure rolls the whole plan back;
    ``provision_db_roles.py`` runs this inside ``engine.begin()``.
    """
    if plan.blocked:
        raise RuntimeError("refusing to apply a blocked ACL reconciliation plan")
    if not plan.satisfiable:
        raise PermissionError(
            "refusing to apply an ACL reconciliation plan with unmet preconditions"
        )

    executed = 0
    for statement in plan.statements:
        connection.execute(text(statement.sql))
        executed += 1
    return executed


def reconcile(
    connection: Connection,
    *,
    runtime_role: str,
    migration_role: str,
    commerce_admin_role: str | None = None,
    schema: str = policy.APPLICATION_SCHEMA,
    dry_run: bool = True,
) -> tuple[Plan, int]:
    """Plan, and apply only when explicitly asked."""
    plan = build_plan(
        connection,
        runtime_role=runtime_role,
        migration_role=migration_role,
        commerce_admin_role=commerce_admin_role,
        schema=schema,
    )
    if dry_run:
        return plan, 0
    return plan, apply_plan(connection, plan)


__all__ = ["Plan", "Statement", "apply_plan", "build_plan", "reconcile"]
