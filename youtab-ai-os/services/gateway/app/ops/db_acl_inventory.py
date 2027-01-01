"""What the server actually says, read from the catalogues.

Every privilege question here is answered from ``pg_catalog`` via
``aclexplode`` rather than from ``information_schema``. The views in
``information_schema`` are filtered by what the *current* role can see: a
verifier connected as one identity can be shown a truthful-looking empty result
for grants that exist. ``pg_class.relacl`` and friends are the storage itself,
so the answer does not depend on who is asking.

A ``NULL`` ACL column means "default privileges", which is not the same as "no
privileges": for a database it means PUBLIC holds ``CONNECT`` and ``TEMPORARY``,
for a table it means owner-only, for a function it means PUBLIC holds
``EXECUTE``. Treating NULL as empty is how a PUBLIC grant becomes invisible.

Normalising it
--------------
``aclexplode(NULL)`` returns **no rows**, so a reader that passes the raw column
reports a freshly created database as having no grants at all — including no
PUBLIC grants — when in fact PUBLIC can connect to it. Every ACL column here is
therefore normalised through ``COALESCE(col, acldefault(type, owner))``, which
is PostgreSQL's own answer to "what does NULL mean here", so the inventory
always describes *effective* privileges rather than *explicit* ones.

This is not a refinement. Reading the raw column made the implicit PUBLIC grants
on a database unplannable until something else had materialised a ``datacl``,
which is the entire reason reconciliation used to need a second pass: pass one
granted something, pass two could finally see what to revoke. Normalised, the
first plan is complete and one transaction is enough.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection

#: ``aclexplode`` reports a grantee OID of 0 for PUBLIC.
PUBLIC_GRANTEE = "PUBLIC"


@dataclass(frozen=True)
class Relation:
    name: str
    kind: str
    owner: str
    schema: str
    #: Whether the identity that read this inventory may GRANT/REVOKE on it —
    #: i.e. owns it, is a member of its owner, or is a superuser. Read from the
    #: server via ``pg_has_role``; never inferred from the role name.
    administrable: bool = True


@dataclass(frozen=True)
class Function:
    """A schema-qualified, overload-safe function identity from PostgreSQL.

    ``identity`` is produced entirely by the server from catalogue identifiers
    and ``pg_get_function_identity_arguments``.  It is therefore both the
    stable inventory key and safe SQL target for ``GRANT/REVOKE ON FUNCTION``;
    no request or configuration text is interpolated into it.
    """

    identity: str
    owner: str
    schema: str
    security_definer: bool
    extension: str | None
    extension_owner: str | None
    object_type: str
    administrable: bool = True


@dataclass(frozen=True)
class RoleMembership:
    """One grantor-specific row from ``pg_auth_members``.

    PostgreSQL 16 can retain more than one row for the same member/granted-role
    pair when different grantors created the membership.  Keeping the grantor
    is therefore required both to detect every effective edge and to render a
    revoke that removes the intended row rather than an arbitrary one.
    """

    member: str
    granted: str
    grantor: str
    inherit: bool
    set: bool
    admin: bool


@dataclass(frozen=True)
class AclGrant:
    """One grantor-specific privilege row returned by ``aclexplode``."""

    scope: str
    object_name: str
    grantee: str
    privilege: str
    grantor: str
    grantable: bool
    column: str = ""


@dataclass
class Inventory:
    """One consistent read of the database's privilege state."""

    database: str
    schemas: list[str] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    #: relation -> grantee -> privileges
    table_acls: dict[str, dict[str, frozenset[str]]] = field(default_factory=dict)
    #: relation -> column -> grantee -> privileges
    column_acls: dict[str, dict[str, dict[str, frozenset[str]]]] = field(default_factory=dict)
    #: schema -> grantee -> privileges
    schema_acls: dict[str, dict[str, frozenset[str]]] = field(default_factory=dict)
    #: grantee -> privileges on the connected database
    database_acls: dict[str, frozenset[str]] = field(default_factory=dict)
    #: function signature -> grantee -> privileges
    function_acls: dict[str, dict[str, frozenset[str]]] = field(default_factory=dict)
    #: Physical ACL rows. Aggregate maps above answer effective-access checks;
    #: this list makes revocation complete across delegated/multiple grantors.
    acl_grants: list[AclGrant] = field(default_factory=list)
    functions: list[Function] = field(default_factory=list)
    #: sequence -> owning table (None when the sequence is standalone)
    sequence_owners: dict[str, str | None] = field(default_factory=dict)
    #: role -> attribute -> bool
    role_attributes: dict[str, dict[str, bool]] = field(default_factory=dict)
    #: role -> roles it is a member of
    role_memberships: dict[str, frozenset[str]] = field(default_factory=dict)
    #: Every physical membership edge, including its grantor.
    role_membership_edges: list[RoleMembership] = field(default_factory=list)
    #: (member, granted role) -> effective PostgreSQL 16 options, OR-ed across
    #: every grantor-specific row.  This compatibility view is deliberately
    #: conservative: one ADMIN/SET/INHERIT-capable row cannot be hidden by a
    #: later catalogue row with weaker options.
    role_membership_options: dict[tuple[str, str], dict[str, bool]] = field(
        default_factory=dict
    )
    #: (defining role, schema, object type) -> grantee -> privileges
    default_acls: dict[tuple[str, str, str], dict[str, frozenset[str]]] = field(
        default_factory=dict
    )
    #: defining role -> whether the reading identity may alter its defaults
    default_acl_administrable: dict[str, bool] = field(default_factory=dict)
    #: Catalogue rows that violate PostgreSQL's defining-role grantor invariant.
    default_acl_grantor_mismatches: list[tuple[str, str, str, str]] = field(
        default_factory=list
    )
    #: target role -> whether current user may SET ROLE to it
    role_administrable: dict[str, bool] = field(default_factory=dict)
    #: (target role, schema) -> whether the target may own objects there
    role_schema_create: dict[tuple[str, str], bool] = field(default_factory=dict)

    # -- what the identity that read this inventory is allowed to change -------
    #
    # A GRANT or REVOKE is legal only for the object's owner (or a member of it,
    # or a superuser). The reconciler runs as the MIGRATION identity, which owns
    # the relations it created and usually owns neither the database nor the
    # schema — so "this statement is required" and "this statement can be run
    # here" are different questions, and answering only the first produces a plan
    # that fails halfway or never converges.
    current_user: str = ""
    current_user_is_superuser: bool = False
    database_owner: str = ""
    database_administrable: bool = False
    #: schema -> (owner, administrable by the reading identity)
    schema_owners: dict[str, str] = field(default_factory=dict)
    schema_administrable: dict[str, bool] = field(default_factory=dict)
    #: non-system role -> whether it is a superuser and can create in app schema
    schema_creators: dict[str, bool] = field(default_factory=dict)
    #: roles with CREATE in their current session (not merely after SET ROLE)
    effective_schema_creators: set[str] = field(default_factory=set)
    #: candidate role -> permitted creator roles it can SET, direct or transitive
    schema_creator_set_targets: dict[str, frozenset[str]] = field(default_factory=dict)

    def relation_administrable(self, name: str) -> bool:
        for relation in self.relations:
            if relation.name == name:
                return relation.administrable
        return False

    def relations_of_kind(self, kinds: Iterable[str]) -> list[Relation]:
        wanted = set(kinds)
        return [relation for relation in self.relations if relation.kind in wanted]

    def privileges_for(self, relation: str, grantee: str) -> frozenset[str]:
        return self.table_acls.get(relation, {}).get(grantee, frozenset())

    def function_administrable(self, identity: str) -> bool:
        return any(item.identity == identity and item.administrable for item in self.functions)

    def grants_for(
        self,
        scope: str,
        object_name: str,
        grantee: str,
        *,
        column: str = "",
    ) -> list[AclGrant]:
        return [
            grant
            for grant in self.acl_grants
            if grant.scope == scope
            and grant.object_name == object_name
            and grant.grantee == grantee
            and grant.column == column
        ]


def _rows(connection: Connection, sql: str, **params: Any) -> list[Any]:
    return list(connection.execute(text(sql), params).fetchall())


def _grantee(name: str | None) -> str:
    """A grantee OID of 0 means PUBLIC, which arrives here as ``None``."""
    if name is None or name in ("", "-"):
        return PUBLIC_GRANTEE
    return name


def read_inventory(
    connection: Connection,
    *,
    schema: str,
    default_acl_roles: Iterable[str] = (),
    ownership_target_roles: Iterable[str] = (),
    schema_creator_roles: Iterable[str] = (),
    trusted_schema_creator_roles: Iterable[str] = (),
) -> Inventory:
    """Read every privilege-bearing object in one connection."""
    database = _rows(connection, "SELECT current_database()")[0][0]
    inventory = Inventory(database=database)

    inventory.schemas = [
        row[0]
        for row in _rows(
            connection,
            "SELECT nspname FROM pg_namespace "
            "WHERE nspname NOT LIKE 'pg\\_%' AND nspname <> 'information_schema' "
            "ORDER BY nspname",
        )
    ]

    # Who is asking, and what may they legally change? `pg_has_role(oid,'USAGE')`
    # is evaluated for the CURRENT user by the server itself and is true for a
    # superuser, the owner, and any member of the owner — which is exactly the
    # set of identities PostgreSQL will accept a GRANT or REVOKE from.
    current_user, is_superuser, database_owner, database_administrable = _rows(
        connection,
        """
        SELECT current_user,
               COALESCE((SELECT r.rolsuper FROM pg_roles r WHERE r.rolname = current_user), false),
               pg_get_userbyid(d.datdba),
               pg_has_role(d.datdba, 'USAGE')
          FROM pg_database d
         WHERE d.datname = current_database()
        """,
    )[0]
    inventory.current_user = current_user
    inventory.current_user_is_superuser = bool(is_superuser)
    inventory.database_owner = database_owner
    inventory.database_administrable = bool(database_administrable)

    for role, settable in _rows(
        connection,
        "SELECT rolname, pg_has_role(oid, 'SET') FROM pg_roles",
    ):
        inventory.role_administrable[role] = bool(settable)

    for schema_name, owner, administrable in _rows(
        connection,
        """
        SELECT n.nspname, pg_get_userbyid(n.nspowner), pg_has_role(n.nspowner, 'USAGE')
          FROM pg_namespace n
         WHERE n.nspname NOT LIKE 'pg\\_%' AND n.nspname <> 'information_schema'
        """,
    ):
        inventory.schema_owners[schema_name] = owner
        inventory.schema_administrable[schema_name] = bool(administrable)

    for creator, is_superuser in _rows(
        connection,
        """
        SELECT r.rolname, r.rolsuper
          FROM pg_roles r
         WHERE has_schema_privilege(r.oid, :schema, 'CREATE')
         ORDER BY r.rolname
        """,
        schema=schema,
    ):
        inventory.schema_creators[creator] = bool(is_superuser)
        inventory.effective_schema_creators.add(creator)

    for name, kind, owner, nspname, administrable in _rows(
        connection,
        """
        SELECT c.relname, c.relkind::text, pg_get_userbyid(c.relowner), n.nspname,
               pg_has_role(c.relowner, 'USAGE')
          FROM pg_class c
          JOIN pg_namespace n ON n.oid = c.relnamespace
         WHERE n.nspname = :schema
         ORDER BY c.relname
        """,
        schema=schema,
    ):
        inventory.relations.append(
            Relation(
                name=name, kind=kind, owner=owner, schema=nspname,
                administrable=bool(administrable),
            )
        )

    for relation, grantee, privilege, grantor, grantable in _rows(
        connection,
        """
        SELECT c.relname,
               CASE WHEN a.grantee = 0 THEN NULL ELSE pg_get_userbyid(a.grantee) END,
               a.privilege_type, pg_get_userbyid(a.grantor), a.is_grantable
          FROM pg_class c
          JOIN pg_namespace n ON n.oid = c.relnamespace
          CROSS JOIN LATERAL aclexplode(
                 COALESCE(c.relacl,
                          acldefault(CASE WHEN c.relkind = 'S' THEN 's' ELSE 'r' END::"char",
                                     c.relowner))) a
         WHERE n.nspname = :schema
        """,
        schema=schema,
    ):
        bucket = inventory.table_acls.setdefault(relation, {})
        who = _grantee(grantee)
        bucket[who] = bucket.get(who, frozenset()) | {privilege}
        inventory.acl_grants.append(
            AclGrant("relation", relation, who, privilege, grantor, bool(grantable))
        )

    for relation, column, grantee, privilege, grantor, grantable in _rows(
        connection,
        """
        SELECT c.relname, att.attname,
               CASE WHEN a.grantee = 0 THEN NULL ELSE pg_get_userbyid(a.grantee) END,
               a.privilege_type, pg_get_userbyid(a.grantor), a.is_grantable
          FROM pg_class c
          JOIN pg_namespace n ON n.oid = c.relnamespace
          JOIN pg_attribute att ON att.attrelid = c.oid AND att.attnum > 0 AND NOT att.attisdropped
          CROSS JOIN LATERAL aclexplode(COALESCE(att.attacl, acldefault('c', c.relowner))) a
         WHERE n.nspname = :schema
        """,
        schema=schema,
    ):
        columns = inventory.column_acls.setdefault(relation, {})
        grantees = columns.setdefault(column, {})
        who = _grantee(grantee)
        grantees[who] = grantees.get(who, frozenset()) | {privilege}
        inventory.acl_grants.append(
            AclGrant(
                "column", relation, who, privilege, grantor, bool(grantable), column=column
            )
        )

    for schema_name, grantee, privilege, grantor, grantable in _rows(
        connection,
        """
        SELECT n.nspname,
               CASE WHEN a.grantee = 0 THEN NULL ELSE pg_get_userbyid(a.grantee) END,
               a.privilege_type, pg_get_userbyid(a.grantor), a.is_grantable
          FROM pg_namespace n
          CROSS JOIN LATERAL aclexplode(COALESCE(n.nspacl, acldefault('n', n.nspowner))) a
         WHERE n.nspname NOT LIKE 'pg\\_%' AND n.nspname <> 'information_schema'
        """,
    ):
        bucket = inventory.schema_acls.setdefault(schema_name, {})
        who = _grantee(grantee)
        bucket[who] = bucket.get(who, frozenset()) | {privilege}
        inventory.acl_grants.append(
            AclGrant("schema", schema_name, who, privilege, grantor, bool(grantable))
        )

    for grantee, privilege, grantor, grantable in _rows(
        connection,
        """
        SELECT CASE WHEN a.grantee = 0 THEN NULL ELSE pg_get_userbyid(a.grantee) END,
               a.privilege_type, pg_get_userbyid(a.grantor), a.is_grantable
          FROM pg_database d
          CROSS JOIN LATERAL aclexplode(COALESCE(d.datacl, acldefault('d', d.datdba))) a
         WHERE d.datname = current_database()
        """,
    ):
        who = _grantee(grantee)
        inventory.database_acls[who] = inventory.database_acls.get(who, frozenset()) | {privilege}
        inventory.acl_grants.append(
            AclGrant("database", database, who, privilege, grantor, bool(grantable))
        )

    for (
        identity,
        owner,
        schema_name,
        security_definer,
        extension,
        extension_owner,
        object_type,
        administrable,
    ) in _rows(
        connection,
        """
        SELECT format('%I.%I(%s)', n.nspname, p.proname,
                      pg_get_function_identity_arguments(p.oid)),
               pg_get_userbyid(p.proowner), n.nspname,
               p.prosecdef, e.extname, pg_get_userbyid(e.extowner),
               CASE p.prokind
                   WHEN 'p' THEN 'PROCEDURE'
                   WHEN 'a' THEN 'AGGREGATE'
                   ELSE 'FUNCTION'
               END,
               pg_has_role(p.proowner, 'USAGE')
          FROM pg_proc p
          JOIN pg_namespace n ON n.oid = p.pronamespace
          LEFT JOIN pg_depend d
            ON d.classid = 'pg_proc'::regclass
           AND d.objid = p.oid
           AND d.deptype = 'e'
          LEFT JOIN pg_extension e ON e.oid = d.refobjid
         WHERE n.nspname = :schema
         ORDER BY 1
        """,
        schema=schema,
    ):
        inventory.functions.append(
            Function(
                identity=identity,
                owner=owner,
                schema=schema_name,
                security_definer=bool(security_definer),
                extension=extension,
                extension_owner=extension_owner,
                object_type=object_type,
                administrable=bool(administrable),
            )
        )

    owner_targets = list(ownership_target_roles) + [
        function.extension_owner
        for function in inventory.functions
        if function.extension_owner is not None
    ]
    for target_role in dict.fromkeys(owner_targets):
        authority = _rows(
            connection,
            """
            SELECT pg_has_role(r.oid, 'SET'),
                   has_schema_privilege(r.oid, :schema, 'CREATE')
              FROM pg_roles r
             WHERE r.rolname = :role
            """,
            role=target_role,
            schema=schema,
        )
        if authority:
            inventory.role_administrable[target_role] = bool(authority[0][0])
            inventory.role_schema_create[(target_role, schema)] = bool(authority[0][1])

    for identity, grantee, privilege, grantor, grantable in _rows(
        connection,
        """
        SELECT format('%I.%I(%s)', n.nspname, p.proname,
                      pg_get_function_identity_arguments(p.oid)),
               CASE WHEN a.grantee = 0 THEN NULL ELSE pg_get_userbyid(a.grantee) END,
               a.privilege_type, pg_get_userbyid(a.grantor), a.is_grantable
          FROM pg_proc p
          JOIN pg_namespace n ON n.oid = p.pronamespace
          CROSS JOIN LATERAL aclexplode(COALESCE(p.proacl, acldefault('f', p.proowner))) a
         WHERE n.nspname = :schema
        """,
        schema=schema,
    ):
        bucket = inventory.function_acls.setdefault(identity, {})
        who = _grantee(grantee)
        bucket[who] = bucket.get(who, frozenset()) | {privilege}
        inventory.acl_grants.append(
            AclGrant("function", identity, who, privilege, grantor, bool(grantable))
        )

    for sequence in inventory.relations_of_kind({"S"}):
        inventory.sequence_owners[sequence.name] = None
    for sequence_name, table_name in _rows(
        connection,
        """
        SELECT s.relname, t.relname
          FROM pg_class s
          JOIN pg_namespace n ON n.oid = s.relnamespace
          JOIN pg_depend d ON d.objid = s.oid AND d.classid = 'pg_class'::regclass
          JOIN pg_class t ON t.oid = d.refobjid
         WHERE s.relkind = 'S' AND n.nspname = :schema AND d.deptype IN ('a', 'i')
        """,
        schema=schema,
    ):
        inventory.sequence_owners[sequence_name] = table_name

    for row in _rows(
        connection,
        """
        SELECT rolname, rolsuper, rolcreatedb, rolcreaterole, rolreplication,
               rolbypassrls, rolcanlogin, rolinherit
          FROM pg_roles
         WHERE rolname NOT LIKE 'pg\\_%'
        """,
    ):
        inventory.role_attributes[row[0]] = {
            "rolsuper": bool(row[1]),
            "rolcreatedb": bool(row[2]),
            "rolcreaterole": bool(row[3]),
            "rolreplication": bool(row[4]),
            "rolbypassrls": bool(row[5]),
            "rolcanlogin": bool(row[6]),
            "rolinherit": bool(row[7]),
        }

    for member, granted, grantor, inherit_option, set_option, admin_option in _rows(
        connection,
        """
        SELECT m.rolname, g.rolname, pg_get_userbyid(am.grantor),
               am.inherit_option, am.set_option, am.admin_option
          FROM pg_auth_members am
          JOIN pg_roles m ON m.oid = am.member
          JOIN pg_roles g ON g.oid = am.roleid
        """,
    ):
        inventory.role_memberships[member] = inventory.role_memberships.get(
            member, frozenset()
        ) | {granted}
        edge = RoleMembership(
            member=member,
            granted=granted,
            grantor=grantor,
            inherit=bool(inherit_option),
            set=bool(set_option),
            admin=bool(admin_option),
        )
        inventory.role_membership_edges.append(edge)
        membership_key = (member, granted)
        aggregate = inventory.role_membership_options.setdefault(
            membership_key, {"inherit": False, "set": False, "admin": False}
        )
        aggregate["inherit"] = aggregate["inherit"] or edge.inherit
        aggregate["set"] = aggregate["set"] or edge.set
        aggregate["admin"] = aggregate["admin"] or edge.admin

    all_role_superusers = {
        role: bool(is_superuser)
        for role, is_superuser in _rows(
            connection,
            "SELECT rolname, rolsuper FROM pg_roles",
        )
    }
    role_set_targets: dict[str, frozenset[str]] = {}
    for candidate, target in _rows(
        connection,
        """
        SELECT candidate.rolname, target.rolname
          FROM pg_roles candidate
          CROSS JOIN pg_roles target
         WHERE candidate.oid <> target.oid
           AND pg_has_role(candidate.oid, target.oid, 'SET')
        """,
    ):
        role_set_targets[candidate] = role_set_targets.get(candidate, frozenset()) | {target}

    creator_authority = set(schema_creator_roles)
    changed = True
    while changed:
        before = len(creator_authority)
        for candidate, targets in role_set_targets.items():
            if targets & creator_authority:
                creator_authority.add(candidate)
        for (member, granted), options in inventory.role_membership_options.items():
            if options["admin"] and granted in creator_authority:
                creator_authority.add(member)
        changed = len(creator_authority) != before

    declared_creator_targets = set(schema_creator_roles)
    for creator in creator_authority:
        inventory.schema_creators[creator] = all_role_superusers.get(creator, False)
        reachable_targets = role_set_targets.get(creator, frozenset()) & declared_creator_targets
        if reachable_targets:
            inventory.schema_creator_set_targets[creator] = reachable_targets

    for defining_role, schema_name, objtype, grantee, privilege, grantor in _rows(
        connection,
        """
        SELECT pg_get_userbyid(d.defaclrole),
               COALESCE(n.nspname, ''),
               d.defaclobjtype::text,
               CASE WHEN a.grantee = 0 THEN NULL ELSE pg_get_userbyid(a.grantee) END,
               a.privilege_type, pg_get_userbyid(a.grantor)
          FROM pg_default_acl d
          LEFT JOIN pg_namespace n ON n.oid = d.defaclnamespace
          CROSS JOIN LATERAL aclexplode(d.defaclacl) a
        """,
    ):
        default_key = (defining_role, schema_name, objtype)
        bucket = inventory.default_acls.setdefault(default_key, {})
        who = _grantee(grantee)
        bucket[who] = bucket.get(who, frozenset()) | {privilege}
        if grantor != defining_role:
            inventory.default_acl_grantor_mismatches.append(
                (defining_role, schema_name, objtype, grantor)
            )

    # pg_default_acl stores only deviations.  With no row, PostgreSQL's global
    # function default is still EXECUTE TO PUBLIC.  A schema-specific REVOKE
    # cannot subtract that global grant (per-schema defaults only add), so the
    # effective row must be materialised at schema ``''``. Explicit per-schema
    # rows were inventoried above and are reconciled independently.
    trusted_creators = set(trusted_schema_creator_roles)
    effective_default_roles = list(default_acl_roles) + [
        role
        for role in inventory.effective_schema_creators
        if not inventory.schema_creators.get(role, False) and role not in trusted_creators
    ]
    for defining_role in dict.fromkeys(effective_default_roles):
        authority = _rows(
            connection,
            "SELECT pg_has_role(r.oid, 'USAGE') FROM pg_roles r WHERE r.rolname = :role",
            role=defining_role,
        )
        if authority:
            inventory.default_acl_administrable[defining_role] = bool(authority[0][0])
        for grantee, privilege, grantor in _rows(
            connection,
            """
            SELECT CASE WHEN a.grantee = 0 THEN NULL ELSE pg_get_userbyid(a.grantee) END,
                   a.privilege_type, pg_get_userbyid(a.grantor)
              FROM pg_roles r
              LEFT JOIN pg_default_acl d
                ON d.defaclrole = r.oid
               AND d.defaclnamespace = 0
               AND d.defaclobjtype = 'f'
              CROSS JOIN LATERAL aclexplode(
                  COALESCE(d.defaclacl, acldefault('f', r.oid))
              ) a
             WHERE r.rolname = :role
            """,
            role=defining_role,
        ):
            default_key = (defining_role, "", "f")
            bucket = inventory.default_acls.setdefault(default_key, {})
            who = _grantee(grantee)
            bucket[who] = bucket.get(who, frozenset()) | {privilege}
            if grantor != defining_role:
                inventory.default_acl_grantor_mismatches.append(
                    (defining_role, "", "f", grantor)
                )

    return inventory


__all__ = [
    "AclGrant",
    "Function",
    "Inventory",
    "PUBLIC_GRANTEE",
    "Relation",
    "RoleMembership",
    "read_inventory",
]
