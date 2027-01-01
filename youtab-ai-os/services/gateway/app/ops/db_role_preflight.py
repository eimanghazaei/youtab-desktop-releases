"""Does the live database match the declared policy — exactly?

Every comparison here is equality. "The privileges we wanted are present" is a
statement about the grants we thought to look for; it says nothing about the
ones we did not, and an unexpected ``DELETE`` on the append-only ledger is
exactly the grant nobody would think to look for.

Fail-closed conditions come first, because a verifier that runs against the
wrong database, an empty one, or a schema it does not recognise will happily
report "no findings" — the most dangerous output this module can produce. Before
any privilege is compared it establishes that:

* the connection is PostgreSQL and names the expected database;
* the application schema exists and no unexpected schema does;
* the canonical relation inventory is present — every relation the policy says
  must exist at this schema revision;
* every ACL-bearing relation in the schema is classified.

Only then does it compare privileges, ownership, column ACLs, sequences,
schema and database grants, PUBLIC, role attributes, memberships and default
privileges.

The role names are inputs. Nothing here contains a role name, because a name
written into a verifier is a second source of truth and the one that is wrong is
always the one nobody edited.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from app.ops import db_acl_policy as policy
from app.ops.db_acl_inventory import PUBLIC_GRANTEE, Inventory, read_inventory
from app.ops.db_identifiers import assert_distinct_roles
from sqlalchemy.engine import Connection

#: Severity is not decoration: CRITICAL means a privilege exists that the policy
#: forbids, HIGH means the shape of the deployment is wrong, and both fail.
CRITICAL = "CRITICAL"
HIGH = "HIGH"


@dataclass(frozen=True)
class Finding:
    severity: str
    code: str
    subject: str
    detail: str


@dataclass
class PreflightReport:
    database: str
    runtime_role: str
    migration_role: str
    findings: list[Finding] = field(default_factory=list)
    checked: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.findings

    def add(self, severity: str, code: str, subject: str, detail: str) -> None:
        self.findings.append(Finding(severity, code, subject, detail))

    def to_json(self) -> str:
        return json.dumps(
            {
                "database": self.database,
                "runtime_role": self.runtime_role,
                "migration_role": self.migration_role,
                "ok": self.ok,
                "checked": self.checked,
                "findings": [asdict(finding) for finding in self.findings],
            },
            indent=2,
            sort_keys=True,
        )


def verify(
    connection: Connection,
    *,
    runtime_role: str,
    migration_role: str,
    commerce_admin_role: str | None = None,
    expected_database: str | None = None,
    schema: str = policy.APPLICATION_SCHEMA,
    require_future_governed: bool = False,
) -> PreflightReport:
    """Compare the live database against the declared policy."""
    assert_distinct_roles(runtime_role, migration_role, commerce_admin_role)

    report = PreflightReport(
        database="<unknown>", runtime_role=runtime_role, migration_role=migration_role
    )

    declaration_problems = policy.policy_self_check()
    for problem in declaration_problems:
        report.add(HIGH, "POLICY_INCOHERENT", "app/ops/db_acl_policy.py", problem)
    if declaration_problems:
        return report

    if connection.dialect.name != "postgresql":
        report.add(
            HIGH,
            "NOT_POSTGRESQL",
            connection.dialect.name,
            "ACL verification is meaningless on a non-PostgreSQL backend; refusing to report a "
            "result that would read as a pass",
        )
        return report

    inventory = read_inventory(
        connection,
        schema=schema,
        default_acl_roles=(migration_role,),
        ownership_target_roles=(migration_role,),
        schema_creator_roles=(migration_role,),
        trusted_schema_creator_roles=policy.ALLOWED_SCHEMA_CREATOR_ROLES,
    )
    report.database = inventory.database

    if expected_database is not None and inventory.database != expected_database:
        report.add(
            HIGH,
            "WRONG_DATABASE",
            inventory.database,
            f"connected to {inventory.database!r}, expected {expected_database!r}",
        )
        return report

    # Structural problems that make every privilege comparison below vacuous —
    # an empty database, a missing schema, an inventory that is not the one the
    # caller asked about — stop the run. An unclassified relation or an extra
    # schema is a finding in its own right and does NOT stop it: masking the
    # per-relation comparisons behind one structural finding is how a real
    # mis-grant hides behind a known probe.
    if not _check_shape(
        report, inventory, schema=schema, require_future_governed=require_future_governed
    ):
        return report

    _check_roles(report, inventory, runtime_role=runtime_role, migration_role=migration_role)
    _check_memory_maintenance_role(report, inventory)
    _check_learning_roles(report, inventory)
    _check_commerce_admin(
        report, inventory, commerce_admin_role=commerce_admin_role, runtime_role=runtime_role
    )
    _check_runtime_inbound_memberships(
        report,
        inventory,
        runtime_role=runtime_role,
        commerce_admin_role=commerce_admin_role,
    )
    _check_commerce_admin_inbound_memberships(
        report,
        inventory,
        commerce_admin_role=commerce_admin_role,
    )
    _check_migration_inbound_memberships(
        report,
        inventory,
        migration_role=migration_role,
    )
    _check_relations(report, inventory, runtime_role=runtime_role, migration_role=migration_role)
    _check_columns(report, inventory, runtime_role=runtime_role)
    _check_sequences(report, inventory, runtime_role=runtime_role, migration_role=migration_role)
    _check_schema_and_database(
        report, inventory, runtime_role=runtime_role, migration_role=migration_role, schema=schema
    )
    _check_functions(
        report,
        inventory,
        runtime_role=runtime_role,
        migration_role=migration_role,
    )
    _check_closed_acl_grantees(
        report,
        inventory,
        runtime_role=runtime_role,
        migration_role=migration_role,
        commerce_admin_role=commerce_admin_role,
    )
    _check_acl_provenance(
        report,
        inventory,
        migration_role=migration_role,
    )
    _check_delegable_acl_grants(
        report,
        inventory,
        runtime_role=runtime_role,
        migration_role=migration_role,
        commerce_admin_role=commerce_admin_role,
    )
    _check_default_privileges(report, inventory, runtime_role=runtime_role)
    for defining_role, schema_name, objtype, grantor in sorted(
        inventory.default_acl_grantor_mismatches
    ):
        report.add(
            CRITICAL,
            "DEFAULT_ACL_GRANTOR_MISMATCH",
            f"{defining_role}:{schema_name}:{objtype}",
            f"catalogue grantor is {grantor!r}, not defining role {defining_role!r}",
        )
    return report


# ------------------------------------------------------------- fail closed


def _check_shape(
    report: PreflightReport, inventory: Inventory, *, schema: str, require_future_governed: bool
) -> bool:
    """Returns False when the privilege comparisons would be meaningless."""
    if schema not in inventory.schemas:
        report.add(HIGH, "MISSING_SCHEMA", schema, "the application schema does not exist")
        return False

    unexpected = (
        set(inventory.schemas) - {schema} - policy.ALLOWED_EXTENSION_SCHEMAS - policy.SYSTEM_SCHEMAS
    )
    if unexpected:
        report.add(
            HIGH,
            "UNEXPECTED_SCHEMA",
            ", ".join(sorted(unexpected)),
            "schema(s) present that the policy does not classify; a relation there would be "
            "reachable through a grant this verifier never inspected",
        )

    tables = {
        relation.name for relation in inventory.relations_of_kind(policy.ACL_BEARING_TABLE_KINDS)
    }
    if not tables:
        report.add(
            HIGH,
            "EMPTY_DATABASE",
            schema,
            "no ACL-bearing relation exists; an empty database satisfies every privilege "
            "comparison below and proves nothing",
        )
        return False

    required = policy.expected_present_relations()
    if require_future_governed:
        required = policy.declared_relations()
    missing = sorted(required - tables)
    if missing:
        report.add(
            HIGH,
            "INCOMPLETE_INVENTORY",
            f"{len(missing)} relation(s)",
            f"declared relations absent from the database: {missing[:12]}"
            + (" …" if len(missing) > 12 else ""),
        )

    if not require_future_governed:
        premature = sorted(policy.FUTURE_GOVERNED_TABLES & tables)
        if premature:
            report.add(
                HIGH,
                "UNEXPECTED_FUTURE_RELATION",
                ", ".join(premature),
                "relation(s) that belong to a later schema revision are present, so this "
                "database is not the 0047 schema the caller asked about",
            )

    for relation in inventory.relations:
        if relation.kind in policy.NON_ACL_KINDS or relation.kind == "S":
            continue
        if relation.kind not in policy.ACL_BEARING_TABLE_KINDS:
            report.add(
                HIGH,
                "UNKNOWN_RELATION_KIND",
                relation.name,
                f"relation kind {relation.kind!r} is not classified by the policy",
            )
            continue
        classification = policy.classify_table(relation.name, relation.kind)
        if not classification.classified:
            report.add(
                CRITICAL,
                "UNCLASSIFIED_RELATION",
                relation.name,
                classification.reason,
            )

    report.checked["relations"] = len(tables)
    report.checked["schemas"] = len(inventory.schemas)
    return not any(
        finding.code in {"MISSING_SCHEMA", "EMPTY_DATABASE", "INCOMPLETE_INVENTORY"}
        for finding in report.findings
    )


# ------------------------------------------------------------------- roles


def _check_roles(
    report: PreflightReport, inventory: Inventory, *, runtime_role: str, migration_role: str
) -> None:
    for role in (runtime_role, migration_role):
        if role not in inventory.role_attributes:
            report.add(HIGH, "MISSING_ROLE", role, "role does not exist")
    if runtime_role not in inventory.role_attributes:
        return

    attributes = inventory.role_attributes[runtime_role]
    for attribute in sorted(policy.FORBIDDEN_RUNTIME_ROLE_ATTRIBUTES):
        if attribute not in attributes:
            report.add(
                HIGH,
                "UNREADABLE_ROLE_ATTRIBUTE",
                f"{runtime_role}.{attribute}",
                "the policy forbids an attribute this verifier cannot read",
            )
        elif attributes[attribute]:
            report.add(
                CRITICAL,
                "FORBIDDEN_ROLE_ATTRIBUTE",
                f"{runtime_role}.{attribute}",
                f"the runtime role has {attribute}, which the policy forbids",
            )
    for attribute in sorted(policy.REQUIRED_RUNTIME_ROLE_ATTRIBUTES):
        if not attributes.get(attribute):
            report.add(
                HIGH,
                "MISSING_ROLE_ATTRIBUTE",
                f"{runtime_role}.{attribute}",
                f"the runtime role lacks {attribute}",
            )

    if migration_role in inventory.role_attributes:
        migrator_attributes = inventory.role_attributes[migration_role]
        for attribute in sorted(policy.FORBIDDEN_MIGRATOR_ROLE_ATTRIBUTES):
            if migrator_attributes.get(attribute):
                report.add(
                    CRITICAL,
                    "FORBIDDEN_MIGRATOR_ATTRIBUTE",
                    f"{migration_role}.{attribute}",
                    f"the migration identity has {attribute}; it runs DDL and needs no more",
                )

    migrator_memberships = inventory.role_memberships.get(migration_role, frozenset())
    if migrator_memberships:
        details = [
            {
                "granted": edge.granted,
                "grantor": edge.grantor,
                "inherit": edge.inherit,
                "set": edge.set,
                "admin": edge.admin,
            }
            for edge in sorted(
                (
                    edge
                    for edge in inventory.role_membership_edges
                    if edge.member == migration_role
                ),
                key=lambda item: (item.granted, item.grantor),
            )
        ]
        report.add(
            CRITICAL,
            "UNEXPECTED_MIGRATION_OUTBOUND_MEMBERSHIP",
            migration_role,
            f"the migration identity is a member of undeclared roles: {details}",
        )

    memberships = inventory.role_memberships.get(runtime_role, frozenset())
    unexpected = memberships - policy.EXPECTED_RUNTIME_ROLE_MEMBERSHIPS
    if unexpected:
        report.add(
            CRITICAL,
            "UNEXPECTED_ROLE_MEMBERSHIP",
            runtime_role,
            f"the runtime role is a member of {sorted(unexpected)}; inherited privileges are "
            "privileges, and membership in the migration role would defeat the separation",
        )
    if migration_role in memberships:
        report.add(
            CRITICAL,
            "RUNTIME_INHERITS_MIGRATOR",
            runtime_role,
            "the runtime role can SET ROLE into the migration identity",
        )
    report.checked["roles"] = len(inventory.role_attributes)


def _check_memory_maintenance_role(report: PreflightReport, inventory: Inventory) -> None:
    role = policy.MEMORY_MAINTENANCE_ROLE
    if role not in inventory.role_attributes:
        return
    attributes = inventory.role_attributes[role]
    expected = {
        "rolcanlogin": True,
        "rolinherit": True,
        "rolsuper": False,
        "rolcreatedb": False,
        "rolcreaterole": False,
        "rolreplication": False,
        "rolbypassrls": False,
    }
    for attribute, wanted in expected.items():
        if attributes.get(attribute) is not wanted:
            report.add(
                CRITICAL,
                "MEMORY_MAINTENANCE_ROLE_ATTRIBUTE",
                f"{role}.{attribute}",
                f"attribute is {attributes.get(attribute)!r}, expected {wanted!r}",
            )
    edges = [
        edge
        for edge in inventory.role_membership_edges
        if edge.member == role or edge.granted == role
    ]
    if edges:
        report.add(
            CRITICAL,
            "MEMORY_MAINTENANCE_ROLE_MEMBERSHIP",
            role,
            f"maintenance identity must have no inbound or outbound memberships: {edges!r}",
        )


def _check_learning_roles(report: PreflightReport, inventory: Inventory) -> None:
    """Keep each optional Learning authority closed when it exists."""
    expected = {
        "rolcanlogin": True,
        "rolinherit": False,
        "rolsuper": False,
        "rolcreatedb": False,
        "rolcreaterole": False,
        "rolreplication": False,
        "rolbypassrls": False,
    }
    for role in policy.LEARNING_AUTHORITY_ROLES:
        if role not in inventory.role_attributes:
            continue
        attributes = inventory.role_attributes[role]
        for attribute, wanted in expected.items():
            if attributes.get(attribute) is not wanted:
                report.add(
                    CRITICAL,
                    "LEARNING_ROLE_ATTRIBUTE",
                    f"{role}.{attribute}",
                    f"attribute is {attributes.get(attribute)!r}, expected {wanted!r}",
                )
        edges = [
            edge
            for edge in inventory.role_membership_edges
            if edge.member == role or edge.granted == role
        ]
        if edges:
            report.add(
                CRITICAL,
                "LEARNING_ROLE_MEMBERSHIP",
                role,
                f"Learning authority must have no inbound or outbound memberships: {edges!r}",
            )


def _check_commerce_admin(
    report: PreflightReport,
    inventory: Inventory,
    *,
    commerce_admin_role: str | None,
    runtime_role: str,
) -> None:
    """The commerce-admin identity: runtime membership + the one entitlement write."""
    if not commerce_admin_role:
        return
    if commerce_admin_role not in inventory.role_attributes:
        report.add(
            HIGH, "MISSING_ROLE", commerce_admin_role, "the commerce-admin role does not exist"
        )
        return

    attributes = inventory.role_attributes[commerce_admin_role]
    for attribute in sorted(policy.FORBIDDEN_COMMERCE_ADMIN_ROLE_ATTRIBUTES):
        if attribute not in attributes:
            report.add(
                HIGH,
                "UNREADABLE_ROLE_ATTRIBUTE",
                f"{commerce_admin_role}.{attribute}",
                "the policy forbids an attribute this verifier cannot read",
            )
        elif attributes[attribute]:
            report.add(
                CRITICAL,
                "FORBIDDEN_COMMERCE_ADMIN_ATTRIBUTE",
                f"{commerce_admin_role}.{attribute}",
                f"the commerce-admin role has {attribute}, which the policy forbids",
            )
    for attribute in sorted(policy.REQUIRED_COMMERCE_ADMIN_ROLE_ATTRIBUTES):
        if not attributes.get(attribute):
            report.add(
                HIGH,
                "MISSING_ROLE_ATTRIBUTE",
                f"{commerce_admin_role}.{attribute}",
                f"the commerce-admin role lacks {attribute}",
            )

    memberships = inventory.role_memberships.get(commerce_admin_role, frozenset())
    unexpected = memberships - {runtime_role}
    if unexpected:
        report.add(
            CRITICAL,
            "UNEXPECTED_COMMERCE_ADMIN_MEMBERSHIP",
            commerce_admin_role,
            f"the commerce-admin role is a member of {sorted(unexpected)}; it must be a member of "
            "only the runtime role",
        )
    if runtime_role not in memberships:
        report.add(
            CRITICAL,
            "COMMERCE_ADMIN_NOT_RUNTIME_MEMBER",
            commerce_admin_role,
            "the commerce-admin role is not a member of the runtime role; it must inherit the "
            "runtime role's privileges",
        )
    else:
        runtime_edges = [
            edge
            for edge in inventory.role_membership_edges
            if edge.member == commerce_admin_role and edge.granted == runtime_role
        ]
        expected_options = policy.EXPECTED_COMMERCE_ADMIN_RUNTIME_MEMBERSHIP_OPTIONS
        actual_options = [
            {
                "grantor": edge.grantor,
                "inherit": edge.inherit,
                "set": edge.set,
                "admin": edge.admin,
            }
            for edge in runtime_edges
        ]
        if len(runtime_edges) != 1 or expected_options != {
            "inherit": runtime_edges[0].inherit,
            "set": runtime_edges[0].set,
            "admin": runtime_edges[0].admin,
        }:
            report.add(
                CRITICAL,
                "COMMERCE_ADMIN_MEMBERSHIP_OPTIONS_MISMATCH",
                commerce_admin_role,
                f"runtime membership options are {actual_options}, policy requires "
                f"{expected_options}",
            )

    relations = inventory.relations_of_kind(policy.ACL_BEARING_TABLE_KINDS)
    for relation in relations:
        expected = policy.COMMERCE_ADMIN_TABLE_PRIVILEGES.get(relation.name, frozenset())
        actual = inventory.privileges_for(relation.name, commerce_admin_role)
        if actual != expected:
            report.add(
                CRITICAL,
                "COMMERCE_ADMIN_PRIVILEGE_MISMATCH",
                relation.name,
                f"commerce-admin holds {sorted(actual)}, policy declares {sorted(expected)}",
            )
    report.checked["commerce_admin_relations"] = len(relations)


def _check_runtime_inbound_memberships(
    report: PreflightReport,
    inventory: Inventory,
    *,
    runtime_role: str,
    commerce_admin_role: str | None,
) -> None:
    """Close the runtime role to every undeclared inbound membership edge."""
    allowed = {commerce_admin_role} if commerce_admin_role else set()
    unexpected = [
        edge
        for edge in inventory.role_membership_edges
        if edge.granted == runtime_role and edge.member not in allowed
    ]
    if unexpected:
        details = [
            {
                "member": edge.member,
                "grantor": edge.grantor,
                "inherit": edge.inherit,
                "set": edge.set,
                "admin": edge.admin,
            }
            for edge in sorted(unexpected, key=lambda item: (item.member, item.grantor))
        ]
        report.add(
            CRITICAL,
            "UNEXPECTED_RUNTIME_INBOUND_MEMBERSHIP",
            runtime_role,
            f"undeclared roles can inherit, assume, or delegate runtime authority: {details}",
        )
    report.checked["runtime_inbound_memberships"] = len(
        [edge for edge in inventory.role_membership_edges if edge.granted == runtime_role]
    )


def _check_commerce_admin_inbound_memberships(
    report: PreflightReport,
    inventory: Inventory,
    *,
    commerce_admin_role: str | None,
) -> None:
    if not commerce_admin_role:
        return
    unexpected = [
        edge
        for edge in inventory.role_membership_edges
        if edge.granted == commerce_admin_role
    ]
    if unexpected:
        details = [
            {
                "member": edge.member,
                "grantor": edge.grantor,
                "inherit": edge.inherit,
                "set": edge.set,
                "admin": edge.admin,
            }
            for edge in sorted(unexpected, key=lambda item: (item.member, item.grantor))
        ]
        report.add(
            CRITICAL,
            "UNEXPECTED_COMMERCE_ADMIN_INBOUND_MEMBERSHIP",
            commerce_admin_role,
            f"undeclared roles can inherit, assume, or delegate commerce-admin authority: {details}",
        )
    report.checked["commerce_admin_inbound_memberships"] = len(unexpected)


def _check_migration_inbound_memberships(
    report: PreflightReport,
    inventory: Inventory,
    *,
    migration_role: str,
) -> None:
    unexpected = [
        edge for edge in inventory.role_membership_edges if edge.granted == migration_role
    ]
    if unexpected:
        details = [
            {
                "member": edge.member,
                "grantor": edge.grantor,
                "inherit": edge.inherit,
                "set": edge.set,
                "admin": edge.admin,
            }
            for edge in sorted(unexpected, key=lambda item: (item.member, item.grantor))
        ]
        report.add(
            CRITICAL,
            "UNEXPECTED_MIGRATION_INBOUND_MEMBERSHIP",
            migration_role,
            f"the migration identity has undeclared inbound membership rows: {details}",
        )
    report.checked["migration_inbound_memberships"] = len(unexpected)


def _check_delegable_acl_grants(
    report: PreflightReport,
    inventory: Inventory,
    *,
    runtime_role: str,
    migration_role: str,
    commerce_admin_role: str | None,
) -> None:
    """A declared privilege never implies permission to delegate it onward."""
    protected = {runtime_role, migration_role, PUBLIC_GRANTEE}
    protected.update(
        role
        for role in policy.LEARNING_AUTHORITY_ROLES
        if role in inventory.role_attributes
    )
    if commerce_admin_role:
        protected.add(commerce_admin_role)
    relation_owners = {relation.name: relation.owner for relation in inventory.relations}
    function_owners = {function.identity: function.owner for function in inventory.functions}
    unsafe = []
    for grant in inventory.acl_grants:
        if not grant.grantable or grant.grantee not in protected:
            continue
        owner = {
            "relation": relation_owners.get(grant.object_name),
            "function": function_owners.get(grant.object_name),
            "schema": inventory.schema_owners.get(grant.object_name),
            "database": inventory.database_owner,
        }.get(grant.scope)
        if grant.grantee == owner:
            continue
        unsafe.append(grant)
    for grant in sorted(
        unsafe,
        key=lambda item: (
            item.scope,
            item.object_name,
            item.column,
            item.grantee,
            item.privilege,
            item.grantor,
        ),
    ):
        report.add(
            CRITICAL,
            "UNEXPECTED_GRANT_OPTION",
            grant.object_name,
            f"{grant.grantee!r} may delegate {grant.privilege} on {grant.scope}; "
            f"grantor is {grant.grantor!r}",
        )
    report.checked["delegable_acl_grants"] = len(unsafe)


def _check_closed_acl_grantees(
    report: PreflightReport,
    inventory: Inventory,
    *,
    runtime_role: str,
    migration_role: str,
    commerce_admin_role: str | None,
) -> None:
    unexpected: list[tuple[str, str, str, frozenset[str]]] = []
    database_allowed = {
        inventory.database_owner,
        runtime_role,
        migration_role,
        policy.MEMORY_MAINTENANCE_ROLE,
    }
    database_allowed.update(
        role
        for role in policy.LEARNING_AUTHORITY_ROLES
        if role in inventory.role_attributes
    )
    for grantee, privileges in inventory.database_acls.items():
        if grantee not in database_allowed and privileges:
            unexpected.append(("database", inventory.database, grantee, privileges))

    for schema_name, grantees in inventory.schema_acls.items():
        allowed = {
            inventory.schema_owners.get(schema_name),
            runtime_role,
            migration_role,
            *policy.ALLOWED_SCHEMA_CREATOR_ROLES,
            policy.MEMORY_MAINTENANCE_ROLE,
        }
        allowed.update(
            role
            for role in policy.LEARNING_AUTHORITY_ROLES
            if role in inventory.role_attributes
        )
        for grantee, privileges in grantees.items():
            if grantee not in allowed and privileges:
                unexpected.append(("schema", schema_name, grantee, privileges))

    relations = {relation.name: relation for relation in inventory.relations}
    for object_name, grantees in inventory.table_acls.items():
        relation = relations.get(object_name)
        if relation is None:
            continue
        allowed = {relation.owner, runtime_role, policy.MEMORY_MAINTENANCE_ROLE}
        allowed.update(
            role
            for role in policy.LEARNING_AUTHORITY_ROLES
            if role in inventory.role_attributes
        )
        if commerce_admin_role and relation.kind in policy.ACL_BEARING_TABLE_KINDS:
            allowed.add(commerce_admin_role)
        for grantee, privileges in grantees.items():
            if grantee not in allowed and privileges:
                unexpected.append(("relation", object_name, grantee, privileges))

    for object_name, columns in inventory.column_acls.items():
        relation = relations.get(object_name)
        owner = relation.owner if relation is not None else None
        for column, grantees in columns.items():
            for grantee, privileges in grantees.items():
                if grantee not in {owner, runtime_role} and privileges:
                    unexpected.append(("column", f"{object_name}.{column}", grantee, privileges))

    for scope, object_name, grantee, privileges in sorted(unexpected):
        report.add(
            CRITICAL,
            "UNDECLARED_ACL_GRANTEE",
            object_name,
            f"{grantee!r} holds undeclared {sorted(privileges)} on {scope}",
        )
    report.checked["undeclared_acl_grantees"] = len(unexpected)


def _check_acl_provenance(
    report: PreflightReport,
    inventory: Inventory,
    *,
    migration_role: str,
) -> None:
    """Effective equality is insufficient: every physical row has one owner grantor."""
    relation_owners = {relation.name: relation.owner for relation in inventory.relations}
    function_metadata = {function.identity: function for function in inventory.functions}
    physical: dict[tuple[str, str, str, str, str], list[str]] = {}
    checked = 0
    for grant in inventory.acl_grants:
        if grant.scope == "database":
            canonical = inventory.database_owner
            owner = inventory.database_owner
        elif grant.scope == "schema":
            canonical = inventory.schema_owners.get(grant.object_name)
            owner = canonical
        elif grant.scope in {"relation", "column"}:
            canonical = migration_role
            owner = relation_owners.get(grant.object_name)
        elif grant.scope == "function":
            function = function_metadata.get(grant.object_name)
            if function is None:
                continue
            canonical = migration_role if function.extension is None else function.extension_owner
            owner = function.owner
        else:
            continue
        if grant.grantee == owner:
            continue
        checked += 1
        key = (
            grant.scope,
            grant.object_name,
            grant.column,
            grant.grantee,
            grant.privilege,
        )
        physical.setdefault(key, []).append(grant.grantor)
        if canonical is not None and grant.grantor != canonical:
            report.add(
                CRITICAL,
                "ACL_NONCANONICAL_GRANTOR",
                grant.object_name,
                f"{grant.grantee!r} receives {grant.privilege} from {grant.grantor!r}; "
                f"canonical grantor is {canonical!r}",
            )
    for key, grantors in sorted(physical.items()):
        if len(grantors) > 1:
            scope, object_name, column, grantee, privilege = key
            report.add(
                CRITICAL,
                "ACL_PARALLEL_GRANT",
                object_name,
                f"{grantee!r} receives {privilege} on {scope}"
                f"{f'.{column}' if column else ''} from parallel grantors {sorted(grantors)}",
            )
    report.checked["physical_acl_provenance"] = checked


# --------------------------------------------------------------- relations


def _check_relations(
    report: PreflightReport, inventory: Inventory, *, runtime_role: str, migration_role: str
) -> None:
    compared = 0
    for relation in inventory.relations_of_kind(policy.ACL_BEARING_TABLE_KINDS):
        classification = policy.classify_table(relation.name, relation.kind)
        if not classification.classified:
            continue  # already reported by _check_shape

        actual = inventory.privileges_for(relation.name, runtime_role)
        expected = classification.privileges
        if actual != expected:
            report.add(
                CRITICAL,
                "PRIVILEGE_MISMATCH",
                relation.name,
                f"runtime holds {sorted(actual)}, policy declares {sorted(expected)} "
                f"({classification.category}: {classification.reason})",
            )
        if policy.MEMORY_MAINTENANCE_ROLE in inventory.role_attributes:
            maintenance_actual = inventory.privileges_for(
                relation.name, policy.MEMORY_MAINTENANCE_ROLE
            )
            maintenance_expected = policy.MEMORY_MAINTENANCE_TABLE_PRIVILEGES.get(
                relation.name, frozenset()
            )
            if maintenance_actual != maintenance_expected:
                report.add(
                    CRITICAL,
                    "MEMORY_MAINTENANCE_PRIVILEGE_MISMATCH",
                    relation.name,
                    f"maintenance holds {sorted(maintenance_actual)}, policy declares "
                    f"{sorted(maintenance_expected)}",
                )
        learning_policies = policy.LEARNING_AUTHORITY_TABLE_PRIVILEGES
        for role, table_policy in learning_policies.items():
            if role not in inventory.role_attributes:
                continue
            actual_learning = inventory.privileges_for(relation.name, role)
            expected_learning = table_policy.get(relation.name, frozenset())
            if actual_learning != expected_learning:
                report.add(
                    CRITICAL,
                    "LEARNING_PRIVILEGE_MISMATCH",
                    relation.name,
                    f"{role!r} holds {sorted(actual_learning)}, policy declares "
                    f"{sorted(expected_learning)}",
                )
        compared += 1

        if relation.owner == runtime_role:
            report.add(
                CRITICAL,
                "RUNTIME_OWNS_RELATION",
                relation.name,
                "the runtime role owns this relation; an owner can ALTER, DROP and re-grant it "
                "regardless of any GRANT",
            )
        elif relation.owner != migration_role:
            report.add(
                HIGH,
                "UNEXPECTED_OWNER",
                relation.name,
                f"owned by {relation.owner!r}, expected the migration identity",
            )

        public_privileges = inventory.privileges_for(relation.name, PUBLIC_GRANTEE)
        if public_privileges:
            report.add(
                CRITICAL,
                "PUBLIC_GRANT_ON_RELATION",
                relation.name,
                f"PUBLIC holds {sorted(public_privileges)}; every role including the runtime "
                "inherits it",
            )
    report.checked["relation_acls"] = compared


def _check_columns(report: PreflightReport, inventory: Inventory, *, runtime_role: str) -> None:
    inspected = 0
    for relation in sorted(policy.COLUMN_AUDITED_RELATIONS):
        columns = inventory.column_acls.get(relation, {})
        inspected += 1
        expected_for_relation = policy.EXPECTED_COLUMN_PRIVILEGES.get(relation, {})
        for column, grantees in sorted(columns.items()):
            actual = grantees.get(runtime_role, frozenset())
            expected = frozenset(expected_for_relation.get(column, frozenset()))
            if actual != expected:
                report.add(
                    CRITICAL,
                    "COLUMN_PRIVILEGE_MISMATCH",
                    f"{relation}.{column}",
                    f"runtime holds column-level {sorted(actual)}, policy declares "
                    f"{sorted(expected)}; a column grant is invisible to a table-level check",
                )
            public_privileges = grantees.get(PUBLIC_GRANTEE, frozenset())
            if public_privileges:
                report.add(
                    CRITICAL,
                    "PUBLIC_COLUMN_GRANT",
                    f"{relation}.{column}",
                    f"PUBLIC holds column-level {sorted(public_privileges)}",
                )
            for role in policy.LEARNING_AUTHORITY_ROLES:
                if role in inventory.role_attributes and grantees.get(role, frozenset()):
                    report.add(
                        CRITICAL,
                        "LEARNING_COLUMN_PRIVILEGE_MISMATCH",
                        f"{relation}.{column}",
                        f"{role!r} must hold no column-level privileges",
                    )
    report.checked["columns_audited_relations"] = inspected


def _check_sequences(
    report: PreflightReport, inventory: Inventory, *, runtime_role: str, migration_role: str
) -> None:
    compared = 0
    for sequence in inventory.relations_of_kind({"S"}):
        owning_table = inventory.sequence_owners.get(sequence.name)
        expected = policy.expected_sequence_privileges(owning_table)
        actual = inventory.privileges_for(sequence.name, runtime_role)
        if actual != expected:
            report.add(
                CRITICAL,
                "SEQUENCE_PRIVILEGE_MISMATCH",
                sequence.name,
                f"runtime holds {sorted(actual)}, policy declares {sorted(expected)} "
                f"(owning table: {owning_table!r})",
            )
        if policy.MEMORY_MAINTENANCE_ROLE in inventory.role_attributes:
            maintenance_actual = inventory.privileges_for(
                sequence.name, policy.MEMORY_MAINTENANCE_ROLE
            )
            maintenance_expected = (
                policy.EXPECTED_SEQUENCE_PRIVILEGES
                if owning_table in policy.MEMORY_MAINTENANCE_SEQUENCE_TABLES
                else frozenset()
            )
            if maintenance_actual != maintenance_expected:
                report.add(
                    CRITICAL,
                    "MEMORY_MAINTENANCE_SEQUENCE_MISMATCH",
                    sequence.name,
                    f"maintenance holds {sorted(maintenance_actual)}, policy declares "
                    f"{sorted(maintenance_expected)}",
                )
        for role in policy.LEARNING_AUTHORITY_ROLES:
            if role not in inventory.role_attributes:
                continue
            actual_learning = inventory.privileges_for(sequence.name, role)
            if actual_learning:
                report.add(
                    CRITICAL,
                    "LEARNING_SEQUENCE_MISMATCH",
                    sequence.name,
                    f"{role!r} holds {sorted(actual_learning)}, policy declares []",
                )
        if sequence.owner == runtime_role:
            report.add(
                CRITICAL,
                "RUNTIME_OWNS_SEQUENCE",
                sequence.name,
                "the runtime role owns this sequence",
            )
        elif sequence.owner != migration_role:
            report.add(
                HIGH,
                "UNEXPECTED_SEQUENCE_OWNER",
                sequence.name,
                f"owned by {sequence.owner!r}, expected the migration identity",
            )
        if inventory.privileges_for(sequence.name, PUBLIC_GRANTEE):
            report.add(
                CRITICAL, "PUBLIC_GRANT_ON_SEQUENCE", sequence.name, "PUBLIC holds privileges"
            )
        compared += 1
    report.checked["sequences"] = compared


def _check_schema_and_database(
    report: PreflightReport,
    inventory: Inventory,
    *,
    runtime_role: str,
    migration_role: str,
    schema: str,
) -> None:
    schema_acl = inventory.schema_acls.get(schema, {})
    actual = schema_acl.get(runtime_role, frozenset())
    if actual != policy.EXPECTED_SCHEMA_PRIVILEGES:
        report.add(
            CRITICAL,
            "SCHEMA_PRIVILEGE_MISMATCH",
            schema,
            f"runtime holds {sorted(actual)}, policy declares "
            f"{sorted(policy.EXPECTED_SCHEMA_PRIVILEGES)}",
        )
    public_schema = schema_acl.get(PUBLIC_GRANTEE, frozenset())
    if public_schema != policy.EXPECTED_PUBLIC_SCHEMA_PRIVILEGES:
        report.add(
            CRITICAL,
            "PUBLIC_SCHEMA_PRIVILEGE",
            schema,
            f"PUBLIC holds {sorted(public_schema)} on the application schema; CREATE there "
            "would let any role add objects it then owns",
        )
    if policy.MEMORY_MAINTENANCE_ROLE in inventory.role_attributes:
        maintenance_schema = schema_acl.get(policy.MEMORY_MAINTENANCE_ROLE, frozenset())
        if maintenance_schema != policy.EXPECTED_SCHEMA_PRIVILEGES:
            report.add(
                CRITICAL,
                "MEMORY_MAINTENANCE_SCHEMA_MISMATCH",
                schema,
                f"maintenance holds {sorted(maintenance_schema)}",
            )
    for role in policy.LEARNING_AUTHORITY_ROLES:
        if role not in inventory.role_attributes:
            continue
        learning_schema = schema_acl.get(role, frozenset())
        if learning_schema != policy.EXPECTED_SCHEMA_PRIVILEGES:
            report.add(
                CRITICAL,
                "LEARNING_SCHEMA_MISMATCH",
                schema,
                f"{role!r} holds {sorted(learning_schema)}, policy declares "
                f"{sorted(policy.EXPECTED_SCHEMA_PRIVILEGES)}",
            )

    actual_database = inventory.database_acls.get(runtime_role, frozenset())
    if actual_database != policy.EXPECTED_DATABASE_PRIVILEGES:
        report.add(
            CRITICAL,
            "DATABASE_PRIVILEGE_MISMATCH",
            inventory.database,
            f"runtime holds {sorted(actual_database)}, policy declares "
            f"{sorted(policy.EXPECTED_DATABASE_PRIVILEGES)}",
        )
    public_database = inventory.database_acls.get(PUBLIC_GRANTEE, frozenset())
    if public_database != policy.EXPECTED_PUBLIC_DATABASE_PRIVILEGES:
        report.add(
            CRITICAL,
            "PUBLIC_DATABASE_PRIVILEGE",
            inventory.database,
            f"PUBLIC holds {sorted(public_database)} on the database",
        )
    if policy.MEMORY_MAINTENANCE_ROLE in inventory.role_attributes:
        maintenance_database = inventory.database_acls.get(
            policy.MEMORY_MAINTENANCE_ROLE, frozenset()
        )
        if maintenance_database != policy.EXPECTED_DATABASE_PRIVILEGES:
            report.add(
                CRITICAL,
                "MEMORY_MAINTENANCE_DATABASE_MISMATCH",
                inventory.database,
                f"maintenance holds {sorted(maintenance_database)}",
            )
    for role in policy.LEARNING_AUTHORITY_ROLES:
        if role not in inventory.role_attributes:
            continue
        learning_database = inventory.database_acls.get(role, frozenset())
        if learning_database != policy.EXPECTED_DATABASE_PRIVILEGES:
            report.add(
                CRITICAL,
                "LEARNING_DATABASE_MISMATCH",
                inventory.database,
                f"{role!r} holds {sorted(learning_database)}, policy declares "
                f"{sorted(policy.EXPECTED_DATABASE_PRIVILEGES)}",
            )

    migrator_schema = schema_acl.get(migration_role, frozenset())
    if migrator_schema != policy.EXPECTED_MIGRATOR_SCHEMA_PRIVILEGES:
        report.add(
            HIGH,
            "MIGRATOR_SCHEMA_PRIVILEGE_MISMATCH",
            schema,
            f"migration identity holds {sorted(migrator_schema)}, policy declares "
            f"{sorted(policy.EXPECTED_MIGRATOR_SCHEMA_PRIVILEGES)}",
        )
    migrator_database = inventory.database_acls.get(migration_role, frozenset())
    if migrator_database != policy.EXPECTED_MIGRATOR_DATABASE_PRIVILEGES:
        report.add(
            HIGH,
            "MIGRATOR_DATABASE_PRIVILEGE_MISMATCH",
            inventory.database,
            f"migration identity holds {sorted(migrator_database)}, policy declares "
            f"{sorted(policy.EXPECTED_MIGRATOR_DATABASE_PRIVILEGES)}",
        )
    for creator, is_superuser in sorted(inventory.schema_creators.items()):
        if (
            creator != migration_role
            and not is_superuser
            and creator not in policy.ALLOWED_SCHEMA_CREATOR_ROLES
            and creator != inventory.database_owner
        ):
            report.add(
                CRITICAL,
                "UNDECLARED_SCHEMA_CREATOR",
                schema,
                f"non-superuser role {creator!r} can create future application routines",
            )
    report.checked["schema_creators"] = len(inventory.schema_creators)


def _check_functions(
    report: PreflightReport,
    inventory: Inventory,
    *,
    runtime_role: str,
    migration_role: str,
) -> None:
    for function in inventory.functions:
        grantees = inventory.function_acls.get(function.identity, {})
        expected_owner = migration_role if function.extension is None else function.extension_owner
        if expected_owner is None:
            report.add(
                CRITICAL,
                "FUNCTION_POLICY_REFUSED",
                function.identity,
                "extension membership has no resolvable extension owner",
            )
        elif function.owner != expected_owner:
            report.add(
                CRITICAL,
                "FUNCTION_OWNER_MISMATCH",
                function.identity,
                f"owner is {function.owner!r}, policy requires {expected_owner!r}",
            )
        principals: dict[str, str | None] = {
            runtime_role: "runtime",
            PUBLIC_GRANTEE: "PUBLIC",
        }
        principals.update(
            {
                role: None
                for role in policy.LEARNING_AUTHORITY_ROLES
                if role in inventory.role_attributes
            }
        )
        targets = set(grantees) | set(principals)
        targets.discard(function.owner)
        for grantee in sorted(targets):
            label = principals.get(grantee)
            try:
                expected = (
                    policy.expected_function_privileges(
                        function.identity,
                        label,
                        extension=function.extension,
                        security_definer=function.security_definer,
                    )
                    if label is not None
                    else frozenset()
                )
            except ValueError as error:
                report.add(CRITICAL, "FUNCTION_POLICY_REFUSED", function.identity, str(error))
                continue
            actual = grantees.get(grantee, frozenset())
            if actual != expected:
                report.add(
                    CRITICAL if function.security_definer else HIGH,
                    "FUNCTION_PRIVILEGE_MISMATCH",
                    function.identity,
                    f"{label or 'role ' + repr(grantee)} holds {sorted(actual)}, "
                    f"policy declares {sorted(expected)}; "
                    f"security_definer={function.security_definer}",
                )
    report.checked["functions"] = len(inventory.functions)


def _check_default_privileges(
    report: PreflightReport, inventory: Inventory, *, runtime_role: str
) -> None:
    for (defining_role, schema_name, objtype), grantees in sorted(inventory.default_acls.items()):
        for grantee, granted in sorted(grantees.items()):
            learning_self_acl = (
                defining_role == grantee
                and defining_role in policy.LEARNING_AUTHORITY_ROLES
            )
            if (grantee == defining_role and not learning_self_acl) or not granted:
                continue
            label = (
                "PUBLIC"
                if grantee == PUBLIC_GRANTEE
                else "runtime role"
                if grantee == runtime_role
                else f"role {grantee!r}"
            )
            report.add(
                CRITICAL,
                "DEFAULT_PRIVILEGE_TO_PUBLIC"
                if grantee == PUBLIC_GRANTEE
                else "DEFAULT_PRIVILEGE_TO_RUNTIME"
                if grantee == runtime_role
                else "DEFAULT_PRIVILEGE_TO_ROLE",
                f"{defining_role}:{schema_name}:{objtype}",
                f"future objects would be created with {sorted(granted)} for {label}; "
                "classification must be deliberate, so the default is nothing",
            )
    report.checked["default_acl_entries"] = len(inventory.default_acls)


def summarize(report: PreflightReport) -> str:
    if report.ok:
        checked = ", ".join(f"{key}={value}" for key, value in sorted(report.checked.items()))
        return f"PASS: database {report.database} matches the declared ACL policy ({checked})"
    lines = [f"FAIL: {len(report.findings)} finding(s) against {report.database}"]
    for finding in report.findings:
        lines.append(f"  [{finding.severity}] {finding.code} {finding.subject}: {finding.detail}")
    return "\n".join(lines)


__all__ = ["CRITICAL", "Finding", "HIGH", "PreflightReport", "summarize", "verify"]
