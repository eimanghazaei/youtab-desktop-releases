"""WP-13A — the provider-neutral Knowledge Domain contract.

A *knowledge domain* is an independently owned, scoped, queryable, exportable and
lifecycle-managed knowledge space. Every Agent owns its own domain(s); Simorgh
owns its own; the pre-existing owner-scoped shared Memory continuity is a
distinct domain kind that is preserved, not replaced.

Independence is **structural and enforceable** through the isolation keys below —
not "one physical store per agent." A shared Qdrant cluster or one PostgreSQL
graph may host many domains, provided every read is scope-filtered *before* data
is loaded and one domain can be exported/migrated/deleted without touching
another. This module owns those keys and the fail-closed authorization decision;
it imports no storage or vendor SDK, so business logic never couples to Qdrant,
a graph database, or LightRAG.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DomainOwnerType(str, Enum):
    """Who owns a knowledge domain."""

    SIMORGH = "simorgh"  # global/system cognitive knowledge
    AGENT = "agent"  # a single Agent's private knowledge
    OWNER_MEMORY = "owner_memory"  # the pre-existing owner-scoped shared Memory


class SharingScope(str, Enum):
    """How far a domain's knowledge may be shared. Access is default-deny; a scope
    only *widens* reach when an explicit grant matches it."""

    PRIVATE = "private"
    OWNER_CONTINUITY = "owner_continuity"  # the existing cross-surface owner memory
    SIMORGH_SHARED = "simorgh_shared"
    SELECTED_AGENTS = "selected_agents"
    PROJECT = "project"
    TENANT = "tenant"
    GLOBAL = "global"  # only with explicit Owner-level authorization


class RetentionClass(str, Enum):
    EPHEMERAL = "ephemeral"
    USER_MANAGED = "user_managed"
    SYSTEM_RETAINED = "system_retained"


class DomainLifecycleState(str, Enum):
    ACTIVE = "active"
    EXPORTING = "exporting"
    MIGRATING = "migrating"
    DELETED = "deleted"


#: The isolation keys that make a domain independent + enforceable. Every stored
#: node/edge/vector point carries these, and every query must filter on the
#: owning-scope subset *before* loading data.
ISOLATION_KEYS: tuple[str, ...] = (
    "tenant_id",
    "organization_id",
    "user_id",
    "project_id",
    "agent_id",
    "knowledge_domain_id",
    "graph_namespace",
    "vector_namespace",
    "embedding_space",
)

_SEGMENT = re.compile(r"[^a-zA-Z0-9]+")


def _seg(value: str | None) -> str:
    """Sanitize one identifier segment for use inside a namespace string."""
    if not value:
        return "_"
    return _SEGMENT.sub("-", value).strip("-").lower() or "_"


@dataclass(frozen=True)
class KnowledgeDomainScope:
    """The ownership/tenancy coordinates of a domain (no storage detail)."""

    owner_type: DomainOwnerType
    tenant_id: str
    organization_id: str | None = None
    user_id: str | None = None
    project_id: str | None = None
    agent_id: str | None = None

    def __post_init__(self) -> None:
        if not self.tenant_id:
            raise ValueError("tenant_id is mandatory for every knowledge domain")
        if self.owner_type is DomainOwnerType.AGENT and not self.agent_id:
            raise ValueError("an AGENT-owned domain requires agent_id")


def derive_domain_id(scope: KnowledgeDomainScope, *, label: str = "default") -> str:
    """Deterministic, content-addressed domain id from its scope + label.

    Same scope+label always maps to the same id (idempotent registration); a
    different owner/tenant/user/project/agent maps to a different id, so two
    Agents can never collide onto one domain.
    """
    parts = (
        scope.owner_type.value,
        scope.tenant_id,
        scope.organization_id or "",
        scope.user_id or "",
        scope.project_id or "",
        scope.agent_id or "",
        label,
    )
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]
    return f"kd_{scope.owner_type.value}_{digest}"


def graph_namespace_for(scope: KnowledgeDomainScope, *, label: str = "default") -> str:
    """The graph namespace string for a domain — an opaque, collision-free key the
    graph backend partitions on. Independence is by this key, not by process."""
    owner = _seg(scope.agent_id if scope.owner_type is DomainOwnerType.AGENT else scope.user_id)
    # Human-readable segments aid operations; the domain digest is the actual
    # collision boundary and includes tenant/org/user/project/agent/label.
    digest = derive_domain_id(scope, label=label).rsplit("_", 1)[-1]
    return f"g:{_seg(scope.tenant_id)}:{scope.owner_type.value}:{owner}:{_seg(label)}:{digest}"


def vector_namespace_for(scope: KnowledgeDomainScope, *, label: str = "default") -> str:
    """The vector namespace string for a domain (same independence guarantee)."""
    owner = _seg(scope.agent_id if scope.owner_type is DomainOwnerType.AGENT else scope.user_id)
    digest = derive_domain_id(scope, label=label).rsplit("_", 1)[-1]
    return f"v:{_seg(scope.tenant_id)}:{scope.owner_type.value}:{owner}:{_seg(label)}:{digest}"


def same_owner(reader: KnowledgeDomainScope, source: KnowledgeDomainScope) -> bool:
    """Exact authenticated-principal equality across every ownership coordinate."""
    return (
        reader.owner_type is source.owner_type
        and reader.tenant_id == source.tenant_id
        and (reader.organization_id or None) == (source.organization_id or None)
        and (reader.agent_id or None) == (source.agent_id or None)
        and (reader.user_id or None) == (source.user_id or None)
        and (reader.project_id or None) == (source.project_id or None)
    )


@dataclass(frozen=True)
class KnowledgeDomain:
    """A registered, independently-managed knowledge domain."""

    domain_id: str
    scope: KnowledgeDomainScope
    label: str
    graph_namespace: str
    vector_namespace: str
    embedding_space: str
    embedding_version: int
    sharing_scope: SharingScope
    retention_class: RetentionClass
    lifecycle_state: DomainLifecycleState
    placement: str  # e.g. "local", "vps:<id>" — future physical placement, no logic coupling
    sync_cursor: str | None = None
    lineage: tuple[str, ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return self.lifecycle_state is DomainLifecycleState.ACTIVE

    @property
    def isolation(self) -> dict[str, str | None]:
        """The full isolation-key map every stored item and every query carries."""
        s = self.scope
        return {
            "tenant_id": s.tenant_id,
            "organization_id": s.organization_id,
            "user_id": s.user_id,
            "project_id": s.project_id,
            "agent_id": s.agent_id,
            "knowledge_domain_id": self.domain_id,
            "graph_namespace": self.graph_namespace,
            "vector_namespace": self.vector_namespace,
            "embedding_space": self.embedding_space,
        }


def new_domain(
    scope: KnowledgeDomainScope,
    *,
    label: str = "default",
    embedding_space: str = "default",
    embedding_version: int = 1,
    sharing_scope: SharingScope = SharingScope.PRIVATE,
    retention_class: RetentionClass = RetentionClass.SYSTEM_RETAINED,
    placement: str = "local",
    provenance: dict[str, Any] | None = None,
) -> KnowledgeDomain:
    """Build a domain descriptor with derived, collision-free namespaces."""
    return KnowledgeDomain(
        domain_id=derive_domain_id(scope, label=label),
        scope=scope,
        label=label,
        graph_namespace=graph_namespace_for(scope, label=label),
        vector_namespace=vector_namespace_for(scope, label=label),
        embedding_space=embedding_space,
        embedding_version=embedding_version,
        sharing_scope=sharing_scope,
        retention_class=retention_class,
        lifecycle_state=DomainLifecycleState.ACTIVE,
        placement=placement,
        provenance=dict(provenance or {}),
    )


@dataclass(frozen=True)
class SharingGrant:
    """An explicit authorization for a reader to access a source domain.

    Absence of a matching grant means **no access** (default-deny). A grant never
    moves or copies the source; it only authorizes federated read.
    """

    source_domain_id: str
    scope: SharingScope
    grantee_agent_id: str | None = None  # for SELECTED_AGENTS
    grantee_project_id: str | None = None  # for PROJECT
    tenant_id: str = ""
    revoked: bool = False


def authorizes_read(
    *,
    reader: KnowledgeDomainScope,
    source: KnowledgeDomain,
    grants: list[SharingGrant],
) -> bool:
    """Fail-closed federated-read decision: may ``reader`` read ``source``?

    A reader always reads its own domain. Cross-domain reads require a live grant
    whose scope matches the reader. Cross-tenant is never authorized here.
    """
    s = source.scope
    # Same owner identity → always allowed (reading your own domain).
    if same_owner(reader, s):
        return True
    # Cross-tenant is categorically denied regardless of grants.
    if reader.tenant_id != s.tenant_id:
        return False
    for g in grants:
        if g.revoked or g.source_domain_id != source.domain_id:
            continue
        if g.scope is SharingScope.TENANT and g.tenant_id == reader.tenant_id:
            return True
        if g.scope is SharingScope.SIMORGH_SHARED and reader.owner_type is DomainOwnerType.SIMORGH:
            return True
        if (
            g.scope is SharingScope.SELECTED_AGENTS
            and reader.owner_type is DomainOwnerType.AGENT
            and g.grantee_agent_id == reader.agent_id
            and (reader.organization_id or None) == (s.organization_id or None)
            and (reader.user_id or None) == (s.user_id or None)
            and (reader.project_id or None) == (s.project_id or None)
        ):
            return True
        if (
            g.scope is SharingScope.PROJECT
            and reader.project_id is not None
            and g.grantee_project_id == reader.project_id
            and (reader.organization_id or None) == (s.organization_id or None)
        ):
            return True
        if g.scope is SharingScope.GLOBAL:
            return True
    return False


__all__ = [
    "ISOLATION_KEYS",
    "DomainLifecycleState",
    "DomainOwnerType",
    "KnowledgeDomain",
    "KnowledgeDomainScope",
    "RetentionClass",
    "SharingGrant",
    "SharingScope",
    "authorizes_read",
    "derive_domain_id",
    "graph_namespace_for",
    "new_domain",
    "same_owner",
    "vector_namespace_for",
]
