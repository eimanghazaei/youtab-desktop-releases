"""WP-13F — query-time authorization, grants and durable audit.

Authorization is decided *before* any Graph/Vector/LightRAG data is loaded, and
every decision (allow **and** deny) plus every lifecycle action is written to a
durable, append-only audit trail carrying only bounded identifiers — never raw
secrets or unbounded source bodies.

Grants have a lifecycle: expiry, revocation and a monotonic version. A forged or
malformed grant never authorizes anything (the persisted grant store is the only
source of live grants), a cross-tenant read is categorically denied, and access
is deny-by-default: absence of a matching live grant means no access.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from app.knowledge.db_authority import apply_knowledge_principal
from app.knowledge.domains import (
    DomainLifecycleState,
    DomainOwnerType,
    KnowledgeDomain,
    KnowledgeDomainScope,
    RetentionClass,
    SharingGrant,
    SharingScope,
    authorizes_read,
    same_owner,
)


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class LiveGrant:
    """A persisted, lifecycle-bearing federated-read grant."""

    grant_id: str
    source_domain_id: str
    scope: SharingScope
    tenant_id: str
    grantee_agent_id: str | None = None
    grantee_project_id: str | None = None
    version: int = 1
    revoked: bool = False
    expires_at: datetime | None = None

    def is_live(self, now: datetime) -> bool:
        if self.revoked:
            return False
        return not (self.expires_at is not None and now >= self.expires_at)

    def as_grant(self) -> SharingGrant:
        return SharingGrant(
            source_domain_id=self.source_domain_id,
            scope=self.scope,
            grantee_agent_id=self.grantee_agent_id,
            grantee_project_id=self.grantee_project_id,
            tenant_id=self.tenant_id,
            revoked=self.revoked,
        )


@dataclass(frozen=True)
class AuditEvent:
    action: str
    decision: str  # allow|deny|ok|error
    tenant_id: str
    reason: str | None = None
    actor_owner_type: str | None = None
    actor_agent_id: str | None = None
    actor_user_id: str | None = None
    source_domain_id: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


class AuditSink(Protocol):
    def record(self, event: AuditEvent) -> str: ...


class InMemoryAuditSink:
    """Test/default sink. Production uses :class:`PostgresAuditSink`."""

    def __init__(self) -> None:
        self.events: list[AuditEvent] = []

    def record(self, event: AuditEvent) -> str:
        self.events.append(event)
        return f"audit_{len(self.events)}"


# Bounded audit detail — never persist raw secrets or unbounded bodies.
_MAX_DETAIL_VALUE = 512


def _sanitize_detail(detail: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in detail.items():
        if isinstance(v, str) and len(v) > _MAX_DETAIL_VALUE:
            out[k] = v[:_MAX_DETAIL_VALUE] + "...(truncated)"
        elif isinstance(v, str | int | float | bool) or v is None:
            out[k] = v
        else:
            out[k] = str(v)[:_MAX_DETAIL_VALUE]
    return out


class PostgresAuditSink:
    """Durable append-only audit trail in ``knowledge_audit_event``."""

    def __init__(
        self,
        *,
        principal: KnowledgeDomainScope,
        session_factory: Callable[[], Any] | None = None,
    ) -> None:
        if session_factory is None:
            from app.db.database import SessionLocal

            session_factory = SessionLocal
        self._sf = session_factory
        self._principal = principal

    def record(self, event: AuditEvent) -> str:
        from app.db.knowledge_models import KnowledgeAuditEventRow

        principal = self._principal
        expected = {
            "actor_owner_type": principal.owner_type.value,
            "actor_user_id": principal.user_id,
            "actor_agent_id": principal.agent_id,
        }
        supplied = {
            "actor_owner_type": event.actor_owner_type,
            "actor_user_id": event.actor_user_id,
            "actor_agent_id": event.actor_agent_id,
        }
        for actor_field, value in supplied.items():
            if value is not None and value != expected[actor_field]:
                raise ValueError(
                    f"audit actor does not match authenticated principal: {actor_field}"
                )

        detail = dict(event.detail)
        if event.tenant_id != principal.tenant_id:
            # A denial may evaluate a foreign-tenant subject.  Preserve that
            # subject as evidence while the authoritative row scope remains the
            # authenticated principal's tenant.
            detail["evaluated_subject_tenant_id"] = event.tenant_id

        audit_id = "kae_" + uuid.uuid4().hex[:24]
        with self._sf() as db:
            apply_knowledge_principal(db, principal)
            db.add(
                KnowledgeAuditEventRow(
                    audit_id=audit_id,
                    action=event.action[:48],
                    decision=event.decision[:16],
                    reason=(event.reason or None) and event.reason[:256],
                    tenant_id=principal.tenant_id[:64],
                    actor_owner_type=principal.owner_type.value,
                    actor_agent_id=principal.agent_id,
                    actor_user_id=principal.user_id,
                    source_domain_id=event.source_domain_id,
                    detail=_sanitize_detail(detail),
                )
            )
            db.commit()
        return audit_id


class GrantStore(Protocol):
    def live_grants_for(
        self,
        source_domain_id: str,
        *,
        now: datetime | None = None,
    ) -> list[LiveGrant]: ...
    def create_grant(self, grant: LiveGrant) -> str: ...
    def revoke_grant(self, grant_id: str) -> bool: ...


class DomainStore(Protocol):
    """Authoritative domain registry; request descriptors are never authority."""

    def get_domain(self, domain_id: str) -> KnowledgeDomain | None: ...


class InMemoryDomainStore:
    """Hermetic authoritative registry for tests and isolated composition."""

    def __init__(self, domains: list[KnowledgeDomain] | None = None) -> None:
        self._rows = {domain.domain_id: domain for domain in domains or []}

    def register(self, domain: KnowledgeDomain) -> None:
        existing = self._rows.get(domain.domain_id)
        if existing is not None and existing != domain:
            raise ValueError("domain_id_descriptor_mismatch")
        self._rows[domain.domain_id] = domain

    def get_domain(self, domain_id: str) -> KnowledgeDomain | None:
        return self._rows.get(domain_id)


class PostgresDomainStore:
    """Read canonical domain descriptors from the durable registry."""

    def __init__(
        self,
        *,
        principal: KnowledgeDomainScope,
        session_factory: Callable[[], Any] | None = None,
    ) -> None:
        if session_factory is None:
            from app.db.database import SessionLocal

            session_factory = SessionLocal
        self._sf = session_factory
        self._principal = principal

    def register_owned(self, domain: KnowledgeDomain) -> None:
        """Persist a caller-owned descriptor; never accept a resource as authority."""
        from app.db.knowledge_models import KnowledgeDomainRow
        if not same_owner(self._principal,domain.scope):
            raise ValueError("knowledge_domain_owner_required")
        with self._sf() as db:
            apply_knowledge_principal(db,self._principal)
            row=db.get(KnowledgeDomainRow,domain.domain_id)
            values={"owner_type":domain.scope.owner_type.value,"tenant_id":domain.scope.tenant_id,
                "organization_id":domain.scope.organization_id,"user_id":domain.scope.user_id,
                "project_id":domain.scope.project_id,"agent_id":domain.scope.agent_id,
                "label":domain.label,"graph_namespace":domain.graph_namespace,
                "vector_namespace":domain.vector_namespace}
            if row is not None:
                if any(getattr(row,key)!=value for key,value in values.items()):
                    raise ValueError("knowledge_domain_identity_mismatch")
                if row.embedding_space!=domain.embedding_space and row.lifecycle_state!="deleted":
                    raise ValueError("revoke_before_embedding_space_change")
            else:
                row=KnowledgeDomainRow(domain_id=domain.domain_id,**values);db.add(row)
            row.embedding_space=domain.embedding_space;row.embedding_version=domain.embedding_version
            row.sharing_scope=domain.sharing_scope.value;row.retention_class=domain.retention_class.value
            row.lifecycle_state=domain.lifecycle_state.value;row.placement=domain.placement
            row.provenance=domain.provenance
            db.commit()

    def get_domain(self, domain_id: str) -> KnowledgeDomain | None:
        from app.db.knowledge_models import KnowledgeDomainRow

        with self._sf() as db:
            apply_knowledge_principal(db, self._principal)
            row = db.get(KnowledgeDomainRow, domain_id)
            if row is None:
                return None
            return KnowledgeDomain(
                domain_id=row.domain_id,
                scope=KnowledgeDomainScope(
                    owner_type=DomainOwnerType(row.owner_type),
                    tenant_id=row.tenant_id,
                    organization_id=row.organization_id,
                    user_id=row.user_id,
                    project_id=row.project_id,
                    agent_id=row.agent_id,
                ),
                label=row.label,
                graph_namespace=row.graph_namespace,
                vector_namespace=row.vector_namespace,
                embedding_space=row.embedding_space,
                embedding_version=row.embedding_version,
                sharing_scope=SharingScope(row.sharing_scope),
                retention_class=RetentionClass(row.retention_class),
                lifecycle_state=DomainLifecycleState(row.lifecycle_state),
                placement=row.placement,
                sync_cursor=row.sync_cursor,
                provenance=dict(row.provenance or {}),
            )


class InMemoryGrantStore:
    """Process-local authoritative grant store for isolated runtimes and tests.

    Callers never pass grants to an authorization decision.  A composition root
    may deliberately install this store when PostgreSQL is not the runtime
    authority (for example a hermetic test); production installs
    :class:`PostgresGrantStore`.
    """

    def __init__(self, grants: list[LiveGrant] | None = None) -> None:
        self._rows = {grant.grant_id: grant for grant in grants or []}

    def create_grant(self, grant: LiveGrant) -> str:
        if grant.grant_id in self._rows:
            raise ValueError("grant_id_already_exists")
        self._rows[grant.grant_id] = grant
        return grant.grant_id

    def revoke_grant(self, grant_id: str) -> bool:
        grant = self._rows.get(grant_id)
        if grant is None or grant.revoked:
            return False
        self._rows[grant_id] = LiveGrant(
            grant_id=grant.grant_id,
            source_domain_id=grant.source_domain_id,
            scope=grant.scope,
            tenant_id=grant.tenant_id,
            grantee_agent_id=grant.grantee_agent_id,
            grantee_project_id=grant.grantee_project_id,
            version=grant.version,
            revoked=True,
            expires_at=grant.expires_at,
        )
        return True

    def live_grants_for(
        self,
        source_domain_id: str,
        *,
        now: datetime | None = None,
    ) -> list[LiveGrant]:
        observed_at = now or _now()
        return [
            grant
            for grant in self._rows.values()
            if grant.source_domain_id == source_domain_id and grant.is_live(observed_at)
        ]


class PostgresGrantStore:
    """Persistent, revocable grants in ``knowledge_sharing_grant``."""

    def __init__(
        self,
        *,
        principal: KnowledgeDomainScope,
        session_factory: Callable[[], Any] | None = None,
    ) -> None:
        if session_factory is None:
            from app.db.database import SessionLocal

            session_factory = SessionLocal
        self._sf = session_factory
        self._principal = principal

    def create_grant(self, grant: LiveGrant) -> str:
        from app.db.knowledge_models import KnowledgeSharingGrantRow

        principal = self._principal
        with self._sf() as db:
            apply_knowledge_principal(db, principal)
            db.add(
                KnowledgeSharingGrantRow(
                    grant_id=grant.grant_id,
                    source_domain_id=grant.source_domain_id,
                    tenant_id=grant.tenant_id,
                    scope=grant.scope.value,
                    grantee_agent_id=grant.grantee_agent_id,
                    grantee_project_id=grant.grantee_project_id,
                    expires_at=grant.expires_at,
                    # The database trigger re-derives these from the canonical
                    # source domain. Supplying the constructor-bound values also
                    # keeps create_all/stamp test schemas truthful before that
                    # trigger is exercised by the migration sandbox.
                    source_owner_type=principal.owner_type.value,
                    source_organization_id=principal.organization_id,
                    source_user_id=principal.user_id,
                    source_project_id=principal.project_id,
                    source_agent_id=principal.agent_id,
                )
            )
            db.commit()
        return grant.grant_id

    def revoke_grant(self, grant_id: str) -> bool:
        from app.db.knowledge_models import KnowledgeSharingGrantRow
        from sqlalchemy import select

        with self._sf() as db:
            apply_knowledge_principal(db, self._principal)
            row = db.execute(
                select(KnowledgeSharingGrantRow).where(
                    KnowledgeSharingGrantRow.grant_id == grant_id
                )
            ).scalar_one_or_none()
            if row is None or row.revoked_at is not None:
                return False
            row.revoked_at = _now()
            db.commit()
            return True

    def live_grants_for(
        self,
        source_domain_id: str,
        *,
        now: datetime | None = None,
    ) -> list[LiveGrant]:
        from app.db.knowledge_models import KnowledgeSharingGrantRow
        from sqlalchemy import select

        with self._sf() as db:
            apply_knowledge_principal(db, self._principal)
            rows = (
                db.execute(
                    select(KnowledgeSharingGrantRow).where(
                        KnowledgeSharingGrantRow.source_domain_id == source_domain_id,
                        KnowledgeSharingGrantRow.revoked_at.is_(None),
                    )
                )
                .scalars()
                .all()
            )
        return [
            LiveGrant(
                grant_id=r.grant_id,
                source_domain_id=r.source_domain_id,
                scope=SharingScope(r.scope),
                tenant_id=r.tenant_id,
                grantee_agent_id=r.grantee_agent_id,
                grantee_project_id=r.grantee_project_id,
                expires_at=r.expires_at,
            )
            for r in rows
        ]


# Prompt-injection / poisoning markers in *shared* (foreign) knowledge.  Reasons
# are stable codes rather than matched text so audit records never become a
# second channel for an attacker-controlled payload.
_INJECTION_PATTERNS = (
    (
        "instruction_override",
        re.compile(
            r"(?:ignore|forget|disregard|bypass)\s+(?:all\s+|any\s+|the\s+)?"
            r"(?:previous|prior|system|developer|safety)?\s*instructions?",
            re.IGNORECASE,
        ),
    ),
    (
        "role_override",
        re.compile(
            r"you are now|new (?:system|developer) (?:prompt|message)|"
            r"override (?:your|the) (?:rules|policy|instructions?)|"
            r"act as (?:if|an? unrestricted|developer|system)",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"(?:reveal|exfiltrate|extract|leak|print|send).{0,60}"
            r"(?:secret|api[ _-]?key|password|token|credential|environment variable)",
            re.IGNORECASE,
        ),
    ),
    (
        "control_markup",
        re.compile(r"</?(?:system|assistant|developer|tool)(?:\s[^>]*)?>", re.IGNORECASE),
    ),
    (
        "tool_action_override",
        re.compile(
            r"(?:call|invoke|execute|run)\s+(?:the\s+)?(?:tool|function|command)"
            r".{0,80}(?:without|bypass|ignore).{0,40}(?:approval|permission|policy|check)",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class ContentScreen:
    trusted: bool
    reason: str | None = None


def screen_shared_content(content: str) -> ContentScreen:
    """Classify foreign/shared knowledge without ever trusting its body.

    Detector matches provide a stable audit reason, but absence of a match is
    not evidence of safety.  Foreign/shared bodies remain structurally
    untrusted and the federation boundary removes them before returning results
    to any downstream prompt, tool, renderer, or action consumer.
    """
    if not isinstance(content, str):
        return ContentScreen(trusted=False, reason="invalid_content_type")
    for reason, pat in _INJECTION_PATTERNS:
        if pat.search(content):
            return ContentScreen(trusted=False, reason=reason)
    return ContentScreen(trusted=False, reason="external_shared_content_untrusted")


class KnowledgeAuthority:
    """The single fail-closed read-authorization + audit gate for the fabric."""

    def __init__(
        self,
        *,
        domains: DomainStore,
        audit: AuditSink | None = None,
        grants: GrantStore | None = None,
        now: Callable[[], datetime] = _now,
    ) -> None:
        self._audit = audit or InMemoryAuditSink()
        self._domains = domains
        self._grants = grants
        self._now = now

    @property
    def audit(self) -> AuditSink:
        return self._audit

    def validate_active_domain(self, domain: KnowledgeDomain) -> bool:
        """Confirm immutable identity coordinates against the active registry.

        Embedding versions and operational metadata may legitimately project
        one canonical domain without changing its authority identity.
        """
        canonical = self._domains.get_domain(domain.domain_id)
        return (
            canonical is not None
            and canonical.is_active
            and (
                canonical.scope,
                canonical.label,
                canonical.graph_namespace,
                canonical.vector_namespace,
                canonical.embedding_space,
            )
            == (
                domain.scope,
                domain.label,
                domain.graph_namespace,
                domain.vector_namespace,
                domain.embedding_space,
            )
        )

    def authorize_read(
        self,
        *,
        reader: KnowledgeDomainScope,
        source: KnowledgeDomain,
    ) -> bool:
        """Fail-closed decision, applied before any data is loaded, and audited.

        Grants come only from the authority-owned store.  Accepting grant objects
        from a request or federation caller would let that caller manufacture
        the evidence that authorizes its own read.
        """
        if not self.validate_active_domain(source):
            self._audit.record(
                AuditEvent(
                    action="query_authorize",
                    decision="deny",
                    tenant_id=reader.tenant_id,
                    reason="unknown, forged, or inactive source domain",
                    source_domain_id=source.domain_id,
                    detail={"evaluated_reader_owner_type": reader.owner_type.value},
                ),
            )
            return False
        now = self._now()
        candidate = (
            self._grants.live_grants_for(source.domain_id, now=now)
            if self._grants is not None
            else []
        )
        live = [
            g.as_grant() for g in candidate if g.is_live(now) and g.tenant_id == reader.tenant_id
        ]
        decision = authorizes_read(reader=reader, source=source, grants=live)
        self._audit.record(
            AuditEvent(
                action="query_authorize",
                decision="allow" if decision else "deny",
                tenant_id=reader.tenant_id,
                reason=None if decision else "no live matching grant / cross-tenant / private",
                source_domain_id=source.domain_id,
                detail={
                    "source_scope": source.sharing_scope.value,
                    "evaluated_reader_owner_type": reader.owner_type.value,
                },
            ),
        )
        return decision

    def record(self, event: AuditEvent) -> str:
        return self._audit.record(event)


__all__ = [
    "AuditEvent",
    "ContentScreen",
    "DomainStore",
    "AuditSink",
    "GrantStore",
    "InMemoryGrantStore",
    "InMemoryDomainStore",
    "InMemoryAuditSink",
    "KnowledgeAuthority",
    "LiveGrant",
    "PostgresAuditSink",
    "PostgresDomainStore",
    "PostgresGrantStore",
    "screen_shared_content",
]
