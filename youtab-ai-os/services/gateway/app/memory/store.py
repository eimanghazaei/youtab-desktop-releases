"""Postgres adapter for the memory subsystem.

This module is **not** part of the public surface. Agents and routes go
through the ``MemoryBus`` exclusively. The adapter speaks SQLAlchemy 2.x
with the existing synchronous ``Session`` (matches the project's house style).
Async migration is on the Phase 8 hardening list.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from app.db.cognitive_memory_models import (
    MemoryArtifact,
    MemoryEngineering,
    MemoryReflectionLink,
)
from app.db.database import MemoryMaintenanceSessionLocal, SessionLocal
from app.db.principal_context import DatabasePrincipalContext, apply_database_principal
from app.memory.authority import (
    MEMORY_AUTHORITY_POLICY_EPOCH,
    MemoryAuthorityValidationError,
    MemoryConsentBasis,
    MemoryWriteAuthority,
    validate_delete_authority,
    validate_reflection_authority,
    validate_write_authority,
)
from app.memory.contradiction.recall import not_superseded
from app.memory.embedding.persistence import record_embedding_identity
from app.memory.models import (
    MemoryAudit,
    MemoryAuthorityDecision,
    MemoryEntity,
    MemoryEpisodic,
    MemoryOutbox,
    MemoryProcedure,
    MemoryReflection,
    MemoryReflectionGrantConsumption,
    MemorySemantic,
    MemoryShortTerm,
)
from app.memory.ownership import (
    MemoryOwnershipScope,
    episodic_scope_clause,
    run_scope_clause,
)
from app.memory.tombstone import (
    STATE_ARCHIVED,
    STATE_FORGOTTEN,
    ForgetDisposition,
    ForgetOutcome,
    not_forgotten,
    recallable,
    tombstone_id_for,
)
from app.memory.types import (
    MemoryEvent,
    MemoryKind,
    MemoryRef,
    MemoryScope,
    RedactionState,
)
from app.office.enums import WorkspaceCapability
from sqlalchemy import and_, func, or_, select, text, update
from sqlalchemy.exc import IntegrityError

_VOICE_GRANT_REFERENCE = re.compile(
    r"\Avoice-memory-grant:(?P<grant_id>[^:]{1,64}):epoch:(?P<grant_epoch>[1-9][0-9]*)\Z"
)
_REFLECTION_CLAIM_LEASE_SECONDS = 300


@dataclass(frozen=True)
class ReflectionGrantClaim:
    """Outcome of atomically claiming one signed continuation."""

    state: str
    result: dict[str, Any] | None = None
    failure_code: str | None = None
    checkpoint: dict[str, Any] | None = None


def _revalidate_memory_workspace(db: Any, *, snapshot: Any, required: set[Any]) -> None:
    """Keep the Office ORM graph out of workspace-free Memory imports."""

    from app.memory.workspace_authority import revalidate_private_memory_workspace

    revalidate_private_memory_workspace(
        db,
        snapshot=snapshot,
        required_capabilities=required,
    )


def _bind_memory_principal(
    db: Any,
    *,
    tenant_id: str,
    user_id: str | None,
    agent_id: str | None,
    workspace: Any | None = None,
    workspace_id: str | None = None,
) -> None:
    """Install the exact authenticated Memory scope before governed SQL."""

    apply_database_principal(
        db,
        DatabasePrincipalContext(
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=agent_id,
            workspace_id=workspace_id or getattr(workspace, "workspace_id", None),
        ),
    )


def _validate_current_effect_authority(
    db: Any,
    *,
    scope: Any,
    authority: MemoryWriteAuthority,
    source: str,
) -> None:
    """Lock and revalidate revocable authority in the effect transaction.

    Most Memory authorities are immutable server contracts. Voice is different:
    its explicit long-term-Memory grant can expire or be revoked after the
    streaming layer resolved it. A pre-resolved envelope is therefore only a
    locator. The store must prove the exact grant id and epoch are still current
    while holding a row lock until the Memory effect commits.
    """

    workspace = getattr(scope, "workspace", None)
    if workspace is not None:
        required = {WorkspaceCapability.WRITE_CONTENT}
        if authority.operation.value == "reflect":
            required.add(WorkspaceCapability.READ_CONTENT)
        _revalidate_memory_workspace(
            db,
            snapshot=workspace,
            required=required,
        )
    if source != "call_segment":
        return
    if authority.consent_basis is not MemoryConsentBasis.EXPLICIT_VOICE_MEMORY_GRANT:
        raise MemoryAuthorityValidationError("Voice Memory effect requires an explicit grant")
    match = _VOICE_GRANT_REFERENCE.fullmatch(authority.grant_reference)
    if match is None:
        raise MemoryAuthorityValidationError("Voice Memory grant reference is malformed")

    dialect = db.get_bind().dialect.name
    # PostgreSQL's FOR SHARE conflicts with revoke's UPDATE row lock. Thus the
    # write and revoke have a deterministic order: either revoke wins and this
    # predicate sees no current grant, or this effect commits before revoke.
    lock_clause = " FOR SHARE" if dialect == "postgresql" else ""
    clock = "clock_timestamp()" if dialect == "postgresql" else "CURRENT_TIMESTAMP"
    row = db.execute(
        text(
            "SELECT id FROM voice_memory_grants "
            "WHERE id = :grant_id AND tenant_id = :tenant_id AND user_id = :user_id "
            "AND capability = 'long_term_memory' AND grant_epoch = :grant_epoch "
            "AND revoked_at IS NULL "
            f"AND (expires_at IS NULL OR expires_at > {clock}){lock_clause}"
        ),
        {
            "grant_id": match.group("grant_id"),
            "grant_epoch": int(match.group("grant_epoch")),
            "tenant_id": scope.tenant_id,
            "user_id": scope.user_id,
        },
    ).one_or_none()
    if row is None:
        raise MemoryAuthorityValidationError("Voice Memory grant is not current")


def _persist_authority_decision(
    db: Any,
    *,
    scope: Any,
    authority: Any,
) -> str:
    """Append one immutable admission decision in the caller's transaction."""

    decision_id = str(uuid.uuid4())
    db.add(
        MemoryAuthorityDecision(
            id=decision_id,
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            agent_id=scope.agent_id,
            workspace_id=authority.workspace_id,
            membership_id=authority.membership_id,
            membership_generation=authority.membership_generation,
            workspace_authorization_version=authority.workspace_authorization_version,
            workspace_epoch=authority.workspace_epoch,
            operation=authority.operation.value,
            purpose=authority.purpose.value,
            consent_basis=authority.consent_basis.value,
            retention_class=authority.retention_class.value,
            retention_expires_at=authority.retention_expires_at,
            source_surface=authority.source_surface,
            grant_reference=authority.grant_reference,
            actor_id=authority.actor_id,
            correlation_id=authority.correlation_id,
            policy_epoch=authority.policy_epoch,
            consent_epoch=authority.consent_epoch,
            decision="allow",
        )
    )
    # The dependent Memory/audit/outbox objects carry scalar FK ids rather
    # than ORM relationships, so make the parent durable in this transaction
    # before SQLAlchemy is free to order the later inserts.
    db.flush()
    return decision_id


@dataclass(frozen=True, slots=True)
class ReflectionWrite:
    """One validated reflection ready for an atomic persistence batch."""

    question: str
    insight: str
    embedding: list[float] | None


def user_scope_predicate(model: Any, user_id: str | None) -> Any:
    """The owner predicate every user-facing memory query must carry.

    Two cases, both explicit, neither of them "any user":

    * ``user_id="u_alice"`` → ``user_id = 'u_alice'``. Exact match only. A row
      belonging to another user, and a row with no owner at all, are both
      outside the scope.
    * ``user_id=None`` → ``user_id IS NULL``. This is the *system / unowned*
      scope, not a wildcard. It is what an agent or a background job recalls
      under when no human owns the turn.

    The distinction is the whole point. Treating ``None`` as "no filter" is
    what let a tenant-wide pool reach a named user, and because public
    signups all share the ``_public`` tenant, tenant-wide meant
    platform-wide. Legacy rows written before ``user_id`` was populated are
    ``NULL`` and are therefore reachable only from the unowned scope — they
    are deliberately *not* a shared-memory wildcard. Organisation-shared
    memory needs an explicit visibility contract; it does not get invented
    here out of null semantics.

    Callers pass ``user_id`` as a keyword with no default, so a query cannot
    silently lose its isolation by leaving an argument off.
    """

    if user_id is None:
        return model.user_id.is_(None)
    return model.user_id == user_id


#: Memory kinds that carry the tombstone substrate. Anything absent from this
#: mapping cannot be excluded from reads, so :meth:`MemoryStore.erase` refuses
#: it rather than attesting to an erasure it cannot perform.
_TOMBSTONE_MODELS: dict[MemoryKind, Any] = {
    MemoryKind.EPISODIC: MemoryEpisodic,
    MemoryKind.REFLECTIVE: MemoryReflection,
    MemoryKind.SEMANTIC: MemorySemantic,
    MemoryKind.PROCEDURAL: MemoryProcedure,
}

#: Read paths excluded by the ``archived`` state (retrieval only).
_RETRIEVAL_PATHS: tuple[str, ...] = (
    "store.fetch_episodic_candidates",
    "store.fetch_reflection_candidates",
    "store.mark_accessed",
    "compaction.run_compaction_in_session",
)

#: Read paths excluded by the ``forgotten`` state. Every entry is asserted
#: individually by ``tests/memory/test_a_forgotten_memory_is_gone.py``; the
#: test enumerates this tuple, so adding a name here without closing the path
#: fails the suite rather than silently widening the claim.
_EXCLUDED_PATHS: tuple[str, ...] = _RETRIEVAL_PATHS + (
    "store.episode_count",
    "lineage.fetch_episodic_for_score_breakdown",
    "recall_filters.fetch_categories_for_memory_ids",
    "artifacts.fetch_artifacts_for_memory_id",
    "artifacts.count_artifacts_for_memory",
    "recall_filters.fetch_memory_ids_for_engineering_kind",
)
_VECTOR_MIRROR_PATH = "qdrant.vector_mirror"


def _row_to_episodic_payload(row: MemoryEpisodic) -> dict[str, Any]:
    return {
        "id": row.id,
        "tenant_id": row.tenant_id,
        "user_id": row.user_id,
        "agent_id": row.agent_id,
        "run_id": row.run_id,
        "kind": MemoryKind.EPISODIC.value,
        "content": row.content,
        "occurred_at": (row.occurred_at or datetime.now(UTC)).isoformat(),
        "importance": row.importance,
        "confidence": row.confidence,
        "tags": row.tags or [],
        "entities": row.entities or [],
        "redaction_state": row.redaction_state,
        "pii_flags": row.pii_flags or [],
        "provenance": row.provenance or {},
        # ADR-0052: the space id travels into the Qdrant payload so the vector
        # mirror can filter on it the same way the SQL recall path does.
        "embedding_space_id": row.embedding_space_id,
    }


class MemoryStore:
    """Thin façade over SQLAlchemy that speaks domain types."""

    def __init__(self, session_factory=SessionLocal, maintenance_session_factory=None) -> None:
        self._session_factory = session_factory
        self._maintenance_session_factory = maintenance_session_factory or (
            MemoryMaintenanceSessionLocal if session_factory is SessionLocal else session_factory
        )

    # -- write paths ---------------------------------------------------------

    def insert_episodic(
        self,
        *,
        event: MemoryEvent,
        embedding: list[float] | None,
        importance: float,
        redacted_content: str,
        redaction_state: RedactionState,
        pii_flags: list[str],
    ) -> MemoryRef:
        rid = str(uuid.uuid4())
        validate_write_authority(
            scope=event.scope,
            authority=event.authority,
            source=event.source.value,
        )
        with self._session_factory() as db:
            _bind_memory_principal(
                db,
                tenant_id=event.scope.tenant_id,
                user_id=event.scope.user_id,
                agent_id=event.scope.agent_id,
                workspace=event.scope.workspace,
            )
            _validate_current_effect_authority(
                db,
                scope=event.scope,
                authority=event.authority,
                source=event.source.value,
            )
            authority_decision_id = _persist_authority_decision(
                db,
                scope=event.scope,
                authority=event.authority,
            )
            row = MemoryEpisodic(
                id=rid,
                tenant_id=event.scope.tenant_id,
                user_id=event.scope.user_id,
                agent_id=event.scope.agent_id,
                run_id=event.scope.run_id,
                parent_id=str(event.parent_id) if event.parent_id else None,
                authority_decision_id=authority_decision_id,
                source=event.source.value,
                content=redacted_content,
                content_raw_ref=None,
                embedding=embedding,
                occurred_at=event.occurred_at,
                importance=importance,
                confidence=event.confidence,
                tags=event.tags,
                entities=event.entities,
                pii_flags=pii_flags,
                redaction_state=redaction_state.value,
                provenance=dict(event.provenance),
            )
            db.add(row)

            # ADR-0052: bind the vector to its embedding space, atomically with
            # the memory row. record_embedding_identity resolves the active
            # engine's descriptor (the same engine the bus used to produce this
            # vector), writes the full identity record keyed to this object, and
            # returns the space id we stamp onto the row so the CheckConstraint
            # (vector implies non-null space id) is satisfied. This is additive:
            # an unembedded row records no identity and carries no space.
            row.embedding_space_id = record_embedding_identity(
                db,
                object_kind=MemoryKind.EPISODIC.value,
                object_id=rid,
                embedding=embedding,
                source_text=redacted_content,
                tenant_id=event.scope.tenant_id,
                user_id=event.scope.user_id,
                agent_id=event.scope.agent_id,
            )

            # Audit
            db.add(
                MemoryAudit(
                    tenant_id=event.scope.tenant_id,
                    actor=event.authority.actor_id,
                    action="remember",
                    target_kind=MemoryKind.EPISODIC.value,
                    target_id=rid,
                    authority_decision_id=authority_decision_id,
                    details={"importance": importance, "pii_flags": pii_flags},
                )
            )

            # Outbox for Qdrant mirror
            db.add(
                MemoryOutbox(
                    tenant_id=event.scope.tenant_id,
                    kind=MemoryKind.EPISODIC.value,
                    target_id=rid,
                    authority_decision_id=authority_decision_id,
                    operation="upsert",
                    payload=_row_to_episodic_payload(row),
                )
            )

            # ADR-0068: optionally enqueue structured-claim extraction, atomically
            # with the source memory. This is additive and default-OFF; it runs a
            # cheap deterministic eligibility check and, when eligible, records one
            # durable extraction outcome in THIS transaction — a QUEUED job, or a
            # DEFERRED job (a queryable repair intent a reconciler promotes later)
            # under backpressure or a transient enqueue fault. It never calls an
            # Engine or embedding here. An ineligible source is a no-op; only the
            # rare case where not even the durable repair intent can be written
            # aborts the write (so an eligible source is never committed with no
            # job). The async worker does all model work later. See
            # app/memory_claims/write_hook.py.
            from app.memory_claims.scope import ClaimScope
            from app.memory_claims.write_hook import enqueue_extraction_if_eligible

            _workspace = getattr(event.scope, "workspace", None)
            enqueue_extraction_if_eligible(
                db,
                scope=ClaimScope(
                    tenant_id=event.scope.tenant_id,
                    user_id=event.scope.user_id,
                    workspace_id=getattr(_workspace, "workspace_id", None),
                    agent_id=event.scope.agent_id,
                ),
                source_memory_id=rid,
                source_kind=MemoryKind.EPISODIC.value,
                source_origin=event.source.value,
                content=redacted_content,
            )

            db.commit()

        return MemoryRef(
            id=uuid.UUID(rid), kind=MemoryKind.EPISODIC, tenant_id=event.scope.tenant_id
        )

    def insert_short_term(self, event: MemoryEvent, role: str, seq: int) -> MemoryRef:
        rid = str(uuid.uuid4())
        validate_write_authority(
            scope=event.scope,
            authority=event.authority,
            source=event.source.value,
        )
        with self._session_factory() as db:
            _bind_memory_principal(
                db,
                tenant_id=event.scope.tenant_id,
                user_id=event.scope.user_id,
                agent_id=event.scope.agent_id,
                workspace=event.scope.workspace,
            )
            _validate_current_effect_authority(
                db,
                scope=event.scope,
                authority=event.authority,
                source=event.source.value,
            )
            authority_decision_id = _persist_authority_decision(
                db,
                scope=event.scope,
                authority=event.authority,
            )
            db.add(
                MemoryShortTerm(
                    id=rid,
                    authority_decision_id=authority_decision_id,
                    tenant_id=event.scope.tenant_id,
                    user_id=event.scope.user_id,
                    agent_id=event.scope.agent_id,
                    run_id=event.scope.run_id or "no-run",
                    seq=seq,
                    role=role,
                    content=event.content,
                    occurred_at=event.occurred_at,
                )
            )
            db.commit()
        return MemoryRef(
            id=uuid.UUID(rid), kind=MemoryKind.SHORT_TERM, tenant_id=event.scope.tenant_id
        )

    def insert_reflection(
        self,
        *,
        tenant_id: str,
        user_id: str | None,
        agent_id: str | None,
        question: str,
        insight: str,
        source_ids: list[str],
        embedding: list[float] | None,
        horizon_hours: int,
        authority: MemoryWriteAuthority,
        importance: float = 0.7,
        confidence: float = 0.7,
    ) -> MemoryRef:
        """Compatibility wrapper over the source-validating atomic path.

        The old standalone implementation accepted arbitrary source ids and
        created a reflection without checking that those sources belonged to
        the same principal or carried compatible authority. Keeping one write
        implementation prevents callers from bypassing that boundary.
        """

        if not source_ids:
            raise ValueError("reflection requires at least one authorized source")
        refs = self.insert_reflections_atomic(
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=agent_id,
            writes=[ReflectionWrite(question=question, insight=insight, embedding=embedding)],
            source_refs=[
                MemoryRef(
                    id=uuid.UUID(source_id),
                    kind=MemoryKind.EPISODIC,
                    tenant_id=tenant_id,
                )
                for source_id in source_ids
            ],
            horizon_hours=horizon_hours,
            authority=authority,
            importance=importance,
            confidence=confidence,
        )
        return refs[0]

    def insert_reflections_atomic(
        self,
        *,
        tenant_id: str,
        user_id: str | None,
        agent_id: str | None,
        writes: list[ReflectionWrite],
        source_refs: list[MemoryRef],
        horizon_hours: int,
        authority: MemoryWriteAuthority,
        workspace: Any | None = None,
        importance: float = 0.7,
        confidence: float = 0.7,
        grant_completion: dict[str, Any] | None = None,
    ) -> list[MemoryRef]:
        """Persist a complete reflection cycle, including links, in one commit.

        Any row, embedding-identity, audit, or link failure rolls the entire
        cycle back. Callers can therefore report ``persisted`` only when every
        returned reflection and every source edge is durable.
        """
        from app.memory.reflection_link import insert_reflection_link_in_session

        if any(ref.tenant_id != tenant_id for ref in source_refs):
            raise ValueError("cross-tenant reflection source rejected")
        if not writes:
            return []

        scope = MemoryScope(
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=agent_id,
            workspace=workspace,
        )
        validate_reflection_authority(scope=scope, authority=authority)

        source_ids = [str(ref.id) for ref in source_refs]
        if len(set(source_ids)) != len(source_ids):
            raise ValueError("duplicate reflection source rejected")
        refs: list[MemoryRef] = []
        with self._session_factory() as db:
            try:
                _bind_memory_principal(
                    db,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    agent_id=agent_id,
                    workspace=workspace,
                )
                self._set_reflection_db_timeouts(db)
                _validate_current_effect_authority(
                    db,
                    scope=scope,
                    authority=authority,
                    source="reflection",
                )
                source_predicates = [
                    MemoryEpisodic.id.in_(source_ids),
                    MemoryEpisodic.tenant_id == tenant_id,
                    user_scope_predicate(MemoryEpisodic, user_id),
                    recallable(MemoryEpisodic),
                    not_superseded(MemoryEpisodic),
                ]
                if agent_id is not None:
                    source_predicates.append(MemoryEpisodic.agent_id == agent_id)
                source_decisions = ["allow"]
                if authority.consent_basis is MemoryConsentBasis.EXPLICIT_USER_ACTION:
                    source_decisions.append("legacy_unresolved")
                authorized_sources = db.execute(
                    select(MemoryEpisodic.id, MemoryAuthorityDecision)
                    .join(
                        MemoryAuthorityDecision,
                        MemoryAuthorityDecision.id == MemoryEpisodic.authority_decision_id,
                    )
                    .where(
                        *source_predicates,
                        MemoryAuthorityDecision.decision.in_(source_decisions),
                    )
                    .with_for_update()
                ).all()
                authorized_source_ids = {row_id for row_id, _decision in authorized_sources}
                if authorized_source_ids != set(source_ids):
                    raise ValueError("unknown or unauthorized reflection source rejected")

                expected_workspace = (
                    authority.workspace_id,
                    authority.membership_id,
                    authority.membership_generation,
                    authority.workspace_authorization_version,
                    authority.workspace_epoch,
                )
                now = datetime.now(UTC)
                source_expiries: list[datetime] = []
                historical_source_ids: list[str] = []
                for row_id, source_decision in authorized_sources:
                    source_workspace = (
                        source_decision.workspace_id,
                        source_decision.membership_id,
                        source_decision.membership_generation,
                        source_decision.workspace_authorization_version,
                        source_decision.workspace_epoch,
                    )
                    legacy_values = {
                        source_decision.purpose,
                        source_decision.consent_basis,
                        source_decision.retention_class,
                    }
                    is_exact_legacy_source = (
                        source_decision.decision == "legacy_unresolved"
                        and source_workspace == (None, None, None, None, None)
                        and legacy_values == {"legacy_unresolved"}
                        and source_decision.policy_epoch == "legacy-unresolved"
                    )
                    if is_exact_legacy_source:
                        if authority.consent_basis is not MemoryConsentBasis.EXPLICIT_USER_ACTION:
                            raise ValueError("reflection source authority is unresolved")
                        historical_source_ids.append(row_id)
                        continue
                    if source_workspace != expected_workspace:
                        raise ValueError("reflection cannot cross workspace authority")
                    if source_decision.policy_epoch != authority.policy_epoch:
                        raise ValueError("reflection source authority policy epoch is stale")
                    if "legacy_unresolved" in legacy_values:
                        raise ValueError("reflection source authority is unresolved")
                    if source_decision.retention_expires_at is not None:
                        source_expiry = source_decision.retention_expires_at
                        if source_expiry.tzinfo is None:
                            source_expiry = source_expiry.replace(tzinfo=UTC)
                        if source_expiry <= now:
                            raise ValueError("reflection source authority has expired")
                        source_expiries.append(source_expiry)
                if source_expiries:
                    reflection_expiry = authority.retention_expires_at
                    if reflection_expiry is None or reflection_expiry > min(source_expiries):
                        raise ValueError("reflection retention exceeds its source authority")

                authority_decision_id = _persist_authority_decision(
                    db,
                    scope=scope,
                    authority=authority,
                )

                for write in writes:
                    rid = str(uuid.uuid4())
                    row = MemoryReflection(
                        id=rid,
                        tenant_id=tenant_id,
                        user_id=user_id,
                        agent_id=agent_id,
                        authority_decision_id=authority_decision_id,
                        question=write.question,
                        insight=write.insight,
                        embedding=write.embedding,
                        source_ids=source_ids,
                        horizon_hours=horizon_hours,
                        importance=importance,
                        confidence=confidence,
                    )
                    db.add(row)
                    row.embedding_space_id = record_embedding_identity(
                        db,
                        object_kind=MemoryKind.REFLECTIVE.value,
                        object_id=rid,
                        embedding=write.embedding,
                        source_text=write.insight,
                        tenant_id=tenant_id,
                        user_id=user_id,
                        agent_id=agent_id,
                    )
                    db.add(
                        MemoryAudit(
                            tenant_id=tenant_id,
                            actor=authority.actor_id,
                            action="reflect",
                            target_kind=MemoryKind.REFLECTIVE.value,
                            target_id=rid,
                            authority_decision_id=authority_decision_id,
                            details={
                                "sources": source_ids,
                                "horizon_hours": horizon_hours,
                                "historical_legacy_source_ids": historical_source_ids,
                            },
                        )
                    )
                    refs.append(
                        MemoryRef(
                            id=uuid.UUID(rid),
                            kind=MemoryKind.REFLECTIVE,
                            tenant_id=tenant_id,
                        )
                    )

                db.flush()
                for reflection_ref in refs:
                    insert_reflection_link_in_session(
                        db,
                        source_memory_refs=source_refs,
                        reflection_ref=reflection_ref,
                    )
                db.flush()
                after_effects = getattr(self, "_after_reflection_effects_flushed", None)
                if after_effects is not None:
                    after_effects()
                if grant_completion is not None:
                    completed_result = dict(grant_completion["result"])
                    completed_result["persisted_refs"] = [
                        ref.model_dump(mode="json") for ref in refs
                    ]
                    changed = db.execute(
                        update(MemoryReflectionGrantConsumption)
                        .where(
                            MemoryReflectionGrantConsumption.cursor_digest
                            == grant_completion["cursor_digest"],
                            MemoryReflectionGrantConsumption.request_digest
                            == grant_completion["request_digest"],
                            MemoryReflectionGrantConsumption.execution_owner
                            == grant_completion["execution_owner"],
                            MemoryReflectionGrantConsumption.status == "processing",
                            MemoryReflectionGrantConsumption.execution_phase
                            == "provider_completed",
                        )
                        .values(
                            status="completed",
                            execution_phase="effect_committed",
                            result=completed_result,
                            completed_at=func.now(),
                            heartbeat_at=func.now(),
                            lease_expires_at=None,
                        )
                    ).rowcount
                    if changed != 1:
                        raise RuntimeError("reflection effects lost their atomic grant completion")
                db.commit()
            except Exception:
                db.rollback()
                raise
        return refs

    @staticmethod
    def _set_reflection_db_timeouts(db: Any) -> None:
        """Bound PostgreSQL statement/lock waits for reflection work."""
        bind = db.get_bind()
        if bind.dialect.name != "postgresql":
            return
        from app.memory.limits import (
            MAX_REFLECTION_DB_LOCK_MS,
            MAX_REFLECTION_DB_STATEMENT_MS,
        )

        db.execute(
            text("SELECT set_config('statement_timeout', :value, true)"),
            {"value": f"{MAX_REFLECTION_DB_STATEMENT_MS}ms"},
        )
        db.execute(
            text("SELECT set_config('lock_timeout', :value, true)"),
            {"value": f"{MAX_REFLECTION_DB_LOCK_MS}ms"},
        )

    def claim_reflection_grant(
        self,
        *,
        cursor_digest: str,
        tenant_id: str,
        user_id: str | None,
        workspace_id: str | None,
        authorization_id: str,
        request_digest: str,
        execution_owner: str,
        lease_seconds: int = _REFLECTION_CLAIM_LEASE_SECONDS,
    ) -> ReflectionGrantClaim:
        """Atomically consume one cursor before any provider or durable effect.

        The unique primary key is the concurrency primitive. A conflict waits
        for the winning transaction and then returns its durable state; it
        never grants a second execution lease.
        """

        with self._session_factory() as db:
            row = MemoryReflectionGrantConsumption(
                cursor_digest=cursor_digest,
                tenant_id=tenant_id,
                user_id=user_id,
                workspace_id=workspace_id,
                authorization_id=authorization_id,
                request_digest=request_digest,
                status="processing",
                execution_phase="claimed",
                execution_owner=execution_owner,
                lease_expires_at=datetime.now(UTC) + timedelta(seconds=lease_seconds),
            )
            db.add(row)
            try:
                db.commit()
                return ReflectionGrantClaim(state="claimed")
            except IntegrityError:
                db.rollback()
                existing = db.execute(
                    select(MemoryReflectionGrantConsumption).where(
                        MemoryReflectionGrantConsumption.cursor_digest == cursor_digest,
                        MemoryReflectionGrantConsumption.tenant_id == tenant_id,
                        MemoryReflectionGrantConsumption.user_id == user_id,
                        MemoryReflectionGrantConsumption.workspace_id == workspace_id,
                    )
                ).scalar_one_or_none()
                if existing is None:
                    return ReflectionGrantClaim(state="mismatch")
                if (
                    existing.authorization_id != authorization_id
                    or existing.request_digest != request_digest
                ):
                    return ReflectionGrantClaim(state="mismatch")
                if existing.status == "processing" and existing.execution_phase in {
                    "claimed",
                    "provider_completed",
                }:
                    resumable = existing.execution_phase == "provider_completed"
                    changed = db.execute(
                        update(MemoryReflectionGrantConsumption)
                        .where(
                            MemoryReflectionGrantConsumption.cursor_digest == cursor_digest,
                            MemoryReflectionGrantConsumption.execution_owner
                            == existing.execution_owner,
                            MemoryReflectionGrantConsumption.status == "processing",
                            MemoryReflectionGrantConsumption.execution_phase
                            == existing.execution_phase,
                            MemoryReflectionGrantConsumption.lease_expires_at < func.now(),
                        )
                        .values(
                            execution_owner=execution_owner,
                            lease_expires_at=datetime.now(UTC) + timedelta(seconds=lease_seconds),
                            heartbeat_at=func.now(),
                        )
                    ).rowcount
                    db.commit()
                    if changed == 1:
                        return ReflectionGrantClaim(
                            state=("resumable" if resumable else "claimed"),
                            checkpoint=(
                                dict(existing.provider_checkpoint)
                                if existing.provider_checkpoint is not None
                                else None
                            ),
                        )
                return ReflectionGrantClaim(
                    state=str(existing.status),
                    result=(dict(existing.result) if existing.result is not None else None),
                    failure_code=existing.failure_code,
                    checkpoint=(
                        dict(existing.provider_checkpoint)
                        if existing.provider_checkpoint is not None
                        else None
                    ),
                )

    def start_reflection_grant_provider(
        self,
        *,
        cursor_digest: str,
        request_digest: str,
        execution_owner: str,
    ) -> None:
        """Fence takeover before the first non-idempotent provider call."""

        with self._session_factory() as db:
            changed = db.execute(
                update(MemoryReflectionGrantConsumption)
                .where(
                    MemoryReflectionGrantConsumption.cursor_digest == cursor_digest,
                    MemoryReflectionGrantConsumption.request_digest == request_digest,
                    MemoryReflectionGrantConsumption.execution_owner == execution_owner,
                    MemoryReflectionGrantConsumption.status == "processing",
                    MemoryReflectionGrantConsumption.execution_phase == "claimed",
                    MemoryReflectionGrantConsumption.lease_expires_at >= func.now(),
                )
                .values(
                    execution_phase="provider_started",
                    heartbeat_at=func.now(),
                    lease_expires_at=datetime.now(UTC)
                    + timedelta(seconds=_REFLECTION_CLAIM_LEASE_SECONDS),
                )
            ).rowcount
            if changed != 1:
                db.rollback()
                raise RuntimeError("reflection grant provider start lost its fenced lease")
            db.commit()

    def heartbeat_reflection_grant(
        self,
        *,
        cursor_digest: str,
        request_digest: str,
        execution_owner: str,
    ) -> None:
        """Extend the observable lease while the fenced winner is progressing."""

        with self._session_factory() as db:
            changed = db.execute(
                update(MemoryReflectionGrantConsumption)
                .where(
                    MemoryReflectionGrantConsumption.cursor_digest == cursor_digest,
                    MemoryReflectionGrantConsumption.request_digest == request_digest,
                    MemoryReflectionGrantConsumption.execution_owner == execution_owner,
                    MemoryReflectionGrantConsumption.status == "processing",
                    MemoryReflectionGrantConsumption.execution_phase == "provider_started",
                )
                .values(
                    heartbeat_at=func.now(),
                    lease_expires_at=datetime.now(UTC)
                    + timedelta(seconds=_REFLECTION_CLAIM_LEASE_SECONDS),
                )
            ).rowcount
            if changed != 1:
                db.rollback()
                raise RuntimeError("reflection grant heartbeat lost its fenced lease")
            db.commit()

    def checkpoint_reflection_grant_provider(
        self,
        *,
        cursor_digest: str,
        request_digest: str,
        execution_owner: str,
        checkpoint: dict[str, Any],
    ) -> None:
        """Durably retain provider output before beginning Memory effects."""

        with self._session_factory() as db:
            changed = db.execute(
                update(MemoryReflectionGrantConsumption)
                .where(
                    MemoryReflectionGrantConsumption.cursor_digest == cursor_digest,
                    MemoryReflectionGrantConsumption.request_digest == request_digest,
                    MemoryReflectionGrantConsumption.execution_owner == execution_owner,
                    MemoryReflectionGrantConsumption.status == "processing",
                    MemoryReflectionGrantConsumption.execution_phase == "provider_started",
                )
                .values(
                    execution_phase="provider_completed",
                    provider_checkpoint=checkpoint,
                    heartbeat_at=func.now(),
                    lease_expires_at=datetime.now(UTC)
                    + timedelta(seconds=_REFLECTION_CLAIM_LEASE_SECONDS),
                )
            ).rowcount
            if changed != 1:
                db.rollback()
                raise RuntimeError("reflection provider checkpoint lost its fenced lease")
            db.commit()

    def complete_reflection_grant(
        self,
        *,
        cursor_digest: str,
        request_digest: str,
        execution_owner: str,
        result: dict[str, Any],
    ) -> None:
        """Publish the idempotent response exactly once for the winning claim."""

        with self._session_factory() as db:
            changed = db.execute(
                update(MemoryReflectionGrantConsumption)
                .where(
                    MemoryReflectionGrantConsumption.cursor_digest == cursor_digest,
                    MemoryReflectionGrantConsumption.request_digest == request_digest,
                    MemoryReflectionGrantConsumption.execution_owner == execution_owner,
                    MemoryReflectionGrantConsumption.status == "processing",
                )
                .values(
                    status="completed",
                    execution_phase="effect_committed",
                    result=result,
                    completed_at=func.now(),
                    heartbeat_at=func.now(),
                    lease_expires_at=None,
                )
            ).rowcount
            if changed != 1:
                db.rollback()
                existing = db.execute(
                    select(MemoryReflectionGrantConsumption.result).where(
                        MemoryReflectionGrantConsumption.cursor_digest == cursor_digest,
                        MemoryReflectionGrantConsumption.request_digest == request_digest,
                        MemoryReflectionGrantConsumption.execution_owner == execution_owner,
                        MemoryReflectionGrantConsumption.status == "completed",
                    )
                ).scalar_one_or_none()
                if existing == result:
                    return
                raise RuntimeError("reflection grant completion lost its exclusive claim")
            db.commit()

    def fail_reflection_grant(
        self,
        *,
        cursor_digest: str,
        request_digest: str,
        execution_owner: str,
        failure_code: str,
    ) -> None:
        """Make a failed execution terminal so replay cannot duplicate effects."""

        with self._session_factory() as db:
            db.execute(
                update(MemoryReflectionGrantConsumption)
                .where(
                    MemoryReflectionGrantConsumption.cursor_digest == cursor_digest,
                    MemoryReflectionGrantConsumption.request_digest == request_digest,
                    MemoryReflectionGrantConsumption.execution_owner == execution_owner,
                    MemoryReflectionGrantConsumption.status == "processing",
                )
                .values(
                    status="failed",
                    failure_code=failure_code[:128],
                    completed_at=func.now(),
                    heartbeat_at=func.now(),
                    lease_expires_at=None,
                )
            )
            db.commit()

    # -- read paths ----------------------------------------------------------

    def fetch_entity_names(
        self,
        *,
        tenant_id: str,
        user_id: str | None,
        agent_id: str | None,
        entity_ids: set[str],
    ) -> dict[str, str]:
        """Resolve labels only for IDs emitted by an owner-scoped semantic read.

        Entities are tenant-level concepts, while claim authority lives on the
        semantic row. The caller supplies IDs exclusively from the already
        principal-scoped candidate set; requiring the same principal here makes
        that authority dependency explicit and prevents a tenant-only helper
        from becoming a standalone enumeration path.
        """

        if not entity_ids:
            return {}
        scope = MemoryOwnershipScope.for_principal(
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=agent_id,
        )
        scope.require_read_authorization("fetch_entity_names")
        with self._session_factory() as db:
            rows = db.execute(
                select(MemoryEntity.id, MemoryEntity.name).where(
                    MemoryEntity.tenant_id == tenant_id,
                    MemoryEntity.id.in_(entity_ids),
                )
            ).all()
        return dict(rows)

    def fetch_episodic_candidates(
        self,
        *,
        tenant_id: str,
        user_id: str | None,
        time_window_start: datetime | None,
        time_window_end: datetime | None,
        agent_id: str | None,
        limit: int,
        statement_timeout_ms: int | None = None,
        before_occurred_at: datetime | None = None,
        before_id: str | None = None,
        candidate_ids: list[str] | None = None,
        workspace: Any | None = None,
    ) -> list[MemoryEpisodic]:
        """Candidate pool for episodic recall, isolated to one owner.

        ``user_id`` is keyword-required and has no default. See
        :func:`user_scope_predicate` for why ``None`` is a scope rather than
        a wildcard, and why omitting it must not be possible.
        """

        with self._session_factory() as db:
            _bind_memory_principal(
                db,
                tenant_id=tenant_id,
                user_id=user_id,
                agent_id=agent_id,
                workspace=workspace,
            )
            if workspace is not None:
                _revalidate_memory_workspace(
                    db,
                    snapshot=workspace,
                    required={WorkspaceCapability.READ_CONTENT},
                )
            if statement_timeout_ms is not None and db.get_bind().dialect.name == "postgresql":
                db.execute(
                    text("SELECT set_config('statement_timeout', :value, true)"),
                    {"value": f"{statement_timeout_ms}ms"},
                )
            predicates = [
                MemoryEpisodic.tenant_id == tenant_id,
                user_scope_predicate(MemoryEpisodic, user_id),
                # Erased and archived rows never enter the recall pool.
                recallable(MemoryEpisodic),
                # ADR-0043: a superseded claim is excluded from recall while it
                # and its edge remain durable history. Added as a predicate (not
                # a post-filter) so it conjoins with the ownership and erasure
                # clauses above and is evaluated before ORDER BY / LIMIT.
                not_superseded(MemoryEpisodic),
            ]
            if agent_id is not None:
                predicates.append(MemoryEpisodic.agent_id == agent_id)
            if time_window_start is not None:
                predicates.append(MemoryEpisodic.occurred_at >= time_window_start)
            if time_window_end is not None:
                predicates.append(MemoryEpisodic.occurred_at <= time_window_end)
            if candidate_ids is not None:
                if not candidate_ids:
                    return []
                predicates.append(MemoryEpisodic.id.in_(candidate_ids))
            elif before_occurred_at is not None:
                if before_id is None:
                    raise ValueError("episodic continuation requires its row id")
                predicates.append(
                    or_(
                        MemoryEpisodic.occurred_at < before_occurred_at,
                        and_(
                            MemoryEpisodic.occurred_at == before_occurred_at,
                            MemoryEpisodic.id < before_id,
                        ),
                    )
                )
            # LIMIT is applied last, after every predicate is on the statement,
            # so the database truncates the caller's own rows and never a
            # tenant-wide pool that a later in-process filter would have to
            # clean up. Truncating first would let another user's recent rows
            # crowd out the requesting user's before isolation is applied.
            stmt = (
                select(MemoryEpisodic)
                .where(*predicates)
                .order_by(MemoryEpisodic.occurred_at.desc(), MemoryEpisodic.id.desc())
                .limit(limit)
            )
            return list(db.execute(stmt).scalars().all())

    def fetch_reflection_candidates(
        self,
        *,
        tenant_id: str,
        user_id: str | None,
        agent_id: str | None,
        limit: int,
        before_created_at: datetime | None = None,
        before_id: str | None = None,
        candidate_ids: list[str] | None = None,
        workspace: Any | None = None,
    ) -> list[MemoryReflection]:
        """Candidate pool for reflective recall, isolated to one owner.

        Same contract as :meth:`fetch_episodic_candidates`.
        """

        with self._session_factory() as db:
            _bind_memory_principal(
                db,
                tenant_id=tenant_id,
                user_id=user_id,
                agent_id=agent_id,
                workspace=workspace,
            )
            if workspace is not None:
                _revalidate_memory_workspace(
                    db,
                    snapshot=workspace,
                    required={WorkspaceCapability.READ_CONTENT},
                )
            predicates = [
                MemoryReflection.tenant_id == tenant_id,
                user_scope_predicate(MemoryReflection, user_id),
                # Erased and archived rows never enter the recall pool.
                recallable(MemoryReflection),
                # ADR-0043: exclude superseded reflections from recall (same
                # before-ORDER-BY/LIMIT conjunction as the episodic pool).
                not_superseded(MemoryReflection),
            ]
            if agent_id is not None:
                predicates.append(MemoryReflection.agent_id == agent_id)
            if candidate_ids is not None:
                if not candidate_ids:
                    return []
                predicates.append(MemoryReflection.id.in_(candidate_ids))
            elif before_created_at is not None:
                if before_id is None:
                    raise ValueError("reflection continuation requires its row id")
                predicates.append(
                    or_(
                        MemoryReflection.created_at < before_created_at,
                        and_(
                            MemoryReflection.created_at == before_created_at,
                            MemoryReflection.id < before_id,
                        ),
                    )
                )
            stmt = (
                select(MemoryReflection)
                .where(*predicates)
                .order_by(MemoryReflection.created_at.desc(), MemoryReflection.id.desc())
                .limit(limit)
            )
            return list(db.execute(stmt).scalars().all())

    def fetch_semantic_candidates(
        self,
        *,
        tenant_id: str,
        user_id: str | None,
        agent_id: str | None,
        limit: int,
        before_created_at: datetime | None = None,
        before_id: str | None = None,
        candidate_ids: list[str] | None = None,
        workspace: Any | None = None,
    ) -> list[MemorySemantic]:
        """Fetch only admitted, live semantic claims for the exact principal."""

        return self._fetch_governed_derived_candidates(
            MemorySemantic,
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=agent_id,
            limit=limit,
            before_created_at=before_created_at,
            before_id=before_id,
            candidate_ids=candidate_ids,
            workspace=workspace,
        )

    def fetch_procedural_candidates(
        self,
        *,
        tenant_id: str,
        user_id: str | None,
        agent_id: str | None,
        limit: int,
        before_created_at: datetime | None = None,
        before_id: str | None = None,
        candidate_ids: list[str] | None = None,
        workspace: Any | None = None,
    ) -> list[MemoryProcedure]:
        """Fetch only admitted, live procedures for the exact principal."""

        return self._fetch_governed_derived_candidates(
            MemoryProcedure,
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=agent_id,
            limit=limit,
            before_created_at=before_created_at,
            before_id=before_id,
            candidate_ids=candidate_ids,
            workspace=workspace,
        )

    def _fetch_governed_derived_candidates(
        self,
        model: Any,
        *,
        tenant_id: str,
        user_id: str | None,
        agent_id: str | None,
        limit: int,
        before_created_at: datetime | None,
        before_id: str | None,
        candidate_ids: list[str] | None,
        workspace: Any | None,
    ) -> list[Any]:
        with self._session_factory() as db:
            _bind_memory_principal(
                db,
                tenant_id=tenant_id,
                user_id=user_id,
                agent_id=agent_id,
                workspace=workspace,
            )
            workspace_id = None
            if workspace is not None:
                _revalidate_memory_workspace(
                    db, snapshot=workspace, required={WorkspaceCapability.READ_CONTENT}
                )
                workspace_id = workspace.workspace_id
            predicates = [
                model.tenant_id == tenant_id,
                user_scope_predicate(model, user_id),
                model.governance_state == "admitted",
                recallable(model),
                not_superseded(model),
            ]
            if workspace_id is None:
                predicates.append(model.workspace_id.is_(None))
            else:
                predicates.append(model.workspace_id == workspace_id)
            if agent_id is not None:
                predicates.append(or_(model.agent_id.is_(None), model.agent_id == agent_id))
            if candidate_ids is not None:
                if not candidate_ids:
                    return []
                predicates.append(model.id.in_(candidate_ids))
            elif before_created_at is not None:
                if before_id is None:
                    raise ValueError("derived-memory continuation requires its row id")
                predicates.append(
                    or_(
                        model.created_at < before_created_at,
                        and_(model.created_at == before_created_at, model.id < before_id),
                    )
                )
            stmt = (
                select(model)
                .where(*predicates)
                .order_by(model.created_at.desc(), model.id.desc())
                .limit(limit)
            )
            return list(db.execute(stmt).scalars().all())

    def fetch_short_term(
        self, *, scope: MemoryOwnershipScope, run_id: str
    ) -> list[MemoryShortTerm]:
        """Short-term rows for a run the principal has declared its own.

        ``memory_short_term`` has no owner column, so the run must be in
        ``scope.authorized_run_ids``; an empty set reads nothing. See
        :func:`app.memory.ownership.run_scope_clause` for the stated gap:
        ``run_id`` is caller-supplied today, so this read is fail-closed
        but not owner-proven.
        """
        with self._session_factory() as db:
            _bind_memory_principal(
                db,
                tenant_id=scope.tenant_id,
                user_id=(None if scope.principal_agent_id else scope.principal_user_id),
                agent_id=scope.principal_agent_id,
                workspace=scope.authorization_snapshot,
                workspace_id=scope.workspace_id,
            )
            stmt = (
                select(MemoryShortTerm)
                .where(
                    MemoryShortTerm.tenant_id == scope.tenant_id,
                    MemoryShortTerm.run_id == run_id,
                    run_scope_clause(scope, MemoryShortTerm.run_id),
                )
                .order_by(MemoryShortTerm.seq.asc())
            )
            return list(db.execute(stmt).scalars().all())

    def mark_accessed(
        self,
        *,
        kind: MemoryKind,
        ids: list[str],
        tenant_id: str,
        user_id: str | None,
        agent_id: str | None = None,
        workspace: Any | None = None,
    ) -> None:
        """Bump access stats, never outside the caller's own scope.

        ``tenant_id``/``user_id`` are required even though ``ids`` are primary
        keys. An ID that leaked from anywhere — a log, a stale cache, a
        crafted request — would otherwise let one caller mutate another
        tenant's or another user's memory rows. Re-applying the same scope
        the read ran under makes the write side no broader than the read side.
        """

        if not ids:
            return
        with self._session_factory() as db:
            _bind_memory_principal(
                db,
                tenant_id=tenant_id,
                user_id=user_id,
                agent_id=agent_id,
                workspace=workspace,
            )
            if workspace is not None:
                _revalidate_memory_workspace(
                    db,
                    snapshot=workspace,
                    required={WorkspaceCapability.READ_CONTENT},
                )
            now = datetime.now(UTC)
            if kind is MemoryKind.EPISODIC:
                model = MemoryEpisodic
            elif kind is MemoryKind.REFLECTIVE:
                model = MemoryReflection
            elif kind is MemoryKind.SEMANTIC:
                model = MemorySemantic
            elif kind is MemoryKind.PROCEDURAL:
                model = MemoryProcedure
            else:
                return
            predicates = [
                model.id.in_(ids),
                model.tenant_id == tenant_id,
                user_scope_predicate(model, user_id),
                # An erased or archived row is out of the recall pool; its
                # access stats must never be bumped by a stale id.
                recallable(model),
            ]
            if hasattr(model, "governance_state"):
                predicates.append(model.governance_state == "admitted")
                workspace_id = workspace.workspace_id if workspace is not None else None
                predicates.append(
                    model.workspace_id == workspace_id
                    if workspace_id is not None
                    else model.workspace_id.is_(None)
                )
            if agent_id is not None:
                predicates.append(model.agent_id == agent_id)
            stmt = select(model).where(*predicates)
            for row in db.execute(stmt).scalars():
                if hasattr(row, "last_accessed_at"):
                    row.last_accessed_at = now
                if hasattr(row, "last_used_at"):
                    row.last_used_at = now
                if hasattr(row, "access_count"):
                    row.access_count = (row.access_count or 0) + 1
            db.commit()

    # -- forgetting / pinning -----------------------------------------------

    def pin(
        self,
        ref: MemoryRef,
        decay_floor: float,
        *,
        user_id: str | None,
        agent_id: str | None,
        workspace_id: str | None = None,
    ) -> None:
        with self._session_factory() as db:
            _bind_memory_principal(
                db,
                tenant_id=ref.tenant_id,
                user_id=user_id,
                agent_id=agent_id,
                workspace_id=workspace_id,
            )
            if ref.kind is MemoryKind.EPISODIC:
                row = db.get(MemoryEpisodic, str(ref.id))
                if row is not None:
                    row.pinned = True
                    row.decay_floor = decay_floor
                    db.commit()

    def soft_forget(self, ref: MemoryRef, reason: str) -> ForgetOutcome:
        """Apply the decay disposition: stop recalling, retain content.

        This is ``forgetting-as-decay`` (docs/architecture/memory.md §3.7 /
        §6.2) finally *implemented* rather than deferred. It used to write one
        ``action="forget"`` audit row and mutate nothing, on the stated
        promise that "the forgetting sweep job will archive cold memories on
        its weekly cadence" — a sweep that is a stub with no caller, deferring
        in turn to a workflow engine that does not exist.

        The row is moved to ``archived``, which every retrieval path excludes
        (:func:`app.memory.tombstone.recallable`). Content is deliberately
        **retained**: a cold memory is not an erasure request, and destroying
        content here would be a different, unrequested action. The audit row
        therefore records ``action="archive"`` and disposition ``archived`` —
        never ``"forget"``, which no longer means "we archived something".

        Automated compaction must not call this primitive: age and importance
        are ranking inputs, not lifecycle authority. Callers answering an
        erasure request must use :meth:`erase`.
        """
        outcome = self._apply_disposition(
            ref,
            reason=reason,
            disposition=ForgetDisposition.ARCHIVED,
            session_factory=self._maintenance_session_factory,
        )
        return outcome

    def erase(
        self,
        ref: MemoryRef,
        reason: str,
        *,
        authority: MemoryWriteAuthority,
    ) -> ForgetOutcome:
        """Erase a memory and report what was actually achieved.

        The invariant: when this returns
        :attr:`~app.memory.tombstone.ForgetDisposition.FORGOTTEN`, the memory
        is unrecallable through every read path enumerated in the module
        docstring of :mod:`app.memory.tombstone`. When that cannot be
        achieved, a non-success disposition is returned and the audit row says
        so. There is no path through this method that reports success it did
        not achieve.

        The immutable server authority identifies the erasure request and exact
        principal. Request text and a leaked UUID can never authorize deletion.
        """
        return self._apply_disposition(
            ref,
            reason=reason,
            disposition=ForgetDisposition.FORGOTTEN,
            authority=authority,
        )

    # -- disposition engine --------------------------------------------------

    def _apply_disposition(
        self,
        ref: MemoryRef,
        *,
        reason: str,
        disposition: ForgetDisposition,
        authority: MemoryWriteAuthority | None = None,
        actor: str = "system",
        session_factory=None,
    ) -> ForgetOutcome:
        """Mutate the row, its children, and write ONE truthful audit row.

        Everything happens in a single session so the audit row and the
        mutation it attests to commit or roll back together. The previous
        implementation could not fail this way because it never mutated
        anything — the audit row was the only write, which is precisely why it
        was always "successful".
        """
        model = _TOMBSTONE_MODELS.get(ref.kind)
        workspace = None
        if authority is not None and authority.workspace_id is not None:
            from app.memory.workspace_authority import resolve_private_memory_workspace
            workspace = resolve_private_memory_workspace(
                principal_user_id=authority.user_id,
                required_capabilities={WorkspaceCapability.READ_CONTENT, WorkspaceCapability.WRITE_CONTENT},
                session_factory=self._session_factory)

        if disposition is ForgetDisposition.FORGOTTEN:
            if authority is None:
                raise MemoryAuthorityValidationError("Memory erasure authority is required")
            validate_delete_authority(
                scope=MemoryScope(
                    tenant_id=ref.tenant_id,
                    user_id=authority.user_id,
                    agent_id=authority.agent_id,
                    workspace=workspace,
                ),
                authority=authority,
            )
            actor = authority.actor_id
        with (session_factory or self._session_factory)() as db:
            if authority is not None:
                _bind_memory_principal(
                    db,
                    tenant_id=ref.tenant_id,
                    user_id=authority.user_id,
                    agent_id=authority.agent_id,
                    workspace=workspace,
                )
                if workspace is not None:
                    _revalidate_memory_workspace(db, snapshot=workspace,
                        required={WorkspaceCapability.READ_CONTENT, WorkspaceCapability.WRITE_CONTENT})
            if model is None:
                # No tombstone substrate for this kind: short-term and working
                # memory are ephemeral and carry no lifecycle columns. We
                # cannot exclude what we cannot mark, so we refuse rather
                # than write an attestation.
                outcome = ForgetOutcome(
                    disposition=ForgetDisposition.NOT_FORGOTTEN,
                    reason=reason,
                    paths_unexcluded=(f"{ref.kind.value}:no_tombstone_substrate",),
                    details={"cause": "kind_has_no_tombstone_substrate"},
                )
                self._write_disposition_audit(db, ref=ref, actor=actor, outcome=outcome)
                db.commit()
                return outcome

            row = db.get(model, str(ref.id))
            if row is None or row.tenant_id != ref.tenant_id:
                # Absent, or in another tenant — nothing was removed. Note
                # the cause is deliberately coarse: distinguishing "absent"
                # from "another tenant's" in the returned value would leak
                # the cross-tenant existence question (OWASP A01), the same
                # reason ThreadRepository returns 404 rather than 403.
                outcome = ForgetOutcome(
                    disposition=ForgetDisposition.NOT_FORGOTTEN,
                    reason=reason,
                    paths_unexcluded=("row_not_present_in_scope",),
                    details={"cause": "row_absent_or_out_of_scope"},
                )
                self._write_disposition_audit(db, ref=ref, actor=actor, outcome=outcome)
                db.commit()
                return outcome

            if disposition is ForgetDisposition.ARCHIVED:
                outcome = self._archive_row(db, row=row, ref=ref, reason=reason)
                authority_decision_id = None
            else:
                assert authority is not None
                source_authority = db.get(MemoryAuthorityDecision,row.authority_decision_id)
                if (source_authority is None or source_authority.workspace_id != authority.workspace_id):
                    raise MemoryAuthorityValidationError("Memory erasure source workspace does not match authority")
                validate_delete_authority(
                    scope=MemoryScope(
                        tenant_id=row.tenant_id,
                        user_id=row.user_id,
                        agent_id=row.agent_id,
                        workspace=workspace,
                    ),
                    authority=authority,
                )
                authority_decision_id = _persist_authority_decision(
                    db,
                    scope=MemoryScope(
                        tenant_id=row.tenant_id,
                        user_id=row.user_id,
                        agent_id=row.agent_id,
                        workspace=workspace,
                    ),
                    authority=authority,
                )
                outcome = self._erase_row(
                    db,
                    row=row,
                    ref=ref,
                    reason=reason,
                    authority_decision_id=authority_decision_id,
                    authorization=authority.grant_reference,
                )
                # ADR-0068: when a source Memory is actually erased, record a
                # durable claim-erasure request in THIS transaction so a
                # least-privilege maintenance worker propagates the erasure across
                # the claim substrate. Default-OFF; it inserts one scoped,
                # idempotent request and never widens this role to mutate claim
                # authority tables. A failure to record rolls back the forget
                # (atomic), so a forgotten source never orphans its claims.
                if outcome.disposition in (
                    ForgetDisposition.FORGOTTEN,
                    ForgetDisposition.PARTIALLY_FORGOTTEN,
                ):
                    from app.memory_claims.scope import ClaimScope
                    from app.memory_claims.write_hook import enqueue_source_erasure

                    enqueue_source_erasure(
                        db,
                        scope=ClaimScope(
                            tenant_id=row.tenant_id,
                            user_id=row.user_id,
                            # Carry the workspace scope when the memory type is
                            # workspace-scoped (entity/semantic/procedure carry
                            # ``workspace_id``; episodic/reflection do not). Without it
                            # a workspace-scoped forget would stamp the erasure event
                            # and its authority/lifecycle/projection descendants with
                            # workspace_id=NULL, which the RLS predicate treats as
                            # workspace-neutral — exposing them to the same tenant/user
                            # in OTHER workspaces. ``getattr`` keeps the non-workspace
                            # memory types (no such column) working.
                            workspace_id=getattr(row, "workspace_id", None) or authority.workspace_id,
                            agent_id=row.agent_id,
                        ),
                        source_memory_id=str(ref.id),
                        reason=reason,
                    )

            self._write_disposition_audit(
                db,
                ref=ref,
                actor=actor,
                outcome=outcome,
                authority_decision_id=authority_decision_id,
            )
            db.commit()
            return outcome

    def _archive_row(self, db, *, row, ref: MemoryRef, reason: str) -> ForgetOutcome:
        """Decay: leave the tombstone columns null, content intact."""
        already = row.memory_lifecycle_state
        if already == STATE_FORGOTTEN:
            # An erased row must never be walked back to a content-bearing
            # state by a later decay pass. Keep the disposition truthful about
            # the asynchronously mirrored vector as well.
            delivered, _pending = self._vector_delete_state(
                db,
                ref=ref,
                user_id=row.user_id,
                agent_id=row.agent_id,
                tombstone_id=row.tombstone_id,
            )
            if not delivered:
                return ForgetOutcome(
                    disposition=ForgetDisposition.PARTIALLY_FORGOTTEN,
                    reason=reason,
                    tombstone_id=row.tombstone_id,
                    content_erased_at=row.content_erased_at,
                    paths_excluded=_EXCLUDED_PATHS,
                    paths_unexcluded=(_VECTOR_MIRROR_PATH,),
                    details={"note": "already_erased_vector_delete_pending"},
                )
            return ForgetOutcome(
                disposition=ForgetDisposition.FORGOTTEN,
                reason=reason,
                tombstone_id=row.tombstone_id,
                content_erased_at=row.content_erased_at,
                paths_excluded=(*_EXCLUDED_PATHS, _VECTOR_MIRROR_PATH),
                details={"note": "already_erased_archive_is_a_no_op"},
            )
        row.memory_lifecycle_state = STATE_ARCHIVED
        return ForgetOutcome(
            disposition=ForgetDisposition.ARCHIVED,
            reason=reason,
            paths_excluded=_RETRIEVAL_PATHS,
            details={
                "content_retained": True,
                "previous_state": already,
            },
        )

    def _erase_row(
        self,
        db,
        *,
        row,
        ref: MemoryRef,
        reason: str,
        authorization: str,
        authority_decision_id: str,
    ) -> ForgetOutcome:
        """Destroy content + content-bearing children, then tombstone the shell.

        Child rows are *destroyed* rather than filtered. A filter on a child
        read path is one more query that has to remember to exclude; a
        destroyed row cannot be forgotten about. It also matches 0044, which
        hard-deletes ``youtab_chat_message_file`` rather than hiding it.
        """
        memory_id = str(ref.id)
        now = datetime.now(UTC)
        authorization = authorization or f"reason:{reason}"

        if row.memory_lifecycle_state == STATE_FORGOTTEN:
            # PostgreSQL is already terminal, but complete erasure may be
            # reported only after a governed Qdrant delete has a durable
            # delivery receipt. A repeated request doubles as a truthful poll;
            # it enqueues repair only when no delete is already pending.
            delivered, pending = self._vector_delete_state(
                db,
                ref=ref,
                user_id=row.user_id,
                agent_id=row.agent_id,
                tombstone_id=row.tombstone_id,
            )
            if delivered:
                return ForgetOutcome(
                    disposition=ForgetDisposition.FORGOTTEN,
                    reason=reason,
                    tombstone_id=row.tombstone_id,
                    content_erased_at=row.content_erased_at,
                    paths_excluded=(*_EXCLUDED_PATHS, _VECTOR_MIRROR_PATH),
                    details={"note": "already_erased_vector_delete_delivered"},
                )
            if not pending:
                self._enqueue_vector_delete(
                    db,
                    ref=ref,
                    tombstone_id=row.tombstone_id,
                    authority_decision_id=authority_decision_id,
                )
            return ForgetOutcome(
                disposition=ForgetDisposition.PARTIALLY_FORGOTTEN,
                reason=reason,
                tombstone_id=row.tombstone_id,
                content_erased_at=row.content_erased_at,
                paths_excluded=_EXCLUDED_PATHS,
                paths_unexcluded=(_VECTOR_MIRROR_PATH,),
                details={"note": "vector_delete_pending"},
            )

        destroyed = self._destroy_children(db, tenant_id=ref.tenant_id, memory_id=memory_id)

        # Derived content we cannot reconstruct: a reflection's insight text
        # may quote or paraphrase this memory. Deleting the reflection would
        # destroy other memories' contribution to it, so we report the gap
        # instead of guessing. This is the partial disposition's real cause.
        citing_reflections = self._reflections_citing(
            db, tenant_id=ref.tenant_id, memory_id=memory_id
        )

        self._blank_content(row)
        row.memory_lifecycle_state = STATE_FORGOTTEN
        row.forgotten_at = now
        row.content_erased_at = now
        row.tombstone_id = tombstone_id_for(
            tenant_id=ref.tenant_id,
            memory_id=memory_id,
            authorization=authorization,
        )

        # The supervised mirror worker accepts this delete only when the
        # lifecycle decision remains bound to the exact durable principal.
        # The write decision admitted content; this separate delete decision
        # authorizes removal and keeps both effects independently auditable.
        self._enqueue_vector_delete(
            db,
            ref=ref,
            tombstone_id=row.tombstone_id,
            authority_decision_id=authority_decision_id,
        )

        details: dict[str, object] = {"children_destroyed": destroyed}
        unexcluded = [_VECTOR_MIRROR_PATH]
        if citing_reflections:
            details["citing_reflection_ids"] = citing_reflections
            unexcluded.append("memory.reflective:derived_insight_text")

        return ForgetOutcome(
            disposition=ForgetDisposition.PARTIALLY_FORGOTTEN,
            reason=reason,
            tombstone_id=row.tombstone_id,
            content_erased_at=now,
            paths_excluded=_EXCLUDED_PATHS,
            paths_unexcluded=tuple(unexcluded),
            details=details,
        )

    @staticmethod
    def _vector_delete_state(
        db,
        *,
        ref: MemoryRef,
        user_id: str | None,
        agent_id: str | None,
        tombstone_id: str,
    ) -> tuple[bool, bool]:
        rows = list(
            db.execute(
                select(MemoryOutbox, MemoryAuthorityDecision)
                .join(
                    MemoryAuthorityDecision,
                    MemoryAuthorityDecision.id == MemoryOutbox.authority_decision_id,
                )
                .where(
                    MemoryOutbox.tenant_id == ref.tenant_id,
                    MemoryOutbox.kind == ref.kind.value,
                    MemoryOutbox.target_id == str(ref.id),
                    MemoryOutbox.operation == "delete",
                    MemoryAuthorityDecision.tenant_id == ref.tenant_id,
                    MemoryAuthorityDecision.user_id == user_id,
                    MemoryAuthorityDecision.agent_id == agent_id,
                )
            ).all()
        )
        valid_states: list[datetime | None] = []
        now = datetime.now(UTC)
        for outbox, authority in rows:
            # A terminal refusal is durable evidence, not an in-flight effect.
            # Treating it as pending would suppress a fresh independently
            # authorized repair forever.
            if outbox.refused_at is not None:
                continue
            payload = outbox.payload if isinstance(outbox.payload, dict) else {}
            actor_owns_scope = authority.actor_id in {authority.user_id, authority.agent_id}
            structurally_valid = (
                authority.decision == "allow"
                and authority.operation == "delete"
                and authority.purpose == "lifecycle"
                and authority.consent_basis == "explicit_user_action"
                and authority.policy_epoch == MEMORY_AUTHORITY_POLICY_EPOCH
                and actor_owns_scope
                and payload.get("tombstone_id") == tombstone_id
            )
            if not structurally_valid:
                continue
            if (
                outbox.processed_at is not None
                and authority.retention_expires_at is not None
                and authority.retention_expires_at <= outbox.processed_at
            ):
                continue
            if (
                outbox.processed_at is None
                and authority.retention_expires_at is not None
                and authority.retention_expires_at <= now
            ):
                continue
            valid_states.append(outbox.processed_at)
        return any(value is not None for value in valid_states), any(
            value is None for value in valid_states
        )

    @staticmethod
    def _enqueue_vector_delete(
        db,
        *,
        ref: MemoryRef,
        tombstone_id: str,
        authority_decision_id: str,
    ) -> None:
        db.add(
            MemoryOutbox(
                tenant_id=ref.tenant_id,
                kind=ref.kind.value,
                target_id=str(ref.id),
                authority_decision_id=authority_decision_id,
                operation="delete",
                payload={"id": str(ref.id), "tombstone_id": tombstone_id},
            )
        )

    @staticmethod
    def _blank_content(row) -> None:
        """Destroy every content-bearing column on the memory shell.

        ``content`` is NOT NULL, so it is emptied rather than nulled;
        ``content_erased_at`` is what distinguishes "erased" from "was always
        empty". The embedding goes too — a retained vector is retained
        content, recoverable by nearest-neighbour probing even with the text
        gone.
        """
        row.embedding = None
        row.content_raw_ref = None
        if hasattr(row, "content"):
            row.content = ""
        if hasattr(row, "insight"):
            row.insight = ""
        if hasattr(row, "question"):
            row.question = None
        if hasattr(row, "object_literal"):
            row.object_literal = None
        if hasattr(row, "object_id"):
            row.object_id = None
        if hasattr(row, "predicate"):
            row.predicate = ""
        if hasattr(row, "description"):
            row.description = None
        if hasattr(row, "steps"):
            row.steps = []
        if hasattr(row, "name"):
            row.name = f"erased:{row.id}"
        for attr, empty in (
            ("tags", list),
            ("entities", list),
            ("pii_flags", list),
            ("provenance", dict),
            ("reflected_into", list),
            ("source_ids", list),
            ("sources", list),
        ):
            if hasattr(row, attr):
                setattr(row, attr, empty())

    @staticmethod
    def _destroy_children(db, *, tenant_id: str, memory_id: str) -> dict[str, int]:
        """Hard-delete every content-bearing row attached to this memory.

        Deliberately excludes ``memory_lineage_edge`` and
        ``memory_reflection_link``: those carry ids only, no content, and they
        are the trail that shows a source *was* consumed. Erasing the trail
        would erase the evidence that the erasure was needed.
        """
        counts: dict[str, int] = {}
        counts["memory_artifact"] = (
            db.query(MemoryArtifact)
            .filter(
                MemoryArtifact.tenant_id == tenant_id,
                MemoryArtifact.memory_id == memory_id,
            )
            .delete(synchronize_session=False)
        )
        counts["memory_engineering"] = (
            db.query(MemoryEngineering)
            .filter(
                MemoryEngineering.tenant_id == tenant_id,
                MemoryEngineering.memory_id == memory_id,
            )
            .delete(synchronize_session=False)
        )
        return counts

    @staticmethod
    def _reflections_citing(db, *, tenant_id: str, memory_id: str) -> list[str]:
        """Reflection ids whose insight text may contain this memory."""
        stmt = (
            select(MemoryReflectionLink.reflection_id)
            .where(MemoryReflectionLink.tenant_id == tenant_id)
            .where(MemoryReflectionLink.source_memory_id == memory_id)
        )
        linked = set(db.execute(stmt).scalars().all())
        # The legacy JSON column is still dual-written (bus.py reflect path),
        # so a reflection can cite this memory without a link row existing.
        json_stmt = select(MemoryReflection.id, MemoryReflection.source_ids).where(
            MemoryReflection.tenant_id == tenant_id
        )
        for reflection_id, source_ids in db.execute(json_stmt).all():
            if memory_id in (source_ids or []):
                linked.add(reflection_id)
        return sorted(linked)

    @staticmethod
    def _write_disposition_audit(
        db,
        *,
        ref: MemoryRef,
        actor: str,
        outcome: ForgetOutcome,
        authority_decision_id: str | None = None,
    ) -> None:
        """Write the ONE audit row carrying the true disposition.

        The action string is derived from the disposition, so there is no way
        to write ``action="forget"`` over an outcome that did not forget
        anything — which is exactly the defect this replaces.
        """
        db.add(
            MemoryAudit(
                tenant_id=ref.tenant_id,
                actor=actor,
                action=outcome.audit_action,
                target_kind=ref.kind.value,
                target_id=str(ref.id),
                authority_decision_id=authority_decision_id,
                details=outcome.audit_details(),
            )
        )

    # -- helpers used by tests / introspection ------------------------------

    def episode_count(self, scope: MemoryOwnershipScope) -> int:
        """Count the episodic rows ``scope`` may read, excluding erased ones.

        Two invariants compose here. ND-09: a count is still a read — a
        tenant-wide count tells one principal how much memory the others
        hold, so it is scoped like every other read. Erasure (#362): a
        forgotten row must not be counted (``not_forgotten`` rather than
        ``recallable`` — an archived memory still exists and is still
        counted, an erased one is not); a tombstoned row that still
        increments a counter is still discoverable.
        """
        with self._session_factory() as db:
            _bind_memory_principal(
                db,
                tenant_id=scope.tenant_id,
                user_id=(None if scope.principal_agent_id else scope.principal_user_id),
                agent_id=scope.principal_agent_id,
                workspace=scope.authorization_snapshot,
                workspace_id=scope.workspace_id,
            )
            return int(
                db.execute(
                    select(func.count(MemoryEpisodic.id))
                    .where(MemoryEpisodic.tenant_id == scope.tenant_id)
                    .where(episodic_scope_clause(scope))
                    .where(not_forgotten(MemoryEpisodic))
                ).scalar_one()
                or 0
            )


_singleton: MemoryStore | None = None


def get_memory_store() -> MemoryStore:
    global _singleton
    if _singleton is None:
        _singleton = MemoryStore()
    return _singleton


def _safe_json_dump(value: Any) -> str:
    """Used by the outbox worker to serialise payloads. Defensive."""
    return json.dumps(value, default=str, sort_keys=True)
