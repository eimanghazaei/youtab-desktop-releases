"""The Qdrant outbox drain worker.

``memory_outbox`` is written on every durable memory mutation — an ``upsert``
when a memory is remembered, a ``delete`` when it is erased (``store._erase_row``)
or when consolidation supersedes it. Until this module existed nothing drained
the table: vectors were never mirrored into Qdrant, and an erased memory that had
somehow reached Qdrant would have stayed there forever. ``store._erase_row``
names the gap directly — "The vector mirror is drained by a worker that does not
exist yet" — and this is that worker.

What "drained" means here
-------------------------
After a drain pass over all four governed durable recall kinds, PostgreSQL and
Qdrant **converge**: Qdrant holds one point per live mirrored memory and no point
for one erased through the governed lifecycle path. Semantic and procedural
rows become eligible only after canonical governance resolves unanimous source
principal/workspace authority. Unresolved legacy rows remain durable and
pending; the worker neither drops nor acts on them.
The drain does not trust an outbox payload to still be true: every eligible row
is reconciled against current PostgreSQL state, so a pending upsert cannot
resurrect a memory erased a second later.

Delivery guarantees
-------------------
- **At-least-once with dedup.** The Qdrant point id is the memory id, so an
  upsert re-applied after a crash rewrites the same point and a delete re-applied
  removes an already-absent point — both are safe to retry. Nothing is exactly
  once and nothing needs to be.
- **Ordered per object.** Rows are processed in ``(target_id, id)`` order. A
  transient failure blocks later rows. A structurally or authoritatively
  invalid row is terminally refused with durable evidence, allowing the next
  independently authorized effect to advance without executing the bad row.
- **Fail-visible.** A row is marked ``processed_at`` only after Qdrant confirms.
  A failure records ``attempts`` and ``last_error`` and leaves the row
  unprocessed for the next pass; a row is never dropped silently.
- **Resumable.** Progress is the committed ``processed_at`` column, not in-memory
  state. A process killed mid-batch commits nothing, so the whole batch is
  re-drained; the point-id dedup makes the re-drain converge without doubles.

Concurrency
-----------
Claiming uses ``SELECT … FOR UPDATE SKIP LOCKED`` on PostgreSQL so two drain
workers never process the same row, and neither blocks on the other. On a
backend without ``SKIP LOCKED`` the clause is dropped and a single worker is
assumed.

Embedding-space identity (#370 integration)
------------------------------------------
Each point carries ``embedding_space_id`` in its payload so a vector lands in —
and can be filtered in — its original space after an Engine/model switch.
Collections remain partitioned by Memory kind and point ids remain stable
Memory ids, so switching models neither rewrites nor loses PostgreSQL Memory.
Lifecycle deletion removes that stable point from the kind collection.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from app.db.database import MemoryMaintenanceSessionLocal
from app.memory.authority import (
    MemoryWriteAuthority,
    validate_delete_authority,
    validate_reflection_authority,
    validate_write_authority,
)
from app.memory.config import MemoryConfig, get_memory_config
from app.memory.limits import MAX_MEMORY_OUTBOX_DB_LOCK_MS, MAX_MEMORY_OUTBOX_DB_STATEMENT_MS
from app.memory.models import (
    MemoryAuthorityDecision,
    MemoryEpisodic,
    MemoryOutbox,
    MemoryProcedure,
    MemoryReflection,
    MemorySemantic,
)
from app.memory.projection_contract import (
    CanonicalProjectionState,
    DurableGraphProjectionAdapter,
    ProjectionOperation,
    reconcile_projection_effect,
)
from app.memory.tombstone import STATE_ACTIVE
from app.memory.types import MemoryKind
from sqlalchemy import and_, case, exists, func, or_, select, text
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# The narrow Qdrant surface the drain needs. A real ``QdrantClient`` satisfies
# it; so does the in-memory fake the tests drive it with.
# ---------------------------------------------------------------------------


class QdrantLike(Protocol):
    def collection_exists(self, collection_name: str) -> bool: ...

    def create_collection(self, collection_name: str, vectors_config: Any) -> Any: ...

    def upsert(self, collection_name: str, points: Sequence[Any]) -> Any: ...

    def delete(self, collection_name: str, points_selector: Any) -> Any: ...

    def scroll(self, collection_name: str, **kwargs: Any) -> Any: ...


@dataclass
class DrainReport:
    upserted: int = 0
    deleted: int = 0
    failed: int = 0
    refused: int = 0
    batches: int = 0
    processed_ids: list[int] = field(default_factory=list)

    def merge(self, other: DrainReport) -> None:
        self.upserted += other.upserted
        self.deleted += other.deleted
        self.failed += other.failed
        self.refused += other.refused
        self.batches += other.batches
        self.processed_ids.extend(other.processed_ids)


#: Every kind that can appear in the outbox, mapped to its relational model.
#: Extensible: adding a mirrored kind is one line here.
_KIND_MODELS: dict[str, Any] = {
    MemoryKind.EPISODIC.value: MemoryEpisodic,
    MemoryKind.REFLECTIVE.value: MemoryReflection,
    MemoryKind.SEMANTIC.value: MemorySemantic,
    MemoryKind.PROCEDURAL.value: MemoryProcedure,
}

# Semantic/procedural projection is admitted only after consolidation proves a
# single principal/workspace authority scope. The row remains epistemically
# derived; projection admission must never promote it to verified truth.
_GOVERNED_VECTOR_KINDS = frozenset(
    {
        MemoryKind.EPISODIC.value,
        MemoryKind.REFLECTIVE.value,
        MemoryKind.SEMANTIC.value,
        MemoryKind.PROCEDURAL.value,
    }
)


@dataclass(frozen=True)
class _DecisionWorkspaceEvidence:
    """The workspace authority tuple carried by a persisted authority decision.

    ``_validate_scope`` (app/memory/authority.py) reads exactly these five
    attributes off ``scope.workspace`` via attribute access — it never inspects a
    workspace's ``workspace_kind`` or ``capabilities``, and the write-authority
    envelope never carried them. So the drain reconstructs only the authority tuple
    it is actually validated against, rather than fabricating a full ``WorkspaceScope``
    with invented kind/capabilities.
    """

    workspace_id: str | None
    membership_id: str | None
    membership_generation: int | None
    authorization_version: int | None
    workspace_epoch: int | None


@dataclass(frozen=True)
class _DrainValidationScope:
    """Duck-typed scope for the drain's re-validation of a persisted decision.

    ``validate_write_authority`` / ``validate_reflection_authority`` /
    ``validate_delete_authority`` all take ``scope: Any`` and read only
    ``tenant_id`` / ``user_id`` / ``agent_id`` / ``workspace`` off it. At WRITE time
    the request resolver supplies a full ``WorkspaceScope``; the episodic/reflective
    memory row does NOT persist workspace evidence, so at DRAIN time the immutable,
    row-bound authority decision is the authoritative record of the write's
    workspace (see ``_load_governed_authority``).
    """

    tenant_id: str
    user_id: str | None
    agent_id: str | None
    workspace: _DecisionWorkspaceEvidence | None


class OutboxEffectRefusedError(Exception):
    """A stable, terminal refusal decided before any provider mutation."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _now() -> datetime:
    return datetime.now(UTC)


def _embedding_space_of(row: Any, payload: dict[str, Any]) -> str | None:
    """The embedding space a memory's vector belongs to.

    Prefers the relational column (present once #370 lands), falls back to the
    outbox payload, then to the single implicit space (``None``).
    """
    column = getattr(row, "embedding_space_id", None)
    if column is not None:
        return str(column)
    space = payload.get("embedding_space_id")
    return str(space) if space is not None else None


def _is_live(kind: str, row: Any, *, now: datetime) -> bool:
    """Whether a memory should currently have a point in Qdrant.

    Erased (``forgotten``) and superseded memories are not live; the drain
    removes their points. This is the reconciliation that makes "forgotten"
    terminal in Qdrant, not just Postgres.
    """
    if row is None:
        return False
    state = getattr(row, "memory_lifecycle_state", None)
    if state is not None and state != STATE_ACTIVE:
        return False
    if kind == MemoryKind.SEMANTIC.value:
        if getattr(row, "superseded_by", None):
            return False
        valid_to = getattr(row, "valid_to", None)
        if valid_to is not None and valid_to <= now:
            return False
    return True


class OutboxDrain:
    """Drains ``memory_outbox`` into Qdrant so the two stores converge."""

    def __init__(
        self,
        qdrant: QdrantLike,
        *,
        session_factory: Any = MemoryMaintenanceSessionLocal,
        config: MemoryConfig | None = None,
        ensured_collections: set[str] | None = None,
        graph: DurableGraphProjectionAdapter | None = None,
    ) -> None:
        if session_factory is MemoryMaintenanceSessionLocal:
            from app.core.settings import get_settings

            get_settings().assert_memory_maintenance_configured()
        self._qdrant = qdrant
        self._session_factory = session_factory
        self._config = config or get_memory_config()
        self._ensured: set[str] = set(ensured_collections or ())
        self._graph = graph or DurableGraphProjectionAdapter()

    # -- collection routing --------------------------------------------------

    def _collection_for(self, kind: str, embedding_space_id: str | None) -> str:
        """Collection name for a kind (and, in future, an embedding space).

        ``embedding_space_id`` is accepted now and ignored until #370 gives a
        space its own collection; keeping it in the signature means erasure and
        upsert already agree on how a space maps to a collection.
        """
        cfg = self._config
        mapping = {
            MemoryKind.EPISODIC.value: cfg.qdrant_collection_episodic,
            MemoryKind.SEMANTIC.value: cfg.qdrant_collection_semantic,
            MemoryKind.REFLECTIVE.value: cfg.qdrant_collection_reflective,
            MemoryKind.PROCEDURAL.value: cfg.qdrant_collection_procedural,
        }
        try:
            return mapping[kind]
        except KeyError:
            raise ValueError(f"no Qdrant collection is configured for kind {kind!r}") from None

    def _ensure_collection(self, collection: str) -> None:
        if collection in self._ensured:
            return
        if not self._qdrant.collection_exists(collection):
            from qdrant_client.models import Distance, VectorParams

            self._qdrant.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(
                    size=self._config.embedding_dim, distance=Distance.COSINE
                ),
            )
        self._ensured.add(collection)

    # -- applying one row ----------------------------------------------------

    def _load_row(self, db: Session, kind: str, target_id: str) -> Any:
        model = _KIND_MODELS.get(kind)
        if model is None:
            raise OutboxEffectRefusedError("unknown_kind")
        return db.execute(select(model).where(model.id == target_id)).scalar_one_or_none()

    def _point_id(self, target_id: str) -> str:
        """The Qdrant point id for a memory. Identical for upsert and delete so
        the two converge; the memory id is already a UUID string."""
        return target_id

    def _delete_point(self, kind: str, target_id: str, embedding_space_id: str | None) -> None:
        from qdrant_client.models import PointIdsList

        collection = self._collection_for(kind, embedding_space_id)
        self._ensure_collection(collection)
        self._qdrant.delete(
            collection_name=collection,
            points_selector=PointIdsList(points=[self._point_id(target_id)]),
        )

    def _load_governed_authority(
        self, db: Session, outbox: MemoryOutbox, current: Any
    ) -> MemoryAuthorityDecision | None:
        if outbox.kind not in _GOVERNED_VECTOR_KINDS:
            return None
        if current is None:
            raise OutboxEffectRefusedError("missing_target")
        if current.tenant_id != outbox.tenant_id:
            raise OutboxEffectRefusedError("tenant_mismatch")
        authority = db.execute(
            select(MemoryAuthorityDecision).where(
                MemoryAuthorityDecision.id == outbox.authority_decision_id,
                MemoryAuthorityDecision.tenant_id == outbox.tenant_id,
                MemoryAuthorityDecision.user_id == current.user_id,
                MemoryAuthorityDecision.agent_id == current.agent_id,
            )
        ).scalar_one_or_none()
        if authority is None:
            raise OutboxEffectRefusedError("missing_authority")
        if current.user_id != authority.user_id or current.agent_id != authority.agent_id:
            raise OutboxEffectRefusedError("principal_mismatch")
        if authority.decision != "allow":
            raise OutboxEffectRefusedError("authority_denied")
        try:
            envelope = MemoryWriteAuthority(
                tenant_id=authority.tenant_id,
                user_id=authority.user_id,
                agent_id=authority.agent_id,
                operation=authority.operation,
                purpose=authority.purpose,
                consent_basis=authority.consent_basis,
                retention_class=authority.retention_class,
                retention_expires_at=authority.retention_expires_at,
                source_surface=authority.source_surface,
                grant_reference=authority.grant_reference,
                actor_id=authority.actor_id,
                correlation_id=authority.correlation_id,
                policy_epoch=authority.policy_epoch,
                consent_epoch=authority.consent_epoch,
                workspace_id=authority.workspace_id,
                membership_id=authority.membership_id,
                membership_generation=authority.membership_generation,
                workspace_authorization_version=authority.workspace_authorization_version,
                workspace_epoch=authority.workspace_epoch,
            )
        except Exception as exc:
            raise OutboxEffectRefusedError("authority_invalid") from exc
        # Reconstruct the validation scope's workspace from the bound authority
        # decision. The episodic/reflective row persists no workspace evidence, so
        # without this the workspace tuple defaults to all-None and
        # ``_validate_scope`` rejects EVERY workspace-scoped write (which is every
        # write from the public /v1/memory/remember path — it always resolves a
        # private workspace) as ``authority_invalid``, leaving the Qdrant mirror
        # permanently empty. The decision is immutable, server-created, and bound to
        # this row (id == outbox.authority_decision_id, principal-matched above and
        # re-checked below), so it is the authoritative record of the write's
        # workspace. This does NOT weaken validation: the exact tenant/user/agent
        # match, actor-owns-scope, current-policy-epoch, operation/purpose/consent,
        # and (for derived kinds) row-vs-decision workspace checks all still run and
        # still reject a mismatched, stale, or malformed authority — only the
        # workspace tuple the row cannot itself attest is taken from the bound
        # decision. A decision with no workspace (a non-workspace personal write)
        # yields ``workspace=None``, exactly as before.
        decision_workspace = (
            _DecisionWorkspaceEvidence(
                workspace_id=authority.workspace_id,
                membership_id=authority.membership_id,
                membership_generation=authority.membership_generation,
                authorization_version=authority.workspace_authorization_version,
                workspace_epoch=authority.workspace_epoch,
            )
            if authority.workspace_id is not None
            else None
        )
        exact_scope = _DrainValidationScope(
            tenant_id=current.tenant_id,
            user_id=current.user_id,
            agent_id=current.agent_id,
            workspace=decision_workspace,
        )
        if outbox.operation == "upsert":
            if current.authority_decision_id != outbox.authority_decision_id:
                raise OutboxEffectRefusedError("authority_binding_mismatch")
            try:
                if outbox.kind == MemoryKind.EPISODIC.value:
                    validate_write_authority(
                        scope=exact_scope,
                        authority=envelope,
                        source=current.source,
                    )
                elif outbox.kind == MemoryKind.REFLECTIVE.value:
                    validate_reflection_authority(scope=exact_scope, authority=envelope)
                elif outbox.kind in {
                    MemoryKind.SEMANTIC.value,
                    MemoryKind.PROCEDURAL.value,
                }:
                    # Derived rows retain a source write decision; that evidence
                    # scopes projection but is explicitly not promotion or
                    # adoption authority. Only the canonical admitted row can
                    # activate this rebuildable mirror.
                    if current.governance_state != "admitted":
                        raise OutboxEffectRefusedError("derived_memory_not_admitted")
                    if authority.workspace_id != current.workspace_id:
                        raise OutboxEffectRefusedError("workspace_mismatch")
                else:  # guarded by _GOVERNED_VECTOR_KINDS; defense in depth
                    raise OutboxEffectRefusedError("unsupported_kind")
            except OutboxEffectRefusedError:
                raise
            except Exception as exc:
                raise OutboxEffectRefusedError("authority_invalid") from exc
        elif outbox.operation == "delete":
            # A lifecycle request has its own immutable authority decision. It
            # must match the row's principal, but must not be confused with the
            # older write decision that admitted the content.
            try:
                validate_delete_authority(scope=exact_scope, authority=envelope)
            except Exception as exc:
                raise OutboxEffectRefusedError("authority_invalid") from exc
        else:
            raise OutboxEffectRefusedError("unsupported_operation")
        return authority

    def _upsert_point(
        self,
        kind: str,
        row: Any,
        embedding_space_id: str | None,
        authority: MemoryAuthorityDecision,
    ) -> None:
        from qdrant_client.models import PointStruct

        collection = self._collection_for(kind, embedding_space_id)
        self._ensure_collection(collection)
        payload = {
            "tenant_id": row.tenant_id,
            "memory_id": row.id,
            "kind": kind,
            "user_id": authority.user_id,
            "agent_id": authority.agent_id,
            "workspace_id": authority.workspace_id,
            "authority_decision_id": authority.id,
            "authority_policy_epoch": authority.policy_epoch,
            "purpose": authority.purpose,
            "consent_epoch": authority.consent_epoch,
            "retention_class": authority.retention_class,
            "retention_expires_at": (
                authority.retention_expires_at.isoformat()
                if authority.retention_expires_at is not None
                else None
            ),
            "memory_lifecycle_state": getattr(row, "memory_lifecycle_state", None),
            "tombstone_id": getattr(row, "tombstone_id", None),
            "embedding_space_id": embedding_space_id,
            "importance": getattr(row, "importance", None),
        }
        self._qdrant.upsert(
            collection_name=collection,
            points=[
                PointStruct(
                    id=self._point_id(row.id),
                    vector=list(row.embedding),
                    payload=payload,
                )
            ],
        )

    def _apply(self, db: Session, row: MemoryOutbox, *, now: datetime) -> str:
        """Apply one outbox row to Qdrant. Returns the effect ('upsert'/'delete').

        Reconciles against current relational state: an ``upsert`` of a memory
        that is now forgotten, superseded, or missing a vector converges to a
        delete, so the two stores agree regardless of enqueue ordering.
        """
        kind = row.kind
        payload = row.payload if isinstance(row.payload, dict) else {}
        current = self._load_row(db, kind, row.target_id)
        # Governed lifecycle retains a tombstoned shell. Refusing a missing
        # target prevents a tampered outbox id from becoming arbitrary Qdrant
        # deletion authority.
        if current is None:
            raise OutboxEffectRefusedError("missing_target")
        if current.tenant_id != row.tenant_id:
            raise OutboxEffectRefusedError("tenant_mismatch")
        authority = self._load_governed_authority(db, row, current)
        space = _embedding_space_of(current, payload)

        canonical = CanonicalProjectionState(
            tenant_id=current.tenant_id,
            user_id=current.user_id,
            workspace_id=getattr(current, "workspace_id", None),
            memory_kind=kind,
            memory_id=current.id,
            lifecycle_state=getattr(current, "memory_lifecycle_state", STATE_ACTIVE),
            tombstone_id=getattr(current, "tombstone_id", None),
            authority_decision_id=current.authority_decision_id,
            provenance_source_ids=tuple(getattr(current, "sources", None) or []),
        )
        requested = ProjectionOperation(row.operation)
        graph_effect = reconcile_projection_effect(requested, canonical)

        if row.operation == "delete":
            self._delete_point(kind, row.target_id, space)
            self._graph.apply(db, graph_effect)
            return "delete"

        if row.operation == "upsert":
            vector = getattr(current, "embedding", None)
            if (
                authority is not None
                and authority.decision == "allow"
                and _is_live(kind, current, now=now)
                and vector is not None
            ):
                self._upsert_point(kind, current, space, authority)
                self._graph.apply(db, graph_effect)
                return "upsert"
            # Not live any more (erased / superseded) or no vector to mirror:
            # converge to absent.
            self._delete_point(kind, row.target_id, space)
            self._graph.apply(db, graph_effect)
            return "delete"

        raise OutboxEffectRefusedError("unsupported_operation")

    # -- draining ------------------------------------------------------------

    def _claim(
        self,
        db: Session,
        batch_size: int,
        *,
        prefer_retries: bool,
    ) -> list[MemoryOutbox]:
        eligible = or_(
            MemoryOutbox.kind.in_([MemoryKind.EPISODIC.value, MemoryKind.REFLECTIVE.value]),
            # Governance admission controls publication, never removal. A
            # derived row can be quarantined after it was projected; its
            # lifecycle delete must still pass a now-ineligible stale upsert
            # and converge every rebuildable projection to absence.
            MemoryOutbox.operation == "delete",
            and_(
                MemoryOutbox.kind == MemoryKind.SEMANTIC.value,
                exists(
                    select(MemorySemantic.id).where(
                        MemorySemantic.id == MemoryOutbox.target_id,
                        MemorySemantic.tenant_id == MemoryOutbox.tenant_id,
                        MemorySemantic.governance_state == "admitted",
                    )
                ),
            ),
            and_(
                MemoryOutbox.kind == MemoryKind.PROCEDURAL.value,
                exists(
                    select(MemoryProcedure.id).where(
                        MemoryProcedure.id == MemoryOutbox.target_id,
                        MemoryProcedure.tenant_id == MemoryOutbox.tenant_id,
                        MemoryProcedure.governance_state == "admitted",
                    )
                ),
            ),
        )
        earliest_per_target = (
            select(func.min(MemoryOutbox.id))
            .where(
                MemoryOutbox.processed_at.is_(None),
                MemoryOutbox.refused_at.is_(None),
                MemoryOutbox.kind.in_(_GOVERNED_VECTOR_KINDS),
                eligible,
            )
            .group_by(MemoryOutbox.tenant_id, MemoryOutbox.kind, MemoryOutbox.target_id)
        )
        untouched_rank = case((func.coalesce(MemoryOutbox.attempts, 0) == 0, 0), else_=1)
        retry_rank = case((func.coalesce(MemoryOutbox.attempts, 0) > 0, 0), else_=1)
        priority = retry_rank if prefer_retries else untouched_rank
        stmt = (
            select(MemoryOutbox)
            .where(
                MemoryOutbox.processed_at.is_(None),
                MemoryOutbox.refused_at.is_(None),
                MemoryOutbox.kind.in_(_GOVERNED_VECTOR_KINDS),
                eligible,
                MemoryOutbox.id.in_(earliest_per_target),
            )
            # A permanently bad target cannot monopolize the first page:
            # untouched targets run before targets already attempted. Only the
            # earliest row per target is eligible, preserving object order.
            .order_by(priority.asc(), MemoryOutbox.id.asc())
            .limit(batch_size)
        )
        if db.bind is not None and db.bind.dialect.name == "postgresql":
            db.execute(
                text("SELECT set_config('statement_timeout', :timeout, true)"),
                {"timeout": f"{MAX_MEMORY_OUTBOX_DB_STATEMENT_MS}ms"},
            )
            db.execute(
                text("SELECT set_config('lock_timeout', :timeout, true)"),
                {"timeout": f"{MAX_MEMORY_OUTBOX_DB_LOCK_MS}ms"},
            )
            stmt = stmt.with_for_update(skip_locked=True)
        return list(db.execute(stmt).scalars().all())

    def drain_once(
        self,
        *,
        batch_size: int = 100,
        now: datetime | None = None,
        should_stop: Callable[[], bool] | None = None,
        prefer_retries: bool = False,
    ) -> DrainReport:
        """Claim and process one batch. Commits successes; leaves failures.

        A ``BaseException`` (an abrupt kill) is not caught: the ``with`` block
        rolls the session back so no ``processed_at`` is persisted and the batch
        is re-drained. Ordinary per-row errors are caught and made visible on the
        row instead of aborting the whole batch.
        """
        now = now or _now()
        report = DrainReport()
        with self._session_factory() as db:
            rows = self._claim(db, batch_size, prefer_retries=prefer_retries)
            if not rows:
                return report
            report.batches = 1
            blocked_targets: set[str] = set()
            for row in rows:
                if should_stop is not None and should_stop():
                    break
                if row.target_id in blocked_targets:
                    # An earlier row for this memory failed this pass; preserve
                    # per-object ordering by not applying a later one yet.
                    continue
                row.attempts = (row.attempts or 0) + 1
                try:
                    effect = self._apply(db, row, now=now)
                except OutboxEffectRefusedError as exc:
                    row.refused_at = now
                    row.refusal_reason = exc.reason
                    row.last_error = type(exc).__name__
                    report.refused += 1
                    log.warning(
                        "outbox row id=%s kind=%s op=%s refused reason=%s",
                        row.id,
                        row.kind,
                        row.operation,
                        exc.reason,
                    )
                    continue
                except Exception as exc:
                    row.last_error = type(exc).__name__
                    blocked_targets.add(row.target_id)
                    report.failed += 1
                    log.warning(
                        "outbox row id=%s kind=%s op=%s failed error_type=%s",
                        row.id,
                        row.kind,
                        row.operation,
                        type(exc).__name__,
                    )
                    continue
                row.processed_at = now
                row.last_error = None
                report.processed_ids.append(row.id)
                if effect == "upsert":
                    report.upserted += 1
                else:
                    report.deleted += 1
            db.commit()
        return report

    def drain_until_empty(
        self, *, batch_size: int = 100, max_batches: int = 10_000, now: datetime | None = None
    ) -> DrainReport:
        """Drain repeatedly until a pass claims nothing (or a bound is hit)."""
        total = DrainReport()
        for _ in range(max_batches):
            batch = self.drain_once(batch_size=batch_size, now=now)
            total.merge(batch)
            # A failed row remains pending. Retrying it thousands of times in
            # one call is unbounded provider work and hides the failure behind
            # a hot loop; the supervised worker owns later backoff/retry cycles.
            if batch.batches == 0 or batch.failed:
                break
        return total

    def pending_count(self) -> int:
        with self._session_factory() as db:
            return len(
                db.execute(
                    select(MemoryOutbox.id).where(
                        MemoryOutbox.processed_at.is_(None),
                        MemoryOutbox.refused_at.is_(None),
                    )
                )
                .scalars()
                .all()
            )

    def rebuild_scope(
        self,
        *,
        tenant_id: str,
        user_id: str | None,
        workspace_id: str | None,
        now: datetime | None = None,
    ) -> None:
        """Replace both derived projections with exact canonical scoped truth."""
        from qdrant_client.models import PointIdsList

        now = now or _now()
        with self._session_factory() as db:
            states: list[CanonicalProjectionState] = []
            expected: dict[str, set[str]] = {}
            for kind, model in _KIND_MODELS.items():
                if kind not in {MemoryKind.SEMANTIC.value, MemoryKind.PROCEDURAL.value}:
                    continue
                rows = list(
                    db.execute(
                        select(model).where(
                            model.tenant_id == tenant_id,
                            model.user_id == user_id,
                            model.workspace_id == workspace_id,
                        )
                    ).scalars()
                )
                live = [
                    row
                    for row in rows
                    if _is_live(kind, row, now=now)
                    and row.governance_state == "admitted"
                    and row.embedding is not None
                ]
                expected[kind] = {row.id for row in live}
                for row in live:
                    authority = db.get(MemoryAuthorityDecision, row.authority_decision_id)
                    if authority is None:
                        raise OutboxEffectRefusedError("missing_authority")
                    self._upsert_point(kind, row, _embedding_space_of(row, {}), authority)
                    states.append(
                        CanonicalProjectionState(
                            tenant_id=tenant_id,
                            user_id=user_id,
                            workspace_id=workspace_id,
                            memory_kind=kind,
                            memory_id=row.id,
                            lifecycle_state=STATE_ACTIVE,
                            tombstone_id=None,
                            authority_decision_id=row.authority_decision_id,
                            provenance_source_ids=tuple(row.sources or []),
                        )
                    )
                collection = self._collection_for(kind, None)
                self._ensure_collection(collection)
                offset = None
                while True:
                    points, next_offset = self._qdrant.scroll(
                        collection_name=collection,
                        limit=256,
                        offset=offset,
                        with_payload=True,
                    )
                    extras = [
                        point.id
                        for point in points
                        if point.payload.get("tenant_id") == tenant_id
                        and point.payload.get("user_id") == user_id
                        and point.payload.get("workspace_id") == workspace_id
                        and str(point.id) not in expected[kind]
                    ]
                    if extras:
                        self._qdrant.delete(
                            collection_name=collection,
                            points_selector=PointIdsList(points=extras),
                        )
                    if next_offset is None:
                        break
                    offset = next_offset
            self._graph.rebuild(
                db, states, tenant_id=tenant_id, user_id=user_id, workspace_id=workspace_id
            )
            db.commit()

    def unresolved_failure_count(self) -> int:
        """Count governed rows that failed and still lack a delivery receipt."""

        with self._session_factory() as db:
            return int(
                db.execute(
                    select(func.count(MemoryOutbox.id)).where(
                        MemoryOutbox.processed_at.is_(None),
                        MemoryOutbox.refused_at.is_(None),
                        MemoryOutbox.last_error.is_not(None),
                        MemoryOutbox.kind.in_(_GOVERNED_VECTOR_KINDS),
                    )
                ).scalar_one()
            )


__all__ = ["DrainReport", "OutboxDrain", "OutboxEffectRefusedError", "QdrantLike"]
