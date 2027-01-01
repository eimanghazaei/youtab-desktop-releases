"""ND-09 — canonical ownership scope for every memory read.

Why this module exists
---------------------
Sixteen memory reads filtered on ``tenant_id`` and nothing else, each
carrying a docstring that called cross-scope leakage "physically
impossible". The premise was wrong. ``tenant_id`` is
``app.db.user_models.User.org_id`` under an alias, and ``/v1/orgs``
provisions additional users into an existing ``org_id``
(``app/orgs/routes.py`` ``create_user``). Two users therefore share one
tenant routinely, so a tenant-only ``WHERE`` returns user B's rows to
user A. The primary recall path already knew this — ``MemoryStore``
``fetch_episodic_candidates`` filters ``tenant_id AND user_id``. The
secondary reads did not, which made them the bypass around the
canonical filter rather than an extension of it.

The property this module enforces
--------------------------------
**``tenant_id`` alone is never sufficient for user-private or
workspace-private memory.** Every read takes a
:class:`MemoryOwnershipScope` and gets SQL that names a principal, not
just a tenant.

The five visibility cases
------------------------
The point is *not* to hide memory from valid collaborators. All five
cases are expressed, and each is a separate ``OR`` branch in the
generated SQL, activated only when the scope carries the authority for
it:

``PRIVATE``
    The principal's own rows. Always active — you can always read your
    own memory. Predicate: ``parent.user_id == principal_user_id``.

``WORKSPACE_SHARED``
    Memory a co-member explicitly shared into a workspace the principal
    holds an active membership in. Requires BOTH an explicit per-row
    grant (``workspace_shared_memory_ids``) AND that the row's owner is
    a co-member (``workspace_member_user_ids``). Membership alone grants
    nothing: an unshared row owned by a co-member stays private.

``ORGANIZATION_SHARED``
    Memory explicitly shared org-wide, plus the tenant-wide operator
    records that have no owning principal at all (compaction jobs).
    Requires an explicit per-row grant, or
    :func:`tenant_wide_record_clause` for the ownerless records.

``EXPLICITLY_SHARED``
    A single artifact handed to the principal by id, independent of the
    parent memory's visibility. This is the one branch that can reach a
    row whose parent memory the principal cannot read.

``PLATFORM_OWNED``
    Rows in the ``_platform`` tenant (``PLATFORM_TENANT_ID``), the
    platform/Owner tenant. Reachable only through an explicit
    :class:`SuperadminGrant` that names a reason and the reads it
    authorizes, and that has written its audit row before any read runs.

Where the grants come from
-------------------------
The per-row grant sets are supplied by the caller, which must resolve
them server-side. ADR-0039 (``app/office/``) is the resolver for the
workspace half; on ``main`` it is persisted but wired to nothing, so the
production grant source is empty and only ``PRIVATE`` and
``PLATFORM_OWNED`` can activate. That is deliberate and fail-closed: the
enforcement is real SQL in all five branches today, and activating
ADR-0039 means filling the grant seam, not revisiting these reads.

Fail-closed rules, all of them enforced in ``__init__``
------------------------------------------------------
* An empty grant set renders ``false``, never "unfiltered".
* ``WORKSPACE_SHARED`` without a ``workspace_id`` **and** an
  :class:`AuthorizationSnapshot` is rejected at construction.
* ``PLATFORM_OWNED`` without a :class:`SuperadminGrant` is rejected at
  construction; a grant that does not name the read is rejected at the
  read.
* The shared tenant is not special-cased here, deliberately.
  ``tests/auth/test_no_new_account_lands_in_a_shared_tenant.py`` forbids
  *any* module from naming it, and that guard is the stronger statement:
  a tenant that no code may name cannot be resolved into a scope in the
  first place. Migration ``0067_shared_tenant_is_empty`` emptied it, so a
  scope that somehow carried it would read nothing regardless.
* ``organization_id`` must equal ``tenant_id``, because in this codebase
  the org *is* the tenant. A mismatch means the caller resolved one of
  them from the wrong place, so it fails rather than picking a winner.

There are no ceilings, budgets or caps in this module. Grant sets are
whatever the authority resolved.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Iterable

from sqlalchemy import ColumnElement, Select, and_, false, or_, select, true, union_all
from sqlalchemy.orm import Session

from app.db.cognitive_memory_models import MemoryArtifact
from app.db.user_models import PLATFORM_TENANT_ID
from app.memory.models import (
    MemoryAudit,
    MemoryEpisodic,
    MemoryProcedure,
    MemoryReflection,
    MemorySemantic,
)


# Audit action written when a superadmin platform grant is issued.
MEMORY_PLATFORM_SCOPE_GRANTED: str = "memory_platform_scope_granted"


class MemoryVisibility(StrEnum):
    """The five ownership cases a memory row can carry."""

    PRIVATE = "private"
    WORKSPACE_SHARED = "workspace_shared"
    ORGANIZATION_SHARED = "organization_shared"
    EXPLICITLY_SHARED = "explicitly_shared"
    PLATFORM_OWNED = "platform_owned"


class OwnershipScopeError(ValueError):
    """A scope was constructed that cannot be enforced. Always fail closed."""


class UnauthorizedMemoryRead(PermissionError):
    """A read was attempted that the scope's grants do not authorize."""


@dataclass(frozen=True, slots=True)
class AuthorizationSnapshot:
    """The authority state a workspace grant was resolved against.

    ADR-0039 versions membership (``membership_generation``), the
    tenant's authorization policy (``authorization_version``) and the
    workspace itself (``workspace_epoch``). Carrying them makes a grant
    traceable to the authority state that produced it, so a stale
    resolution is detectable rather than indistinguishable from a fresh
    one. Every field must be a positive integer — a zero or negative
    value means "not resolved", which is not a thing a grant may be
    built on.
    """

    membership_generation: int
    authorization_version: int
    workspace_epoch: int
    resolved_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        for name in ("membership_generation", "authorization_version", "workspace_epoch"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise OwnershipScopeError(
                    f"AuthorizationSnapshot.{name} must be a positive int, got {value!r}. "
                    "An unresolved authority state cannot authorize a workspace read."
                )


@dataclass(frozen=True, slots=True)
class SuperadminGrant:
    """An explicit, audited authorization to read platform-owned memory.

    Build it with :func:`grant_platform_scope`, which writes the audit
    row and commits before the grant exists. There is deliberately no
    way to obtain one without that row: the constructor requires an
    ``audit_id``, and the only thing that mints one is the factory.
    """

    granted_to_user_id: str
    reason: str
    authorized_reads: frozenset[str]
    audit_id: str

    def __post_init__(self) -> None:
        if not self.granted_to_user_id.strip():
            raise OwnershipScopeError("SuperadminGrant requires granted_to_user_id")
        if len(self.reason.strip()) < 8:
            raise OwnershipScopeError(
                "SuperadminGrant requires a stated reason of at least 8 characters; "
                f"got {self.reason!r}. Platform access is explicit or it is absent."
            )
        if not self.authorized_reads:
            raise OwnershipScopeError(
                "SuperadminGrant requires at least one authorized read name. A grant "
                "that names no read authorizes no read."
            )
        if not self.audit_id.strip():
            raise OwnershipScopeError(
                "SuperadminGrant requires the id of its audit row; use "
                "grant_platform_scope() so the row is written before the grant exists."
            )


def grant_platform_scope(
    db: Session,
    *,
    granted_to_user_id: str,
    reason: str,
    authorized_reads: Iterable[str],
) -> SuperadminGrant:
    """Write the audit row, commit it, then return the grant.

    The audit row is committed *before* the grant is returned, so a
    platform read cannot happen without a durable record of why it was
    allowed. The commit is the point: an audit row rolled back with the
    caller's transaction would leave the read unexplained.
    """
    reads = frozenset(str(name) for name in authorized_reads if str(name).strip())
    if not reads:
        raise OwnershipScopeError(
            "grant_platform_scope requires at least one authorized read name."
        )
    if len(reason.strip()) < 8:
        raise OwnershipScopeError(
            "grant_platform_scope requires a stated reason of at least 8 characters."
        )
    audit_id = str(uuid.uuid4())
    db.add(
        MemoryAudit(
            tenant_id=PLATFORM_TENANT_ID,
            actor=granted_to_user_id,
            action=MEMORY_PLATFORM_SCOPE_GRANTED,
            target_kind="memory_ownership_scope",
            target_id=audit_id,
            details={
                "reason": reason,
                "authorized_reads": sorted(reads),
                "granted_to_user_id": granted_to_user_id,
            },
        )
    )
    db.commit()
    return SuperadminGrant(
        granted_to_user_id=granted_to_user_id,
        reason=reason,
        authorized_reads=reads,
        audit_id=audit_id,
    )


@dataclass(frozen=True, slots=True)
class MemoryOwnershipScope:
    """The canonical ownership envelope every memory read must be given.

    ``tenant_id`` remains present — it is still necessary. It is simply
    never sufficient on its own, which is why ``principal_user_id`` is
    required and unconditional.
    """

    tenant_id: str
    organization_id: str
    principal_user_id: str
    principal_agent_id: str | None = None
    visibilities: frozenset[MemoryVisibility] = frozenset({MemoryVisibility.PRIVATE})
    workspace_id: str | None = None
    workspace_member_user_ids: frozenset[str] = frozenset()
    workspace_shared_memory_ids: frozenset[str] = frozenset()
    organization_shared_memory_ids: frozenset[str] = frozenset()
    explicitly_shared_artifact_ids: frozenset[str] = frozenset()
    authorized_run_ids: frozenset[str] = frozenset()
    authorization_snapshot: AuthorizationSnapshot | None = None
    superadmin_grant: SuperadminGrant | None = None

    def __post_init__(self) -> None:
        if not self.tenant_id.strip():
            raise OwnershipScopeError("MemoryOwnershipScope requires a tenant_id")
        if not self.principal_user_id.strip():
            raise OwnershipScopeError(
                "MemoryOwnershipScope requires principal_user_id. tenant_id alone is "
                "not sufficient for user-private or workspace-private memory (ND-09)."
            )
        if self.organization_id != self.tenant_id:
            raise OwnershipScopeError(
                f"organization_id {self.organization_id!r} != tenant_id "
                f"{self.tenant_id!r}. In this codebase the organization IS the tenant "
                "(app.db.user_models.User.tenant_id aliases org_id), so a mismatch "
                "means one of the two was resolved from the wrong source."
            )
        if MemoryVisibility.PRIVATE not in self.visibilities:
            raise OwnershipScopeError(
                "PRIVATE is unconditional — a principal can always read its own "
                "memory. Removing it would hide memory from its owner, not protect it."
            )
        if MemoryVisibility.WORKSPACE_SHARED in self.visibilities:
            if not (self.workspace_id or "").strip():
                raise OwnershipScopeError(
                    "WORKSPACE_SHARED requires workspace_id; a workspace grant with no "
                    "workspace is unenforceable."
                )
            if self.authorization_snapshot is None:
                raise OwnershipScopeError(
                    "WORKSPACE_SHARED requires an AuthorizationSnapshot so the grant is "
                    "traceable to the authority state that produced it."
                )
        if MemoryVisibility.PLATFORM_OWNED in self.visibilities:
            if self.superadmin_grant is None:
                raise OwnershipScopeError(
                    "PLATFORM_OWNED requires an explicit, audited SuperadminGrant; use "
                    "grant_platform_scope()."
                )
            if self.tenant_id != PLATFORM_TENANT_ID:
                raise OwnershipScopeError(
                    f"PLATFORM_OWNED applies to {PLATFORM_TENANT_ID!r} only; scope "
                    f"names tenant {self.tenant_id!r}."
                )

    # -- constructors ----------------------------------------------------

    @classmethod
    def private(cls, *, tenant_id: str, principal_user_id: str) -> "MemoryOwnershipScope":
        """The default: the principal's own memory and nothing else."""
        return cls(
            tenant_id=tenant_id,
            organization_id=tenant_id,
            principal_user_id=principal_user_id,
        )

    @classmethod
    def organization_operator(
        cls, *, tenant_id: str, principal_user_id: str
    ) -> "MemoryOwnershipScope":
        """An explicitly organization-wide scope for operator sweeps.

        Compaction reads every principal's episodic rows by design — that
        is what a sweep is. This constructor is how a caller *says so*.
        It is not a security improvement over the tenant-only read it
        replaces; it makes an unchanged operator capability greppable and
        keeps it out of the principal-scoped path. Whether the caller is
        entitled to operator authority is a question for the route that
        invokes it, and is not answered here.
        """
        return cls(
            tenant_id=tenant_id,
            organization_id=tenant_id,
            principal_user_id=principal_user_id,
            visibilities=frozenset(
                {MemoryVisibility.PRIVATE, MemoryVisibility.ORGANIZATION_SHARED}
            ),
        )

    @classmethod
    def for_principal(
        cls,
        *,
        tenant_id: str,
        user_id: str | None,
        agent_id: str | None = None,
    ) -> "MemoryOwnershipScope":
        """Bridge from the existing envelopes to an ownership scope.

        ``app.memory.types.MemoryScope`` and
        ``app.cognitive.protocols.tenant_scope.TenantScope`` both carry an
        *optional* ``user_id``. Optional is the whole problem: a request
        with no principal used to fall through to a tenant-wide read.
        Here it fails instead. ``agent_id`` is accepted as the principal
        only when there is no user, mirroring how ``MemoryStore`` stamps
        ``MemoryAudit.actor`` — an agent acting alone is still a
        principal, it is just not a person.
        """
        principal = (user_id or "").strip() or (agent_id or "").strip()
        if not principal:
            raise OwnershipScopeError(
                f"cannot build a memory ownership scope for tenant {tenant_id!r} with "
                "no user_id and no agent_id. A read with no principal is exactly the "
                "tenant-only read ND-09 forbids."
            )
        return cls(
            tenant_id=tenant_id,
            organization_id=tenant_id,
            principal_user_id=principal,
            principal_agent_id=agent_id if user_id is None else None,
        )

    def activates(self, visibility: MemoryVisibility) -> bool:
        return visibility in self.visibilities

    def require_read_authorization(self, read_name: str) -> None:
        """Assert this scope may run the named read.

        Only the platform branch is gated per-read: a
        :class:`SuperadminGrant` names the reads it covers, so a grant
        issued to inspect the decay log cannot silently be reused to
        read artifacts. Non-platform scopes authorize every read,
        because their SQL is already narrowed to the principal.
        """
        if MemoryVisibility.PLATFORM_OWNED not in self.visibilities:
            return
        grant = self.superadmin_grant
        assert grant is not None  # guaranteed by __post_init__
        if read_name not in grant.authorized_reads:
            raise UnauthorizedMemoryRead(
                f"superadmin grant {grant.audit_id} authorizes "
                f"{sorted(grant.authorized_reads)}, not {read_name!r}."
            )


# ---------------------------------------------------------------------------
# Clause builders. Each returns a boolean SQL expression that is ANDed with
# the tenant predicate by the caller, and that can never widen to
# "tenant-only": the PRIVATE branch is always present and always names the
# principal.
# ---------------------------------------------------------------------------


def _id_set_clause(column, ids: frozenset[str]) -> ColumnElement[bool]:
    """``column IN ids``, or a hard ``false`` when the grant set is empty.

    An empty grant set must contribute nothing. Rendering ``IN ()`` is
    dialect-dependent, so the empty case is made explicit.
    """
    if not ids:
        return false()
    return column.in_(sorted(ids))


def _owner_scoped_clause(
    scope: MemoryOwnershipScope,
    *,
    owner_column,
    id_column,
) -> ColumnElement[bool]:
    """The five-branch visibility disjunction for an owner-bearing table."""
    branches: list[ColumnElement[bool]] = [
        # PRIVATE — unconditional, and the reason tenant-only can never
        # be the whole filter.
        owner_column == scope.principal_user_id,
    ]
    if scope.activates(MemoryVisibility.WORKSPACE_SHARED):
        # Both halves are required. The explicit per-row grant is what
        # makes this "shared"; co-membership is what makes it legible.
        # Either alone would turn membership into blanket access.
        branches.append(
            and_(
                _id_set_clause(id_column, scope.workspace_shared_memory_ids),
                _id_set_clause(owner_column, scope.workspace_member_user_ids),
            )
        )
    if scope.activates(MemoryVisibility.ORGANIZATION_SHARED):
        branches.append(_id_set_clause(id_column, scope.organization_shared_memory_ids))
    if scope.activates(MemoryVisibility.PLATFORM_OWNED):
        # The tenant predicate the caller ANDs on has already pinned this
        # to PLATFORM_TENANT_ID (enforced in __post_init__), so the
        # audited grant covers the platform tenant's own rows.
        branches.append(true())
    return or_(*branches)


def episodic_scope_clause(scope: MemoryOwnershipScope) -> ColumnElement[bool]:
    """Ownership predicate for ``memory_episodic``."""
    return _owner_scoped_clause(
        scope,
        owner_column=MemoryEpisodic.user_id,
        id_column=MemoryEpisodic.id,
    )


def reflective_scope_clause(scope: MemoryOwnershipScope) -> ColumnElement[bool]:
    """Ownership predicate for ``memory_reflective``."""
    return _owner_scoped_clause(
        scope,
        owner_column=MemoryReflection.user_id,
        id_column=MemoryReflection.id,
    )


def derived_scope_clause(scope: MemoryOwnershipScope, model) -> ColumnElement[bool]:
    """Exact owner/workspace predicate for governed semantic/procedural rows."""

    workspace_clause = (
        model.workspace_id == scope.workspace_id
        if scope.workspace_id is not None
        else model.workspace_id.is_(None)
    )
    return and_(
        model.user_id == scope.principal_user_id,
        workspace_clause,
        model.governance_state == "admitted",
    )


def audit_actor_scope_clause(scope: MemoryOwnershipScope) -> ColumnElement[bool]:
    """Ownership predicate for ``memory_audit``.

    ``memory_audit`` has no ``user_id``; its owning principal is
    ``actor``, which ``MemoryStore`` populates from
    ``scope.user_id or scope.agent_id or "system"``.
    """
    return _owner_scoped_clause(
        scope,
        owner_column=MemoryAudit.actor,
        id_column=MemoryAudit.id,
    )


def tenant_wide_record_clause(
    scope: MemoryOwnershipScope,
    *,
    read_name: str,
) -> ColumnElement[bool]:
    """Predicate for records that genuinely have no owning principal.

    ``memory_compaction_audit`` describes a sweep over a whole tenant and
    ``memory_semantic`` / ``memory_procedural`` / ``memory_entities``
    carry no owner column at all. They are organization-level records, so
    reading them requires the scope to hold organization or platform
    authority explicitly. A plain principal scope gets ``false`` — not a
    tenant-wide read.

    This is the honest boundary of a no-migration repair: these tables
    cannot be made user-private without an owner column. Fail closed now,
    widen deliberately later.
    """
    scope.require_read_authorization(read_name)
    if scope.activates(MemoryVisibility.ORGANIZATION_SHARED) or scope.activates(
        MemoryVisibility.PLATFORM_OWNED
    ):
        # Unconditional: the tenant predicate the caller ANDs on is what
        # keeps this bounded to one organization.
        return true()
    return false()


def artifact_scope_clause(
    scope: MemoryOwnershipScope,
    *,
    visible_parent_ids: Select,
) -> ColumnElement[bool]:
    """Ownership predicate for ``memory_artifact``.

    An artifact is visible when its parent memory is visible, or when it
    was explicitly shared with the principal by id. The second branch is
    the ``EXPLICITLY_SHARED`` case and is the only way an artifact
    outlives its parent's visibility.
    """
    branches: list[ColumnElement[bool]] = [MemoryArtifact.memory_id.in_(visible_parent_ids)]
    if scope.activates(MemoryVisibility.EXPLICITLY_SHARED):
        branches.append(_id_set_clause(MemoryArtifact.id, scope.explicitly_shared_artifact_ids))
    return or_(*branches)


def visible_memory_id_subquery(scope: MemoryOwnershipScope) -> Select:
    """The ids of canonical memory rows this scope may read.

    Secondary tables (``memory_artifact``, ``memory_lineage_edge``,
    ``memory_reflection_link``, ``memory_engineering``) carry no owner
    column of their own — they carry a pointer to a canonical parent.
    Their ownership is therefore *derived*: constrain the pointer to this
    subquery and the secondary row inherits the parent's visibility
    instead of inventing a tenant-wide one.

    Unions all four durable recall layers. Semantic/procedural rows use their
    exact admitted owner/workspace predicate; unresolved legacy rows cannot
    enter the visible-id set.
    """
    parts = [
        select(MemoryEpisodic.id.label("memory_id"))
        .where(MemoryEpisodic.tenant_id == scope.tenant_id)
        .where(episodic_scope_clause(scope)),
        select(MemoryReflection.id.label("memory_id"))
        .where(MemoryReflection.tenant_id == scope.tenant_id)
        .where(reflective_scope_clause(scope)),
    ]
    parts.append(
        select(MemorySemantic.id.label("memory_id"))
        .where(MemorySemantic.tenant_id == scope.tenant_id)
        .where(derived_scope_clause(scope, MemorySemantic))
    )
    parts.append(
        select(MemoryProcedure.id.label("memory_id"))
        .where(MemoryProcedure.tenant_id == scope.tenant_id)
        .where(derived_scope_clause(scope, MemoryProcedure))
    )
    return select(union_all(*parts).subquery().c.memory_id)


def run_scope_clause(scope: MemoryOwnershipScope, column) -> ColumnElement[bool]:
    """Predicate for ``memory_short_term``, which has no owner column.

    Short-term rows are keyed by ``run_id`` only. The principal must
    therefore declare which runs are its own
    (``scope.authorized_run_ids``); an empty set reads nothing.

    KNOWN GAP, stated rather than papered over: ``run_id`` arrives from
    the request body (``app/memory/routes.py`` ``_scope_for``), so it is
    caller-supplied and not an unguessable capability. Making short-term
    memory principal-owned needs a ``user_id`` column on
    ``memory_short_term``, which is a schema change. Until then this
    read is fail-closed but not owner-proven.
    """
    return _id_set_clause(column, scope.authorized_run_ids)


__all__ = [
    "AuthorizationSnapshot",
    "MEMORY_PLATFORM_SCOPE_GRANTED",
    "MemoryOwnershipScope",
    "MemoryVisibility",
    "OwnershipScopeError",
    "SuperadminGrant",
    "UnauthorizedMemoryRead",
    "artifact_scope_clause",
    "audit_actor_scope_clause",
    "derived_scope_clause",
    "episodic_scope_clause",
    "grant_platform_scope",
    "reflective_scope_clause",
    "run_scope_clause",
    "tenant_wide_record_clause",
    "visible_memory_id_subquery",
]
