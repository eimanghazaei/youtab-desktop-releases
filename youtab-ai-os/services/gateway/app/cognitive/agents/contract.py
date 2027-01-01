"""Phase 6.6.2 ★ — DefaultAgentRoleContract production wiring.

This module is the canonical home for the production
:class:`AgentRoleContract` implementation. Phase 6.6.1 shipped the
substrate shell (constants + helper signatures). Phase 6.6.2 (this
commit) fills the read-through bodies + migrates
:class:`DefaultAgentRoleContract` here from
:mod:`app.cognitive.agents.protocols` (which now re-exports it).

Read-through pattern (mirrors :class:`DefaultRoleRegistry.get_role`
shipped in Phase 6.5.2):

* Honor the ``cognitive_roles_enabled`` feature flag. Flag off →
  return ``None`` (the substrate is dormant; downstream act-step
  enforcement is upstream-short-circuited at the resolver layer).
* Open a tenant-scoped session via :data:`SessionLocal` (Phase 6.5
  preserved tenant-isolation discipline; nothing here loosens it).
* Look up the row via :func:`get_role_in_session` — Phase 6.5 reader.
* Return the requested sub-shape (tool_acl / memory_scope /
  reflection_policy) or ``None`` if the role row is absent.

No DB writes. No LLM calls. No new persistence. Per ADR 0013, the
Phase 6.5 catalog is the only persistence layer; Phase 6.6 is pure
consumption.

Verification-required marker (per ADR 0014 + Operating Principle 11):

* :data:`VERIFICATION_REQUIRED_METADATA_KEY` keys the boolean in
  :attr:`AgentRoleDefinition.metadata`.
* :data:`ROLES_REQUIRING_VERIFICATION` pins the 4 seed-role kinds
  that carry the marker. Phase 6.6.2 fills the seed metadata via
  :mod:`app.cognitive.agents.seed_roles` (this module no longer owns
  the per-role flagging — see seed_roles for the actual assignment).
* Read via :meth:`DefaultAgentRoleContract.verification_required_for`.
  Until that method landed the key had **no reader anywhere in the
  tree** — it was set on 4 seed roles by
  :mod:`app.cognitive.agents.seed_roles` and consumed by nothing,
  which left ADR 0014 component 3 inert. The decision kernel that
  consumes it is :mod:`app.cognitive.agents.verification`; the
  enforcement point is the reason-step gate in
  :mod:`app.cognitive.loop.steps.reason`.
"""

from __future__ import annotations

from app.cognitive.agents.models import (
    AgentRoleDefinition,
    AgentRoleKind,
    AgentRoleRef,
    MemoryScopePolicy,
    ReflectionPolicy,
    ToolACL,
)
from app.cognitive.protocols.tenant_scope import TenantScope


# ---------------------------------------------------------------------------
# Verification-required marker constants (Operating Principle 11).
# ---------------------------------------------------------------------------


VERIFICATION_REQUIRED_METADATA_KEY: str = "verification_required"
"""Canonical key in :attr:`AgentRoleDefinition.metadata` indicating
the role must route claim-producing outputs through the Phase 6.8
verification path (real-time search or verified knowledge-base).

The marker is **set** on the 4 seed roles in
:data:`ROLES_REQUIRING_VERIFICATION` by
:mod:`app.cognitive.agents.seed_roles` and **read** by
:meth:`DefaultAgentRoleContract.verification_required_for` +
:func:`app.cognitive.agents.verification.role_requires_verification`.

The consequence of a set marker is the ADR 0014 claim gate at the
reason step, which emits
:data:`app.admin.safety_controls.audit_kinds.COGNITIVE_CLAIM_UNVERIFIED_BLOCKED`
and populates ``fail_closed_marker.trigger=
"claim_unverified_pending_6_8"`` when a claim is neither
search-backed, knowledge-base-backed, nor explicitly flagged."""


ROLES_REQUIRING_VERIFICATION: tuple[AgentRoleKind, ...] = (
    AgentRoleKind.RESEARCHER,
    AgentRoleKind.CURATOR,
    AgentRoleKind.APPROVER,
    AgentRoleKind.SAFETY_REVIEWER,
)
"""The 4 seed roles that carry ``verification_required=True`` in
their :attr:`AgentRoleDefinition.metadata` blob after lazy
auto-seed (filled by :func:`seed_roles.build_canonical_seed_roles`).

Selection rationale (per ADR 0013 + ADR 0014):

* **RESEARCHER** — produces claims; verification gate prevents
  hallucinated facts from polluting downstream consumers.
* **CURATOR** — selects / ranks / summarizes source material;
  verification gate prevents silent misrepresentation.
* **APPROVER** — authorizes destructive operations; verification
  gate ensures the approval rationale references verifiable state.
* **SAFETY_REVIEWER** — reviews safety-tagged actions; verification
  gate ensures the review references verifiable policy + evidence.

The other 7 canonical role kinds (PLANNER / PROPOSER / REVIEWER /
TESTER / DEBUGGER / REFACTORER / UNDERSTANDER) do **not** carry the
marker — their outputs are either structurally verifiable
(test results, refactor diffs) or non-claim-producing
(plans, structural reviews)."""


# ---------------------------------------------------------------------------
# Read-through helper.
# ---------------------------------------------------------------------------


def load_role_definition_for_contract(
    role_ref: AgentRoleRef,
    scope: TenantScope,
) -> AgentRoleDefinition | None:
    """Tenant-scoped read-through for :class:`DefaultAgentRoleContract`.

    Returns ``None`` when ``cognitive_roles_enabled`` is off for the
    tenant OR when the role row is absent. Otherwise returns the
    full :class:`AgentRoleDefinition`; callers extract the
    sub-shape they need (tool_acl / memory_scope / reflection_policy).

    Future Phase 6.7 may layer a ``role_policy_override`` read on top
    of this helper without altering caller signatures — the read-
    through pattern accommodates per-tenant policy deviations
    transparently.
    """
    from app.cognitive.agents.reader import get_role_in_session
    from app.cognitive.feature_flags import is_flag_enabled
    from app.db.database import SessionLocal

    if not is_flag_enabled(scope.tenant_id, "cognitive_roles_enabled"):
        return None
    with SessionLocal() as db:
        return get_role_in_session(db, scope=scope, role_ref=role_ref)


# ---------------------------------------------------------------------------
# Production AgentRoleContract impl.
# ---------------------------------------------------------------------------


class DefaultAgentRoleContract:
    """Phase 6.6.2 ★ — production :class:`AgentRoleContract`.

    Three read-through methods over the Phase 6.5 catalog. No DB
    writes; no LLM calls; no new persistence. Dormant-by-flag —
    ``cognitive_roles_enabled=False`` short-circuits to ``None``
    before any session is opened.

    The class previously lived in :mod:`app.cognitive.agents.protocols`
    as a ``NotImplementedYet`` stub. Phase 6.6.2 migrates it here and
    fills the bodies. ``protocols.py`` re-exports the symbol for
    backwards-compatible import paths.

    See :doc:`adr/0013-agent-permission-engine` +
    :doc:`adr/0014-strict-accuracy-fail-closed-protocol` +
    :doc:`architecture/COGNITIVE_DOCTRINE` §17 (Operating Principle 11).
    """

    def tool_acl_for(self, role_ref: AgentRoleRef, scope: TenantScope) -> ToolACL | None:
        """Read-through to :attr:`AgentRoleDefinition.tool_acl`.

        Returns ``None`` when the role substrate is dormant (flag off)
        or the role row is absent for the tenant. Otherwise returns
        the role's :class:`ToolACL`.

        Phase 6.6.4 act-step ACL enforcement uses this method to gate
        every tool call structurally; absent ACL → tool call blocked
        with ``fail_closed_marker``.
        """
        definition = load_role_definition_for_contract(role_ref, scope)
        return None if definition is None else definition.tool_acl

    def memory_scope_for(
        self, role_ref: AgentRoleRef, scope: TenantScope
    ) -> MemoryScopePolicy | None:
        """Read-through to :attr:`AgentRoleDefinition.memory_scope`.

        Returns ``None`` when the role substrate is dormant (flag off)
        or the role row is absent for the tenant. Otherwise returns
        the role's :class:`MemoryScopePolicy`.

        Phase 6.7 approval workflow + Phase 7.M memory inspector
        consume this to scope per-role recall + write boundaries.
        """
        definition = load_role_definition_for_contract(role_ref, scope)
        return None if definition is None else definition.memory_scope

    def reflection_policy_for(
        self, role_ref: AgentRoleRef, scope: TenantScope
    ) -> ReflectionPolicy | None:
        """Read-through to :attr:`AgentRoleDefinition.reflection_policy`.

        Returns ``None`` when the role substrate is dormant (flag off)
        or the role row is absent for the tenant. Otherwise returns
        the role's :class:`ReflectionPolicy`.

        Phase 6.4 cognitive loop's reflect-step gates reflection-row
        writes on this policy's :class:`ReflectionFrequency`.
        """
        definition = load_role_definition_for_contract(role_ref, scope)
        return None if definition is None else definition.reflection_policy

    def verification_required_for(self, role_ref: AgentRoleRef, scope: TenantScope) -> bool | None:
        """Read-through to the ADR 0014 ``verification_required`` marker.

        Returns ``None`` when the role substrate is dormant (flag off)
        or the role row is absent — the same tri-state the other three
        read-throughs use, so a caller can distinguish *"no marker"*
        (``False``) from *"no role to ask about"* (``None``). Collapsing
        those two into ``False`` would make a dormant substrate
        indistinguishable from a role that opted out, and ADR 0014
        ``:39-44`` allows dormancy only via ``cognitive_roles_enabled``
        — never via a role-shaped opt-out.

        This is the read half of ADR 0014 component 3. It closes a gap
        that existed from Phase 6.6 until now: the marker was written
        by :mod:`app.cognitive.agents.seed_roles` and read by nothing,
        so an *"Accepted, operator-locked, non-negotiable"* doctrine
        had no consumer.
        """
        definition = load_role_definition_for_contract(role_ref, scope)
        if definition is None:
            return None
        from app.cognitive.agents.verification import (
            role_requires_verification,
        )

        return role_requires_verification(definition.metadata)


__all__ = [
    "DefaultAgentRoleContract",
    "ROLES_REQUIRING_VERIFICATION",
    "VERIFICATION_REQUIRED_METADATA_KEY",
    "load_role_definition_for_contract",
]
