"""Phase 6.5.2 — 11 canonical AgentRoleDefinition constants.

Lazy auto-seeded on first :meth:`RoleRegistry.list_roles` call per
tenant when the tenant has zero rows + ``cognitive_roles_enabled``
is on. v1 defaults — tenants may override individual roles later
via the Phase 7.M admin surface.

**Behavioural-pattern discipline:** every role description uses
behavioural action verbs ("reads", "drafts", "critiques", "runs",
"reproduces") — never anthropomorphic / emotional framing. The
anti-emotion AST guard (6.3.3) covers this file via the
identifier-scan; description STRINGS are not scanned.
"""
from __future__ import annotations

from app.cognitive.agents.contract import (
    VERIFICATION_REQUIRED_METADATA_KEY,
)
from app.cognitive.agents.models import (
    AgentRoleDefinition,
    AgentRoleKind,
    MemoryScopePolicy,
    ReflectionFrequency,
    ReflectionPolicy,
    ToolACL,
)


# ---------------------------------------------------------------------------
# Helper constructors.
# ---------------------------------------------------------------------------


def _role(
    *,
    tenant_id: str,
    kind: AgentRoleKind,
    name: str,
    description: str,
    allowed_tools: tuple[str, ...] = (),
    sandbox_required: bool = True,
    network_egress_allowed: bool = False,
    recall_kinds: tuple[str, ...] = (),
    recall_limit: int = 10,
    write_kinds: tuple[str, ...] = (),
    cross_user: bool = False,
    reflection_frequency: ReflectionFrequency = ReflectionFrequency.ON_FAILURE_ONLY,
    verification_required: bool = False,
) -> AgentRoleDefinition:
    # Phase 6.6.2 ★ — only attach the verification-required marker
    # when explicitly opted-in (per ADR 0014 + ROLES_REQUIRING_VERIFICATION
    # in app.cognitive.agents.contract). Leaving the dict empty for the
    # other 7 canonical roles keeps the metadata blob clean and the AST
    # anti-emotion guard surface narrow.
    metadata: dict[str, object] = {}
    if verification_required:
        metadata[VERIFICATION_REQUIRED_METADATA_KEY] = True
    return AgentRoleDefinition(
        role_id=f"role_{kind.value}_default",
        tenant_id=tenant_id,
        kind=kind,
        name=name,
        description=description,
        tool_acl=ToolACL(
            allowed_tools=allowed_tools,
            sandbox_required=sandbox_required,
            network_egress_allowed=network_egress_allowed,
        ),
        memory_scope=MemoryScopePolicy(
            recall_kinds=recall_kinds,
            recall_limit=recall_limit,
            write_kinds=write_kinds,
            cross_user=cross_user,
        ),
        reflection_policy=ReflectionPolicy(frequency=reflection_frequency),
        metadata=metadata,
    )


def build_canonical_seed_roles(tenant_id: str) -> tuple[AgentRoleDefinition, ...]:
    """Return the 11 canonical role definitions for the given tenant.

    Called by ``ensure_canonical_seed_in_session`` on first
    :meth:`list_roles` when the tenant has zero rows.
    """
    return (
        _role(
            tenant_id=tenant_id,
            kind=AgentRoleKind.UNDERSTANDER,
            name="Understander",
            description=(
                "Read-only context builder. Walks code + memory + timeline "
                "to assemble the contextual payload that downstream roles "
                "consume."
            ),
            allowed_tools=(
                "memory.recall",
                "timeline.query_events",
                "code_inspector",
            ),
            recall_kinds=("episodic", "semantic", "procedural"),
            recall_limit=20,
            reflection_frequency=ReflectionFrequency.ON_FAILURE_ONLY,
        ),
        _role(
            tenant_id=tenant_id,
            kind=AgentRoleKind.PROPOSER,
            name="Proposer",
            description=(
                "Drafts code-edit diffs against the contextual payload. "
                "Diffs run through Reviewer + Tester before any "
                "filesystem mutation."
            ),
            allowed_tools=(
                "memory.recall",
                "memory.remember",
                "code_edit_proposer",
            ),
            recall_kinds=("episodic", "semantic", "procedural"),
            write_kinds=("episodic", "reflective"),
            reflection_frequency=ReflectionFrequency.ON_APPROVAL_TRANSITION,
        ),
        _role(
            tenant_id=tenant_id,
            kind=AgentRoleKind.REVIEWER,
            name="Reviewer",
            description=(
                "Critiques Proposer's diffs against constraints + intent. "
                "Surfaces concerns; never mutates the diff itself."
            ),
            allowed_tools=("memory.recall", "code_review"),
            recall_kinds=("episodic", "reflective"),
            reflection_frequency=ReflectionFrequency.EVERY_ACTION,
        ),
        _role(
            tenant_id=tenant_id,
            kind=AgentRoleKind.TESTER,
            name="Tester",
            description=(
                "Runs builds + tests against proposed diffs in a sandbox. "
                "Reports outcomes; never accepts the diff."
            ),
            allowed_tools=("memory.recall", "test_runner", "build_runner"),
            recall_kinds=("episodic", "procedural"),
            reflection_frequency=ReflectionFrequency.ON_FAILURE_ONLY,
        ),
        _role(
            tenant_id=tenant_id,
            kind=AgentRoleKind.DEBUGGER,
            name="Debugger",
            description=(
                "Reproduces + diagnoses reported issues. Reads memory + "
                "timeline to identify regression causes."
            ),
            allowed_tools=(
                "memory.recall",
                "timeline.query_events",
                "code_inspector",
                "test_runner",
            ),
            recall_kinds=("episodic", "procedural", "reflective"),
            recall_limit=30,
            reflection_frequency=ReflectionFrequency.ON_FAILURE_ONLY,
        ),
        _role(
            tenant_id=tenant_id,
            kind=AgentRoleKind.REFACTORER,
            name="Refactorer",
            description=(
                "Targets refactor-class actions. Similar tool surface to "
                "Proposer but specialised for structural change."
            ),
            allowed_tools=(
                "memory.recall",
                "memory.remember",
                "code_edit_proposer",
            ),
            recall_kinds=("episodic", "semantic", "procedural"),
            write_kinds=("episodic", "reflective"),
            reflection_frequency=ReflectionFrequency.ON_APPROVAL_TRANSITION,
        ),
        _role(
            tenant_id=tenant_id,
            kind=AgentRoleKind.PLANNER,
            name="Planner",
            description=(
                "Decomposes complex goals into multi-step plans. Reads "
                "broadly; no tool writes."
            ),
            allowed_tools=("memory.recall", "timeline.query_events"),
            recall_kinds=("episodic", "semantic", "procedural", "reflective"),
            recall_limit=30,
            reflection_frequency=ReflectionFrequency.ON_APPROVAL_TRANSITION,
        ),
        _role(
            tenant_id=tenant_id,
            kind=AgentRoleKind.RESEARCHER,
            name="Researcher",
            description=(
                "Read-only research role. Web search + doc retrieval; "
                "feeds Curator for long-term retention."
            ),
            allowed_tools=("memory.recall", "web_search"),
            network_egress_allowed=True,
            recall_kinds=("episodic", "semantic"),
            reflection_frequency=ReflectionFrequency.NEVER,
            verification_required=True,
        ),
        _role(
            tenant_id=tenant_id,
            kind=AgentRoleKind.CURATOR,
            name="Curator",
            description=(
                "Long-term memory caretaker. Pins high-signal rows + "
                "compacts low-signal episodic noise."
            ),
            allowed_tools=(
                "memory.recall",
                "memory.remember",
                "memory.pin",
                "memory.forget",
            ),
            recall_kinds=("episodic", "semantic", "reflective"),
            write_kinds=("semantic", "reflective"),
            reflection_frequency=ReflectionFrequency.ON_APPROVAL_TRANSITION,
            verification_required=True,
        ),
        _role(
            tenant_id=tenant_id,
            kind=AgentRoleKind.APPROVER,
            name="Approver",
            description=(
                "Gates risky / irreversible actions. Reads everything; "
                "has no tool access of its own."
            ),
            allowed_tools=("memory.recall", "timeline.query_events"),
            recall_kinds=("episodic", "semantic", "procedural", "reflective"),
            recall_limit=50,
            cross_user=True,
            reflection_frequency=ReflectionFrequency.EVERY_ACTION,
            verification_required=True,
        ),
        _role(
            tenant_id=tenant_id,
            kind=AgentRoleKind.SAFETY_REVIEWER,
            name="Safety Reviewer",
            description=(
                "Pre-emptively checks proposed actions against safety + "
                "constraint envelopes. Surfaces hard-block violations."
            ),
            allowed_tools=("memory.recall", "timeline.query_events"),
            recall_kinds=("episodic", "reflective"),
            recall_limit=30,
            cross_user=True,
            reflection_frequency=ReflectionFrequency.EVERY_ACTION,
            verification_required=True,
        ),
    )


CANONICAL_ROLE_COUNT: int = 11
"""Sanity constant — must match ``len(build_canonical_seed_roles(t))``."""


__all__ = [
    "CANONICAL_ROLE_COUNT",
    "build_canonical_seed_roles",
]
