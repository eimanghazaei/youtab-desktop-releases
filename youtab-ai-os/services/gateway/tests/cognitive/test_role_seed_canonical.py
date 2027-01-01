"""Phase 6.5.2 — canonical seed role tests."""

from __future__ import annotations

from app.cognitive.agents.models import AgentRoleKind, ReflectionFrequency
from app.cognitive.agents.seed_roles import (
    CANONICAL_ROLE_COUNT,
    build_canonical_seed_roles,
)


def test_canonical_role_count_is_11() -> None:
    assert CANONICAL_ROLE_COUNT == 11


def test_build_returns_11_definitions() -> None:
    seeds = build_canonical_seed_roles("t-a")
    assert len(seeds) == 11


def test_each_role_kind_represented() -> None:
    seeds = build_canonical_seed_roles("t-a")
    seen_kinds = {s.kind for s in seeds}
    expected_kinds = set(AgentRoleKind)
    assert seen_kinds == expected_kinds


def test_role_ids_follow_naming_convention() -> None:
    seeds = build_canonical_seed_roles("t-a")
    for s in seeds:
        assert s.role_id == f"role_{s.kind.value}_default"


def test_all_seeds_carry_passed_tenant_id() -> None:
    seeds = build_canonical_seed_roles("custom-tenant")
    for s in seeds:
        assert s.tenant_id == "custom-tenant"


def test_proposer_has_code_edit_proposer_tool() -> None:
    seeds = build_canonical_seed_roles("t-a")
    proposer = next(s for s in seeds if s.kind == AgentRoleKind.PROPOSER)
    assert "code_edit_proposer" in proposer.tool_acl.allowed_tools
    assert proposer.tool_acl.sandbox_required is True


def test_researcher_has_network_egress() -> None:
    seeds = build_canonical_seed_roles("t-a")
    researcher = next(s for s in seeds if s.kind == AgentRoleKind.RESEARCHER)
    assert researcher.tool_acl.network_egress_allowed is True


def test_approver_has_cross_user_recall() -> None:
    seeds = build_canonical_seed_roles("t-a")
    approver = next(s for s in seeds if s.kind == AgentRoleKind.APPROVER)
    assert approver.memory_scope.cross_user is True


def test_reviewer_reflects_every_action() -> None:
    seeds = build_canonical_seed_roles("t-a")
    reviewer = next(s for s in seeds if s.kind == AgentRoleKind.REVIEWER)
    assert reviewer.reflection_policy.frequency == ReflectionFrequency.EVERY_ACTION


def test_safety_reviewer_reflects_every_action() -> None:
    seeds = build_canonical_seed_roles("t-a")
    safety = next(s for s in seeds if s.kind == AgentRoleKind.SAFETY_REVIEWER)
    assert safety.reflection_policy.frequency == ReflectionFrequency.EVERY_ACTION
