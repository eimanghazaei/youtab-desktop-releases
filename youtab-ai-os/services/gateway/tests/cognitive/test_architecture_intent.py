"""Tests for ``app.cognitive.architecture_intent`` — Amendment §E."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.cognitive.architecture_intent import (
    ArchitectureBoundary,
    ArchitectureIntent,
    ArchitectureIntentReader,
    ArchitectureIntentRef,
    ArchitectureIntentWriter,
    DefaultArchitectureIntentReader,
    DefaultArchitectureIntentWriter,
    DefaultIntentEnforcer,
    IntentEnforcer,
    IntentKind,
    IntentViolation,
    IntentViolationSeverity,
    PlanRef,
)
from app.cognitive.code import CodeArtifactRef
from app.cognitive.contracts_test_helpers import (
    assert_protocol_conforms,
    phase_pointer_raises,
    scope_for_tenant,
)
from app.cognitive.semantic_build_graph import SemanticChangeRef


SCOPE = scope_for_tenant("tenant_a")


def _ref() -> CodeArtifactRef:
    return CodeArtifactRef(granularity="module", project_id="p_1")


def _change() -> SemanticChangeRef:
    return SemanticChangeRef(change_id="c_1", tenant_id="tenant_a")


def _intent_ref() -> ArchitectureIntentRef:
    return ArchitectureIntentRef(intent_id="i_1", tenant_id="tenant_a")


# ---------------------------------------------------------------------------
# Protocol conformance — 3 defaults.
# ---------------------------------------------------------------------------


def test_reader_conforms():
    assert_protocol_conforms(DefaultArchitectureIntentReader(), ArchitectureIntentReader)


def test_writer_conforms():
    assert_protocol_conforms(DefaultArchitectureIntentWriter(), ArchitectureIntentWriter)


def test_enforcer_conforms():
    assert_protocol_conforms(DefaultIntentEnforcer(), IntentEnforcer)


# ---------------------------------------------------------------------------
# Phase-pointer raises.
# ---------------------------------------------------------------------------


def test_reader_phase_pointers():
    r = DefaultArchitectureIntentReader()
    phase_pointer_raises(lambda: r.intent_for(_ref(), SCOPE), phase="7.6")
    phase_pointer_raises(lambda: r.applicable_constraints(_ref(), SCOPE), phase="7.6")
    phase_pointer_raises(lambda: r.boundary_at(_ref(), SCOPE), phase="7.6")
    phase_pointer_raises(lambda: r.all_intents_for_project("p_1", SCOPE), phase="7.6")


def test_writer_phase_pointers():
    w = DefaultArchitectureIntentWriter()
    intent = ArchitectureIntent(
        intent_id="i_1",
        tenant_id="tenant_a",
        kind="sovereign_safe_boundary",
        artifact_scope=(_ref(),),
        rationale="must preserve local-runtime fallback",
        declared_by="operator_eiman",
    )
    boundary = ArchitectureBoundary(
        boundary_id="b_1",
        tenant_id="tenant_a",
        name="sovereign core",
        artifact_scopes=(_ref(),),
        rationale="core must stay sovereign",
    )
    phase_pointer_raises(lambda: w.declare_intent(intent, SCOPE), phase="7.6")
    phase_pointer_raises(lambda: w.declare_boundary(boundary, SCOPE), phase="7.6")
    phase_pointer_raises(
        lambda: w.revoke_intent(_intent_ref(), "obsolete", SCOPE),
        phase="7.6",
    )


def test_enforcer_phase_pointers_are_6_7():
    """IntentEnforcer wires with the approval workflow (Phase 6.7),
    not the general 7.6 wiring phase."""
    e = DefaultIntentEnforcer()
    phase_pointer_raises(
        lambda: e.proposed_change_violates_intent(_change(), SCOPE),
        phase="6.7",
    )
    plan = PlanRef(plan_id="plan_1", tenant_id="tenant_a")
    phase_pointer_raises(lambda: e.proposed_plan_violates_intent(plan, SCOPE), phase="6.7")


# ---------------------------------------------------------------------------
# Anti-shrink — load-bearing surface.
# ---------------------------------------------------------------------------


def test_load_bearing_methods_present_on_enforcer():
    """Amendment §E: ``proposed_change_violates_intent`` +
    ``proposed_plan_violates_intent`` cannot be removed."""
    assert hasattr(IntentEnforcer, "proposed_change_violates_intent")
    assert hasattr(IntentEnforcer, "proposed_plan_violates_intent")


def test_intent_violation_carries_severity():
    """Amendment §E anti-shrink: violation_severity field is load-
    bearing — 3-tier gradation drives the approval workflow."""
    violation = IntentViolation(
        intent_ref=_intent_ref(),
        violation_severity="hard_block",
        change_evidence="introduces new openai-only dependency",
    )
    assert violation.violation_severity == "hard_block"


# ---------------------------------------------------------------------------
# Day-one shapes — 13 IntentKind, 3 IntentViolationSeverity.
# ---------------------------------------------------------------------------


EXPECTED_INTENT_KINDS: tuple[str, ...] = (
    "sovereign_safe_boundary",
    "air_gap_compatible",
    "deterministic_only_path",
    "compliance_critical_subsystem",
    "latency_priority_component",
    "tenant_isolation_sensitive",
    "offline_first_runtime",
    "safety_critical",
    "audit_required",
    "no_external_egress",
    "immutable_after_release",
    "requires_dual_control",
    "financially_consequential",
)


def test_intent_kind_enumeration():
    """All 13 IntentKind values accepted on ArchitectureIntent.kind."""
    for kind in EXPECTED_INTENT_KINDS:
        intent = ArchitectureIntent(
            intent_id=f"i_{kind}",
            tenant_id="tenant_a",
            kind=kind,
            rationale="test fixture",
            declared_by="test",
        )
        assert intent.kind == kind
    assert len(EXPECTED_INTENT_KINDS) == 13


def test_three_severity_tiers():
    for sev in ("warning", "error", "hard_block"):
        violation = IntentViolation(
            intent_ref=_intent_ref(),
            violation_severity=sev,
            change_evidence="test",
        )
        assert violation.violation_severity == sev


# ---------------------------------------------------------------------------
# Boundary anti-shrink — every field present.
# ---------------------------------------------------------------------------


def test_boundary_required_fields():
    """Amendment §E anti-shrink: every field of ArchitectureBoundary
    is required surface."""
    boundary = ArchitectureBoundary(
        boundary_id="b_1",
        tenant_id="tenant_a",
        name="sovereign core",
        artifact_scopes=(_ref(),),
        allowed_crossings=("app.shared.*",),
        denied_crossings=("app.experimental.*",),
        rationale="core must stay sovereign",
    )
    # Sanity-check the positive construction round-tripped the values.
    assert boundary.boundary_id == "b_1"
    assert boundary.rationale == "core must stay sovereign"
    assert "app.shared.*" in boundary.allowed_crossings
    assert "app.experimental.*" in boundary.denied_crossings

    for field in (
        "boundary_id",
        "tenant_id",
        "name",
        "artifact_scopes",
        "allowed_crossings",
        "denied_crossings",
        "rationale",
    ):
        assert (
            field in ArchitectureBoundary.model_fields
        ), f"ArchitectureBoundary missing required field {field!r}"
    # Sanity: the shape rejects missing rationale.
    with pytest.raises(Exception):
        ArchitectureBoundary(
            boundary_id="b_2",
            tenant_id="tenant_a",
            name="incomplete",
        )


def test_intent_supersedes_chain():
    """Intent evolution — superseded intents link the chain so future
    phases can reason about intent history."""
    original = ArchitectureIntentRef(intent_id="i_1", tenant_id="tenant_a")
    new = ArchitectureIntent(
        intent_id="i_2",
        tenant_id="tenant_a",
        kind="sovereign_safe_boundary",
        rationale="replaces i_1 with tighter scope",
        declared_by="operator_eiman",
        supersedes=original,
    )
    assert new.supersedes.intent_id == "i_1"
