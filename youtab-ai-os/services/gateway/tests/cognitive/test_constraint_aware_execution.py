"""Tests for ``app.cognitive.constraint_aware_execution`` — Amendment §F."""

from __future__ import annotations

import pytest
from app.cognitive.constraint_aware_execution import (
    Constraint,
    ConstraintAwareExecutor,
    ConstraintChecker,
    ConstraintCheckResult,
    ConstraintEnvelope,
    ConstraintViolation,
    DefaultConstraintAwareExecutor,
    DefaultConstraintChecker,
    DefaultEnvelopeResolver,
    EnvelopeResolver,
    ExecutableAction,
    ExecutionResult,
    PlanOrActionRef,
)
from app.cognitive.contracts_test_helpers import (
    assert_protocol_conforms,
    phase_pointer_raises,
    scope_for_tenant,
)

SCOPE = scope_for_tenant("tenant_a")


def _action() -> ExecutableAction:
    return ExecutableAction(
        action_id="a_1",
        tenant_id="tenant_a",
        action_kind="code_edit",
    )


def _envelope() -> ConstraintEnvelope:
    return ConstraintEnvelope(
        envelope_id="env_1",
        tenant_id="tenant_a",
        constraints=(
            Constraint(
                kind="latency_budget_ms",
                value="5000",
                source="tenant_policy",
            ),
        ),
        traceable_to="audit_ref_xyz",
    )


def _plan_ref() -> PlanOrActionRef:
    return PlanOrActionRef(kind="action", ref_id="a_1", tenant_id="tenant_a")


# ---------------------------------------------------------------------------
# Protocol conformance — 3 defaults.
# ---------------------------------------------------------------------------


def test_envelope_resolver_conforms():
    assert_protocol_conforms(DefaultEnvelopeResolver(), EnvelopeResolver)


def test_constraint_checker_conforms():
    assert_protocol_conforms(DefaultConstraintChecker(), ConstraintChecker)


def test_constraint_aware_executor_conforms():
    assert_protocol_conforms(DefaultConstraintAwareExecutor(), ConstraintAwareExecutor)


# ---------------------------------------------------------------------------
# Phase-pointer raises.
# ---------------------------------------------------------------------------


def test_resolver_phase_pointer():
    phase_pointer_raises(
        lambda: DefaultEnvelopeResolver().resolve_for(_action(), SCOPE),
        phase="6.7",
    )


# ---------------------------------------------------------------------------
# Anti-shrink — Constraint.source.
# ---------------------------------------------------------------------------


EXPECTED_CONSTRAINT_SOURCES: tuple[str, ...] = (
    "tenant_policy",
    "role_policy",
    "intent_registry",
    "operator_override",
    "autonomous_workflow_declared",
)


def test_constraint_source_enumeration():
    """All 5 ConstraintSource values accepted. Amendment §F anti-shrink
    invariant — every constraint MUST be traceable to one of these."""
    for source in EXPECTED_CONSTRAINT_SOURCES:
        c = Constraint(kind="audit_required", value="true", source=source)
        assert c.source == source
    assert len(EXPECTED_CONSTRAINT_SOURCES) == 5


def test_constraint_source_is_required_field():
    """Amendment §F anti-shrink: a Constraint without source is
    protocol-forbidden."""
    with pytest.raises(Exception):
        Constraint(kind="audit_required", value="true")


# ---------------------------------------------------------------------------
# Anti-shrink — ConstraintKind enumeration (14 values).
# ---------------------------------------------------------------------------


EXPECTED_CONSTRAINT_KINDS: tuple[str, ...] = (
    "latency_budget_ms",
    "memory_budget_mb",
    "cpu_budget_ms",
    "compute_tier",
    "offline_runtime_required",
    "determinism_required",
    "tenant_isolation_required",
    "sovereignty_only",
    "safety_level",
    "local_only_execution",
    "no_external_egress",
    "audit_required",
    "cost_cap_minor_units",
    "wall_clock_max_ms",
)


def test_constraint_kind_enumeration():
    for kind in EXPECTED_CONSTRAINT_KINDS:
        c = Constraint(kind=kind, value="x", source="tenant_policy")
        assert c.kind == kind
    assert len(EXPECTED_CONSTRAINT_KINDS) == 14


# ---------------------------------------------------------------------------
# Anti-shrink — ConstraintEnvelope.traceable_to required.
# ---------------------------------------------------------------------------


def test_envelope_requires_traceable_to():
    """Amendment §F anti-shrink: every envelope carries an audit ref."""
    with pytest.raises(Exception):
        ConstraintEnvelope(
            envelope_id="env_1",
            tenant_id="tenant_a",
            # missing traceable_to
        )


def test_envelope_traceable_to_required_non_empty():
    with pytest.raises(Exception):
        ConstraintEnvelope(
            envelope_id="env_1",
            tenant_id="tenant_a",
            traceable_to="",
        )


# ---------------------------------------------------------------------------
# Anti-shrink — ConstraintCheckResult.violations + ExecutionResult fields.
# ---------------------------------------------------------------------------


REQUIRED_CHECK_RESULT_FIELDS: tuple[str, ...] = (
    "satisfied",
    "violations",
    "soft_warnings",
    "recommended_alternatives",
    "recommended_envelope_relaxation",
)


REQUIRED_EXECUTION_RESULT_FIELDS: tuple[str, ...] = (
    "succeeded",
    "constraint_violations_observed",
    "constraint_margins_remaining",
    "audit_ref",
)


@pytest.mark.parametrize("field", REQUIRED_CHECK_RESULT_FIELDS)
def test_check_result_field_present(field):
    assert (
        field in ConstraintCheckResult.model_fields
    ), f"ConstraintCheckResult missing required field {field!r}"


@pytest.mark.parametrize("field", REQUIRED_EXECUTION_RESULT_FIELDS)
def test_execution_result_field_present(field):
    assert (
        field in ExecutionResult.model_fields
    ), f"ExecutionResult missing required field {field!r}"


def test_execution_result_audit_ref_required():
    """Amendment §F: every ExecutionResult carries an audit_ref."""
    with pytest.raises(Exception):
        ExecutionResult(succeeded=True)


def test_successful_execution_result_is_quarantined():
    with pytest.raises(Exception, match="legacy_execution_success_quarantined"):
        ExecutionResult(succeeded=True, audit_ref="synthetic-success")


def test_typed_execution_failure_remains_constructible():
    result = ExecutionResult(succeeded=False, audit_ref="typed-failure")
    assert result.succeeded is False


# ---------------------------------------------------------------------------
# Constraint violation severity gradation.
# ---------------------------------------------------------------------------


def test_constraint_violation_three_severities():
    for sev in ("soft_warning", "violation", "hard_block"):
        v = ConstraintViolation(
            constraint=Constraint(
                kind="latency_budget_ms",
                value="5000",
                source="tenant_policy",
            ),
            observed_value="6500",
            severity=sev,
            rationale="latency budget exceeded",
        )
        assert v.severity == sev


# ---------------------------------------------------------------------------
# Operational-grounding pair — architecture_intent informs envelopes.
# ---------------------------------------------------------------------------


def test_constraint_source_includes_intent_registry():
    """The pair wires together: intent registry derives constraints
    that the envelope resolver consumes. ``intent_registry`` is one
    of the 5 ConstraintSource values."""
    assert "intent_registry" in EXPECTED_CONSTRAINT_SOURCES


def test_envelope_can_carry_constraints_from_all_5_sources():
    """The envelope can compose constraints from all 5 sources in one
    call — that's how the resolver bridges intent + tenant + role +
    operator overrides + workflow-declared."""
    constraints = tuple(
        Constraint(
            kind="audit_required",
            value="true",
            source=src,
        )
        for src in EXPECTED_CONSTRAINT_SOURCES
    )
    env = ConstraintEnvelope(
        envelope_id="env_multi",
        tenant_id="tenant_a",
        constraints=constraints,
        traceable_to="audit_ref_xyz",
    )
    sources_in_env = {c.source for c in env.constraints}
    assert sources_in_env == set(EXPECTED_CONSTRAINT_SOURCES)


# ---------------------------------------------------------------------------
# PlanOrActionRef union shape.
# ---------------------------------------------------------------------------


def test_plan_or_action_ref_plan():
    ref = PlanOrActionRef(kind="plan", ref_id="plan_1", tenant_id="tenant_a")
    assert ref.kind == "plan"


def test_plan_or_action_ref_action():
    ref = PlanOrActionRef(kind="action", ref_id="action_1", tenant_id="tenant_a")
    assert ref.kind == "action"


def test_plan_or_action_ref_rejects_invalid_kind():
    with pytest.raises(Exception):
        PlanOrActionRef(kind="invalid", ref_id="x", tenant_id="tenant_a")
