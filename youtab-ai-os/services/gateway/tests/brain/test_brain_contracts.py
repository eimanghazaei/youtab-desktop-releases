"""Contract invariants for the Brain boundary (ADR-0038 §2, §4).

These are the statements the rest of the program is allowed to rely on. Each
one is a property a future change could plausibly break by accident, which is
why it is a test rather than a docstring.
"""

from __future__ import annotations

import pytest
from app.brain.contracts import (
    BRAIN_NAME,
    BrainContext,
    BrainIdentity,
    BrainOutcome,
    BrainResult,
    DegradationReason,
    FailureKind,
    MemoryNamespace,
    Principal,
)
from app.brain.engine_gateway import context_is_engine_agnostic
from pydantic import ValidationError


def _principal(**overrides) -> Principal:
    base = {"tenant_id": "t1", "user_id": "u1", "surface": "chat"}
    base.update(overrides)
    return Principal(**base)


# ---------------------------------------------------------------------------
# Identity.
# ---------------------------------------------------------------------------


def test_identity_is_simorgh():
    assert BrainIdentity().brain_name == BRAIN_NAME == "Simorgh"


@pytest.mark.parametrize("field", ["bound_to_engine", "bound_to_tier"])
def test_identity_cannot_be_bound_to_an_engine_or_tier(field):
    """The invariant that lets an Engine be replaced without touching identity.

    Enforced by the type, so a future author who tries to "just record which
    engine answered" on the identity gets a validation error at the boundary
    instead of a silent coupling.
    """

    with pytest.raises(ValidationError):
        BrainIdentity(**{field: "ollama"})


# ---------------------------------------------------------------------------
# Memory namespace.
# ---------------------------------------------------------------------------


def test_namespace_is_derived_only_from_the_principal():
    ns = MemoryNamespace.for_principal(_principal())
    assert ns.key == "t1/u1/chat"


def test_namespace_ignores_which_engine_answered():
    """Two turns, same user, different engines → identical namespace.

    There is no engine parameter to vary, which is the point: the assertion
    documents that the constructor's shape *is* the guarantee.
    """

    first = MemoryNamespace.for_principal(_principal())
    second = MemoryNamespace.for_principal(_principal())
    assert first == second


def test_namespace_separates_tenants_and_users():
    a = MemoryNamespace.for_principal(_principal())
    b = MemoryNamespace.for_principal(_principal(tenant_id="t2"))
    c = MemoryNamespace.for_principal(_principal(user_id="u2"))
    assert a != b and a != c and b != c


# ---------------------------------------------------------------------------
# Context.
# ---------------------------------------------------------------------------


def test_context_carries_no_engine():
    context = BrainContext(namespace=MemoryNamespace.for_principal(_principal()))
    assert context_is_engine_agnostic(context)


def test_context_rejects_a_blank_directive():
    """A blank directive is a bug that would silently spend context budget."""

    with pytest.raises(ValidationError):
        BrainContext(
            namespace=MemoryNamespace.for_principal(_principal()),
            directives=("   ",),
        )


# ---------------------------------------------------------------------------
# Outcome discipline — the anti-silent-degradation rules.
# ---------------------------------------------------------------------------


def test_degraded_result_must_name_a_reason():
    with pytest.raises(ValidationError):
        BrainResult(brain_run_id="r1", outcome=BrainOutcome.DEGRADED)


@pytest.mark.parametrize("outcome", [BrainOutcome.FAILED, BrainOutcome.REFUSED])
def test_unsuccessful_result_must_carry_a_failure_kind(outcome):
    with pytest.raises(ValidationError):
        BrainResult(brain_run_id="r1", outcome=outcome)


def test_completed_result_cannot_smuggle_a_degradation():
    """The exact shape of silent degradation, refused at the boundary.

    A turn that lost its memory write and still reported COMPLETED is the
    failure ADR-0038 §5 names. The validator makes it unrepresentable rather
    than relying on every call site to remember.
    """

    with pytest.raises(ValidationError):
        BrainResult(
            brain_run_id="r1",
            outcome=BrainOutcome.COMPLETED,
            degradations=(DegradationReason.MEMORY_WRITE_UNAVAILABLE,),
        )


def test_a_well_formed_failure_is_accepted():
    result = BrainResult(
        brain_run_id="r1",
        outcome=BrainOutcome.FAILED,
        failure_kind=FailureKind.ENGINE_UNREACHABLE,
        failure_detail="transport_error",
    )
    assert result.outcome is BrainOutcome.FAILED
    assert not result.outcome.is_terminal_success


def test_outcome_enum_is_closed():
    """A fifth outcome is a contract change, not an implementation detail."""

    assert {o.value for o in BrainOutcome} == {
        "completed",
        "degraded",
        "failed",
        "refused",
    }
