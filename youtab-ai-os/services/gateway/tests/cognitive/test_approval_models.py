"""Phase 6.7.1 substrate smoke tests.

Covers the substrate-level invariants:

* Migration 0028 / ApprovalDecision enum / test-set three-way lockstep.
* ApprovalCheckpointView minimal shape (substrate skeleton).
* ConstraintEnvelope.approval_timeout_hours additive field
  (backwards-compat + bounds).
* limits.py + audit_kinds.py new constants importable.
* Default skeletons raise NotImplementedYet.
* CrossTenantApprovalRejected importable + structured.

DEFERRED to 6.7.2:
  * Cross-tenant rejection BEHAVIOR test
    (CrossTenantApprovalRejected raised when reviewer_role.tenant_id !=
    checkpoint.tenant_id). Cannot be tested at substrate level -
    DefaultApprovalDecider raises NotImplementedYet for all calls and
    there is no schema-level tenant FK/trigger to enforce the boundary.
    The behavior assertion is required at Commit 6.7.2 alongside
    ApprovalDeciderImpl production wiring (design section 10
    verification gate item 7, marked deferred-to-6.7.2 in this commit).
"""

from __future__ import annotations

import importlib.util
import pathlib
from types import ModuleType

import pytest
from pydantic import ValidationError

from app.cognitive.constraint_aware_execution.models import ConstraintEnvelope
from app.cognitive.loop.approval_models import (
    ApprovalCheckpointView,
    ApprovalDecision,
    ApprovalOutcome,
    ApprovalSubstrateDormant,
    CrossTenantApprovalRejected,
)
from app.cognitive.loop.limits import (
    APPROVAL_TIMEOUT_HOURS_MAX,
    APPROVAL_TIMEOUT_HOURS_MIN,
    DECISION_RATIONALE_MAX_LEN,
    MAX_PENDING_APPROVALS_PER_TENANT,
)
from app.cognitive.loop.protocols import (
    DefaultApprovalDecider,
    DefaultApprovalQueueReader,
)
from app.cognitive.protocols.errors import CognitiveError, NotImplementedYet
from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_APPROVAL_AUTO_DECIDED_BY_SAFETY_REVIEWER,
    COGNITIVE_APPROVAL_EXPIRED,
    COGNITIVE_APPROVAL_GRANTED,
    COGNITIVE_APPROVAL_REJECTED,
)


def _load_migration() -> ModuleType:
    here = pathlib.Path(__file__).resolve()
    gateway_root = here.parents[2]
    migration_path = gateway_root / "alembic" / "versions" / "0028_approval_decision.py"
    assert migration_path.is_file(), f"missing migration: {migration_path}"
    spec = importlib.util.spec_from_file_location(
        "migration_0028_approval_decision",
        str(migration_path),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1 - Three-way lockstep: enum <-> migration CHECK <-> tests
# ---------------------------------------------------------------------------


_EXPECTED_DECISION_KINDS = frozenset(
    {
        "approved",
        "rejected",
        "escalated",
        "expired",
        "auto_approved_by_safety_reviewer",
    }
)


def test_approval_decision_enum_values_match_expected_set() -> None:
    enum_values = {member.value for member in ApprovalDecision}
    assert enum_values == _EXPECTED_DECISION_KINDS


def test_approval_decision_enum_matches_migration_check_constants() -> None:
    """The ApprovalDecision enum and migration 0028's
    _APPROVAL_DECISION_KINDS tuple MUST agree exactly. Drift here is
    a CHECK-constraint violation waiting to happen.
    """
    migration = _load_migration()
    migration_values = set(migration._APPROVAL_DECISION_KINDS)
    enum_values = {member.value for member in ApprovalDecision}
    assert enum_values == migration_values


def test_approval_decision_enum_has_exactly_five_members() -> None:
    assert len(ApprovalDecision) == 5


def test_migration_revision_ids() -> None:
    """Revision identifiers locked at design time. Renaming either
    breaks the dry-run gate."""
    migration = _load_migration()
    assert migration.revision == "0028_approval_decision"
    assert migration.down_revision == "0027_1_flags_user_id_type"
    # Length guard - varchar(32) on alembic_version.version_num.
    assert len(migration.revision) <= 32


# ---------------------------------------------------------------------------
# 2 - FK column type-match (anti 0027_1-repeat assertion)
# ---------------------------------------------------------------------------


def test_migration_0028_fk_column_type_matches_loop_checkpoint() -> None:
    """approval_decision.checkpoint_id MUST be sa.String(length=64)
    to match loop_checkpoint.checkpoint_id (migration 0025). This is
    the assertion that prevents an 0027_1-class type-mismatch hotfix
    from recurring on this substrate.
    """
    import sqlalchemy as sa

    migration = _load_migration()
    # Inspect the upgrade() function source to confirm the column
    # declaration is sa.String(length=64). We do this by introspection
    # rather than running the migration here because the dry-run gate
    # exercises the runtime path. This catches design-time drift.
    import inspect

    src = inspect.getsource(migration.upgrade)
    assert 'sa.Column("checkpoint_id", sa.String(length=64), nullable=False)' in src, (
        "approval_decision.checkpoint_id must be sa.String(length=64) "
        "NOT NULL to match loop_checkpoint.checkpoint_id"
    )


# ---------------------------------------------------------------------------
# 3 - ApprovalCheckpointView is a minimal skeleton (3 fields)
# ---------------------------------------------------------------------------


def test_approval_checkpoint_view_minimal_shape() -> None:
    """Per PHASE_06_7_DESIGN section 1 / section 9 + section 11 risk
    row 6, the Phase 6.7.2 locked shape carries 7 fields:
    checkpoint_id + tenant_id + iteration_id + current_step +
    captured_at (5 required) + approval_timeout_hours +
    latest_decision (2 optional with defaults).

    Test updated 2026-06-08 — previously asserted the 6.7.1-era 3-field
    skeleton (checkpoint_id + tenant_id + latest_decision only); that
    minimal shape was superseded when Phase 6.7.2 landed (see
    app/cognitive/loop/approval_models.py:89 + design doc §1).
    """
    from datetime import datetime, timezone

    captured = datetime.now(timezone.utc)
    view = ApprovalCheckpointView(
        checkpoint_id="cp_1",
        tenant_id="t_1",
        iteration_id="it_1",
        current_step="act",
        captured_at=captured,
        latest_decision=None,
    )
    assert view.checkpoint_id == "cp_1"
    assert view.tenant_id == "t_1"
    assert view.iteration_id == "it_1"
    assert view.current_step == "act"
    assert view.captured_at == captured
    assert view.approval_timeout_hours is None
    assert view.latest_decision is None

    # latest_decision accepts every enum member.
    for member in ApprovalDecision:
        view2 = ApprovalCheckpointView(
            checkpoint_id="cp_2",
            tenant_id="t_2",
            iteration_id="it_2",
            current_step="act",
            captured_at=captured,
            latest_decision=member,
        )
        assert view2.latest_decision is member

    # Frozen - mutation rejected.
    with pytest.raises(ValidationError):
        view.checkpoint_id = "cp_new"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 4 - ConstraintEnvelope.approval_timeout_hours additive field
# ---------------------------------------------------------------------------


def test_constraint_envelope_backwards_compat_without_timeout() -> None:
    """Existing callers do NOT pass approval_timeout_hours. Default
    None means no timeout. Zero breakage to Phase 6.4 plan-step +
    constraint-checker constructors."""
    env = ConstraintEnvelope(
        envelope_id="env_1",
        tenant_id="t_1",
        traceable_to="audit_ref_1",
    )
    assert env.approval_timeout_hours is None


def test_constraint_envelope_with_valid_timeout_hours() -> None:
    env = ConstraintEnvelope(
        envelope_id="env_1",
        tenant_id="t_1",
        traceable_to="audit_ref_1",
        approval_timeout_hours=24,
    )
    assert env.approval_timeout_hours == 24


def test_constraint_envelope_timeout_hours_bounds() -> None:
    # Lower bound: 1 (cannot be 0).
    with pytest.raises(ValidationError):
        ConstraintEnvelope(
            envelope_id="env_1",
            tenant_id="t_1",
            traceable_to="audit_ref_1",
            approval_timeout_hours=0,
        )

    # Upper bound: 720 (30 days). 721 rejected.
    with pytest.raises(ValidationError):
        ConstraintEnvelope(
            envelope_id="env_1",
            tenant_id="t_1",
            traceable_to="audit_ref_1",
            approval_timeout_hours=721,
        )

    # Boundary values accepted.
    ConstraintEnvelope(
        envelope_id="env_1",
        tenant_id="t_1",
        traceable_to="audit_ref_1",
        approval_timeout_hours=1,
    )
    ConstraintEnvelope(
        envelope_id="env_1",
        tenant_id="t_1",
        traceable_to="audit_ref_1",
        approval_timeout_hours=720,
    )


# ---------------------------------------------------------------------------
# 5 - limits.py + audit_kinds.py importable with expected values
# ---------------------------------------------------------------------------


def test_loop_limits_new_constants() -> None:
    assert MAX_PENDING_APPROVALS_PER_TENANT == 1000
    assert APPROVAL_TIMEOUT_HOURS_MIN == 1
    assert APPROVAL_TIMEOUT_HOURS_MAX == 720
    assert DECISION_RATIONALE_MAX_LEN == 2048


def test_audit_kinds_registered() -> None:
    """4 new audit kinds registered (NOT emitted in 6.7.1)."""
    assert COGNITIVE_APPROVAL_GRANTED == "cognitive_approval_granted"
    assert COGNITIVE_APPROVAL_REJECTED == "cognitive_approval_rejected"
    assert (
        COGNITIVE_APPROVAL_AUTO_DECIDED_BY_SAFETY_REVIEWER
        == "cognitive_approval_auto_decided_by_safety_reviewer"
    )
    assert COGNITIVE_APPROVAL_EXPIRED == "cognitive_approval_expired"


# ---------------------------------------------------------------------------
# 6 - Default skeletons raise NotImplementedYet(phase="6.7.2")
# ---------------------------------------------------------------------------


def test_default_approval_queue_reader_raises_not_implemented_yet() -> None:
    reader = DefaultApprovalQueueReader()
    with pytest.raises(NotImplementedYet) as exc:
        reader.list_pending(scope=None, role_filter=None)
    assert exc.value.phase == "6.7.2"


def test_default_approval_decider_raises_not_implemented_yet() -> None:
    decider = DefaultApprovalDecider()
    with pytest.raises(NotImplementedYet) as exc:
        decider.decide(
            checkpoint_id="cp_1",
            decision=ApprovalDecision.APPROVED,
            reviewer_role_id="role_1",
            justification="ok",
            scope=None,
        )
    assert exc.value.phase == "6.7.2"


# ---------------------------------------------------------------------------
# 7 - Exception classes importable + structured (substrate-level only)
# ---------------------------------------------------------------------------


def test_approval_substrate_dormant_inherits_cognitive_error() -> None:
    assert issubclass(ApprovalSubstrateDormant, CognitiveError)
    assert ApprovalSubstrateDormant.error_code == ("cognitive_approval_substrate_dormant")


def test_cross_tenant_approval_rejected_inherits_cognitive_error() -> None:
    """Substrate-level test ONLY: confirm the exception class is
    importable, subclasses the cognitive error base, and carries the
    structured attributes 6.7.2 callers will populate. The actual
    behavior test (decider raises when reviewer_role.tenant_id !=
    checkpoint.tenant_id) is required at Commit 6.7.2 - see module
    docstring.
    """
    assert issubclass(CrossTenantApprovalRejected, CognitiveError)
    assert CrossTenantApprovalRejected.error_code == ("cognitive_cross_tenant_approval_rejected")
    assert CrossTenantApprovalRejected.http_status == 403


def test_cross_tenant_approval_rejected_attributes() -> None:
    """The exception MUST be raisable + catchable with the three
    structural attributes 6.7.2 enforcement will populate."""
    with pytest.raises(CrossTenantApprovalRejected) as exc:
        raise CrossTenantApprovalRejected(
            checkpoint_id="cp_x",
            attempted_role_tenant_id="t_attacker",
            checkpoint_tenant_id="t_victim",
        )
    assert exc.value.checkpoint_id == "cp_x"
    assert exc.value.attempted_role_tenant_id == "t_attacker"
    assert exc.value.checkpoint_tenant_id == "t_victim"
    assert "cp_x" in str(exc.value)
    assert "t_attacker" in str(exc.value)
    assert "t_victim" in str(exc.value)


# ---------------------------------------------------------------------------
# 8 - ApprovalOutcome shape
# ---------------------------------------------------------------------------


def test_approval_outcome_minimal() -> None:
    outcome = ApprovalOutcome(decision=ApprovalDecision.APPROVED)
    assert outcome.decision is ApprovalDecision.APPROVED
    assert outcome.rationale is None
    assert outcome.decided_by_role_id is None


def test_approval_outcome_rationale_length_capped() -> None:
    long = "x" * 2049
    with pytest.raises(ValidationError):
        ApprovalOutcome(decision=ApprovalDecision.REJECTED, rationale=long)
    # Exactly at the limit is accepted (matches VARCHAR(2048)).
    ok = ApprovalOutcome(decision=ApprovalDecision.REJECTED, rationale="x" * 2048)
    assert len(ok.rationale or "") == 2048
