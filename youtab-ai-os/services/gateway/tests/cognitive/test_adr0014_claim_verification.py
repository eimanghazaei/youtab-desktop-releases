"""ADR 0014 claim-verification enforcement.

:doc:`adr/0014-strict-accuracy-fail-closed-protocol` is Accepted,
2026-05-21 (operator-locked, non-negotiable) and declares ``**No bypass
switch**`` at ``:39``. Three of its four substrate components shipped in
Phase 6.6 as inert shapes:

* ``verification_required`` role metadata had **zero readers**;
* ``fail_closed_marker.trigger="claim_unverified_pending_6_8"`` was
  **never populated** (the single production ``FailClosedMarker``
  construction hard-coded ``"tool_acl_denied"``);
* audit kind ``cognitive_claim_unverified_blocked`` was registered and
  **never emitted**.

This module tests the enforcement that closes all three. The three
``test_regression_guard_*`` tests at the bottom are the load-bearing
ones: each asserts the *production tree still contains a consumer*, so
each fails if the enforcement is deleted rather than merely if it
misbehaves.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.cognitive.agents.contract import (
    ROLES_REQUIRING_VERIFICATION,
    VERIFICATION_REQUIRED_METADATA_KEY,
    DefaultAgentRoleContract,
)
from app.cognitive.agents.models import AgentRoleKind
from app.cognitive.agents.seed_roles import (
    CANONICAL_ROLE_COUNT,
    build_canonical_seed_roles,
)
from app.cognitive.agents.verification import (
    CLAIM_EXPLICITLY_UNVERIFIED_KEY,
    CLAIM_VERIFICATION_PATH_KEY,
    SUBSTANTIATING_VERIFICATION_PATHS,
    VERIFICATION_PATH_REALTIME_SEARCH,
    VERIFICATION_PATH_VERIFIED_KB,
    ClaimVerificationOutcome,
    claim_explicitly_unverified,
    evaluate_claim,
    resolve_verification_path,
    role_requires_verification,
)
from app.cognitive.loop.models import (
    FAIL_CLOSED_MARKER_KEY,
    FAIL_CLOSED_RESERVATION_PHASE_CLAIM,
    FAIL_CLOSED_TRIGGER_CLAIM_UNVERIFIED,
    LoopContext,
    LoopStepName,
    LoopStepStatus,
)
from app.cognitive.loop.steps.reason import ReasonStepImpl
from app.cognitive.model_router.models import (
    ModelFamily,
    ModelIdentity,
    RoutingDecision,
    SovereigntyClass,
)
from app.cognitive.protocols.tenant_scope import TenantScope


APP_ROOT = Path(inspect.getfile(ReasonStepImpl)).parents[3]


# ---------------------------------------------------------------------------
# Harness.
# ---------------------------------------------------------------------------


def _canned_decision() -> RoutingDecision:
    return RoutingDecision(
        tenant_id="t-adr14",
        provider="ollama-local",
        model_identity=ModelIdentity(
            provider="ollama-local",
            family=ModelFamily.LLAMA,
            variant="3.1-8b",
        ),
        runtime=None,
        sovereignty_class=SovereigntyClass.LOCAL,
        estimated_cost_minor_units=0,
        decision_reason="canned for ADR 0014 test",
    )


def _ctx(
    *,
    tool_context: dict | None = None,
    reflection_context: dict | None = None,
) -> LoopContext:
    return LoopContext(
        iteration_id="iter-adr14-001",
        tenant_id="t-adr14",
        goal_summary="surface a claim",
        tool_context=tool_context or {},
        reflection_context=reflection_context or {},
    )


def _verifying_role_context() -> dict:
    """tool_context as PrepareContextStepImpl builds it for a role that
    carries the ADR 0014 marker."""
    return {
        "role_id": "role-researcher",
        "role_kind": "researcher",
        "tools": [],
        "verification_required": True,
    }


def _run_step(ctx: LoopContext):
    step = ReasonStepImpl(model_selector=MagicMock(**{"select.return_value": _canned_decision()}))
    scope = TenantScope(tenant_id="t-adr14", user_id="u-adr14")
    # SessionLocal is not available in unit-test context; the audit
    # emitter is best-effort and swallows, but patching keeps the test
    # honest about *whether* it was called (see the audit test).
    with patch.object(ReasonStepImpl, "_emit_claim_unverified_audit"):
        return step.execute(ctx, scope)


_EXPECTED_CLAIM_ID = "iter-adr14-001:reason:intermediate_thought"


# ===========================================================================
# 1. The kernel — ADR 0014 :9-11 three-way test.
# ===========================================================================


def test_claim_with_no_evidence_is_blocked() -> None:
    """The core defect this PR fixes: an unsupported claim must not pass."""
    verdict = evaluate_claim(claim_id="c1", verification_required=True, evidence=None)
    assert verdict.outcome is ClaimVerificationOutcome.BLOCKED
    assert verdict.blocked is True
    assert verdict.requires_marker is True


def test_claim_with_empty_evidence_is_blocked() -> None:
    verdict = evaluate_claim(claim_id="c1", verification_required=True, evidence={})
    assert verdict.outcome is ClaimVerificationOutcome.BLOCKED


@pytest.mark.parametrize(
    "path",
    [VERIFICATION_PATH_REALTIME_SEARCH, VERIFICATION_PATH_VERIFIED_KB],
)
def test_positive_control_substantiated_claim_passes(path: str) -> None:
    """POSITIVE CONTROL for ADR 0014 options (a) and (b).

    Without this the block tests could pass against a gate that blocks
    unconditionally, which would be a different defect.
    """
    verdict = evaluate_claim(
        claim_id="c1",
        verification_required=True,
        evidence={CLAIM_VERIFICATION_PATH_KEY: path},
    )
    assert verdict.outcome is ClaimVerificationOutcome.SUBSTANTIATED
    assert verdict.blocked is False
    assert verdict.requires_marker is False
    assert verdict.verification_path == path


def test_explicitly_flagged_claim_passes_but_still_requires_marker() -> None:
    """ADR 0014 :11 option (c) — disclosure is a pass, not a block."""
    verdict = evaluate_claim(
        claim_id="c1",
        verification_required=True,
        evidence={CLAIM_EXPLICITLY_UNVERIFIED_KEY: True},
    )
    assert verdict.outcome is ClaimVerificationOutcome.FLAGGED_UNVERIFIED
    assert verdict.blocked is False
    assert verdict.requires_marker is True


def test_positive_control_role_without_marker_is_not_gated() -> None:
    verdict = evaluate_claim(claim_id="c1", verification_required=False, evidence=None)
    assert verdict.outcome is ClaimVerificationOutcome.NOT_REQUIRED
    assert verdict.requires_marker is False


@pytest.mark.parametrize(
    "bogus", ["vibes", "realtime-search", "REALTIME_SEARCH", "", "model_prior"]
)
def test_unrecognised_verification_path_cannot_substantiate(bogus: str) -> None:
    """The evidence vocabulary is closed.

    A data-supplied string must not be able to widen
    SUBSTANTIATING_VERIFICATION_PATHS, or the gate could be defeated by
    writing anything into the evidence block.
    """
    assert bogus not in SUBSTANTIATING_VERIFICATION_PATHS
    verdict = evaluate_claim(
        claim_id="c1",
        verification_required=True,
        evidence={CLAIM_VERIFICATION_PATH_KEY: bogus},
    )
    assert verdict.outcome is ClaimVerificationOutcome.BLOCKED


@pytest.mark.parametrize("bogus", [1, True, ["realtime_search"], {"a": 1}, None])
def test_non_string_verification_path_cannot_substantiate(bogus: object) -> None:
    assert resolve_verification_path({CLAIM_VERIFICATION_PATH_KEY: bogus}) is None


@pytest.mark.parametrize("truthy", ["true", "True", 1, "yes", [1], {"a": 1}])
def test_truthy_but_not_true_unverified_flag_does_not_elect_option_c(
    truthy: object,
) -> None:
    """A malformed flag must not downgrade a block into a disclosure."""
    assert claim_explicitly_unverified({CLAIM_EXPLICITLY_UNVERIFIED_KEY: truthy}) is False
    verdict = evaluate_claim(
        claim_id="c1",
        verification_required=True,
        evidence={CLAIM_EXPLICITLY_UNVERIFIED_KEY: truthy},
    )
    assert verdict.outcome is ClaimVerificationOutcome.BLOCKED


def test_positive_control_literal_true_does_elect_option_c() -> None:
    assert claim_explicitly_unverified({CLAIM_EXPLICITLY_UNVERIFIED_KEY: True}) is True


def test_substantiation_is_checked_before_the_unverified_flag() -> None:
    """A step that grounds a claim and redundantly flags it is credited
    with the grounding."""
    verdict = evaluate_claim(
        claim_id="c1",
        verification_required=True,
        evidence={
            CLAIM_VERIFICATION_PATH_KEY: VERIFICATION_PATH_VERIFIED_KB,
            CLAIM_EXPLICITLY_UNVERIFIED_KEY: True,
        },
    )
    assert verdict.outcome is ClaimVerificationOutcome.SUBSTANTIATED


def test_verdict_is_frozen() -> None:
    """A verdict is evidence; nothing may rewrite it after the fact."""
    verdict = evaluate_claim(claim_id="c1", verification_required=True, evidence=None)
    with pytest.raises(Exception):
        verdict.outcome = ClaimVerificationOutcome.SUBSTANTIATED  # type: ignore[misc]


# ===========================================================================
# 2. The reader — ADR 0014 component 3, which had none.
# ===========================================================================


@pytest.mark.parametrize("truthy", ["true", 1, "yes", [1]])
def test_role_marker_read_is_strict_true(truthy: object) -> None:
    assert role_requires_verification({VERIFICATION_REQUIRED_METADATA_KEY: truthy}) is False


def test_positive_control_role_marker_true_is_read() -> None:
    assert role_requires_verification({VERIFICATION_REQUIRED_METADATA_KEY: True}) is True


@pytest.mark.parametrize("empty", [None, {}])
def test_role_marker_absent_reads_false(empty: object) -> None:
    assert role_requires_verification(empty) is False  # type: ignore[arg-type]


def test_seed_roles_wire_the_marker_through_to_the_new_reader() -> None:
    """End-to-end link from ADR 0014's write side to its read side.

    seed_roles.py has set this marker on 4 roles since Phase 6.6. This
    asserts the new reader agrees with ROLES_REQUIRING_VERIFICATION on
    all 11 canonical roles — both which carry it and which do not.
    """
    roles = build_canonical_seed_roles("t-adr14")
    assert len(roles) == CANONICAL_ROLE_COUNT

    requiring = {r.kind for r in roles if role_requires_verification(r.metadata)}
    assert requiring == set(ROLES_REQUIRING_VERIFICATION)
    assert requiring == {
        AgentRoleKind.RESEARCHER,
        AgentRoleKind.CURATOR,
        AgentRoleKind.APPROVER,
        AgentRoleKind.SAFETY_REVIEWER,
    }
    # Positive control on the complement: the other 7 must read False,
    # so the reader is discriminating rather than returning True.
    not_requiring = {r.kind for r in roles if not role_requires_verification(r.metadata)}
    assert len(not_requiring) == CANONICAL_ROLE_COUNT - 4
    assert not (requiring & not_requiring)


def test_contract_exposes_verification_required_read_through() -> None:
    """The read surface ADR 0014 component 3 needed."""
    contract = DefaultAgentRoleContract()
    assert hasattr(contract, "verification_required_for")
    assert callable(contract.verification_required_for)


def test_contract_read_through_returns_none_when_role_unresolvable() -> None:
    """Tri-state: None means "no role to ask about", not False.

    Collapsing dormancy into False would make a dormant substrate
    indistinguishable from a role that opted out.
    """
    from app.cognitive.agents.models import AgentRoleRef

    contract = DefaultAgentRoleContract()
    with patch(
        "app.cognitive.agents.contract.load_role_definition_for_contract",
        return_value=None,
    ):
        got = contract.verification_required_for(
            AgentRoleRef(role_id="r1", tenant_id="t-adr14"),
            TenantScope(tenant_id="t-adr14", user_id="u1"),
        )
    assert got is None


# ===========================================================================
# 3. The enforcement point — reason-step gate.
# ===========================================================================


def test_reason_step_blocks_an_unverified_claim() -> None:
    result = _run_step(_ctx(tool_context=_verifying_role_context()))

    assert result.status is LoopStepStatus.FAILED
    assert result.step is LoopStepName.REASON
    assert result.metadata["failure_reason"] == "claim_unverified"
    assert result.metadata["claim_verification_outcome"] == "blocked"


def test_reason_step_block_populates_the_claim_unverified_trigger() -> None:
    """The trigger that was never populated anywhere in the tree."""
    result = _run_step(_ctx(tool_context=_verifying_role_context()))

    marker = result.metadata[FAIL_CLOSED_MARKER_KEY]
    assert marker["trigger"] == FAIL_CLOSED_TRIGGER_CLAIM_UNVERIFIED
    assert marker["trigger"] == "claim_unverified_pending_6_8"
    assert marker["reservation_phase"] == FAIL_CLOSED_RESERVATION_PHASE_CLAIM
    assert marker["role_id"] == "role-researcher"
    assert marker["subject_id"] == _EXPECTED_CLAIM_ID


def test_reason_step_block_withholds_the_claim_content() -> None:
    """ "Speculative output presented as fact is forbidden." (ADR 0014 :11)

    A block that still shipped the claim in metadata would satisfy the
    marker requirement while defeating the doctrine.
    """
    result = _run_step(_ctx(tool_context=_verifying_role_context()))
    assert "intermediate_thought" not in result.metadata


def test_reason_step_block_emits_the_audit_kind() -> None:
    """First emission this audit kind has ever had."""
    step = ReasonStepImpl(model_selector=MagicMock(**{"select.return_value": _canned_decision()}))
    scope = TenantScope(tenant_id="t-adr14", user_id="u-adr14")

    with patch.object(ReasonStepImpl, "_emit_claim_unverified_audit") as emit:
        result = step.execute(_ctx(tool_context=_verifying_role_context()), scope)

    assert result.status is LoopStepStatus.FAILED
    emit.assert_called_once()
    kwargs = emit.call_args.kwargs
    assert kwargs["role_id"] == "role-researcher"
    assert kwargs["role_kind"] == "researcher"
    assert kwargs["claim_id"] == _EXPECTED_CLAIM_ID
    assert kwargs["iteration_id"] == "iter-adr14-001"


def test_audit_emitter_uses_the_registered_audit_kind() -> None:
    """Bind the emitter to the constant, not to a look-alike string."""
    from app.admin.safety_controls.audit_kinds import (
        COGNITIVE_CLAIM_UNVERIFIED_BLOCKED,
    )

    captured: dict = {}

    class _Row:
        def __init__(self, **kw):
            captured.update(kw)

    class _Session:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def add(self, row):
            pass

        def commit(self):
            pass

    step = ReasonStepImpl(model_selector=MagicMock(**{"select.return_value": _canned_decision()}))
    with (
        patch("app.db.database.SessionLocal", lambda: _Session()),
        patch("app.memory.models.MemoryAudit", _Row),
    ):
        step._emit_claim_unverified_audit(
            scope=TenantScope(tenant_id="t-adr14", user_id="u1"),
            iteration_id="iter-adr14-001",
            role_id="role-researcher",
            role_kind="researcher",
            claim_id=_EXPECTED_CLAIM_ID,
            claim_reason="no evidence",
        )

    assert captured["action"] == COGNITIVE_CLAIM_UNVERIFIED_BLOCKED
    assert captured["action"] == "cognitive_claim_unverified_blocked"
    assert captured["target_id"] == _EXPECTED_CLAIM_ID
    assert captured["details"]["role_id"] == "role-researcher"


def test_audit_emission_failure_does_not_convert_a_block_into_a_pass() -> None:
    """The marker is the load-bearing signal; audit is observability."""
    step = ReasonStepImpl(model_selector=MagicMock(**{"select.return_value": _canned_decision()}))
    scope = TenantScope(tenant_id="t-adr14", user_id="u-adr14")
    with patch("app.db.database.SessionLocal", side_effect=RuntimeError("db down")):
        result = step.execute(_ctx(tool_context=_verifying_role_context()), scope)
    assert result.status is LoopStepStatus.FAILED
    assert result.metadata[FAIL_CLOSED_MARKER_KEY]["trigger"] == (
        FAIL_CLOSED_TRIGGER_CLAIM_UNVERIFIED
    )


@pytest.mark.parametrize(
    "path",
    [VERIFICATION_PATH_REALTIME_SEARCH, VERIFICATION_PATH_VERIFIED_KB],
)
def test_positive_control_reason_step_passes_a_substantiated_claim(
    path: str,
) -> None:
    """POSITIVE CONTROL at the enforcement point.

    Proves the gate discriminates rather than failing the reason step
    whenever a verification_required role is present.
    """
    result = _run_step(
        _ctx(
            tool_context=_verifying_role_context(),
            reflection_context={CLAIM_VERIFICATION_PATH_KEY: path},
        )
    )
    assert result.status is LoopStepStatus.SUCCEEDED
    assert FAIL_CLOSED_MARKER_KEY not in result.metadata
    assert result.metadata["intermediate_thought"] == "phase_6_8_will_populate_this"


def test_reason_step_discloses_a_flagged_claim_with_the_marker() -> None:
    """ADR 0014 option (c): SUCCEEDED, but the marker must be attached."""
    result = _run_step(
        _ctx(
            tool_context=_verifying_role_context(),
            reflection_context={CLAIM_EXPLICITLY_UNVERIFIED_KEY: True},
        )
    )
    assert result.status is LoopStepStatus.SUCCEEDED
    marker = result.metadata[FAIL_CLOSED_MARKER_KEY]
    assert marker["trigger"] == FAIL_CLOSED_TRIGGER_CLAIM_UNVERIFIED
    assert marker["subject_id"] == _EXPECTED_CLAIM_ID
    assert result.metadata["claim_verification_outcome"] == "flagged_unverified"


def test_flagged_claim_does_not_emit_the_blocked_audit_kind() -> None:
    """A disclosed claim is not a *blocked* claim."""
    step = ReasonStepImpl(model_selector=MagicMock(**{"select.return_value": _canned_decision()}))
    scope = TenantScope(tenant_id="t-adr14", user_id="u-adr14")
    with patch.object(ReasonStepImpl, "_emit_claim_unverified_audit") as emit:
        step.execute(
            _ctx(
                tool_context=_verifying_role_context(),
                reflection_context={CLAIM_EXPLICITLY_UNVERIFIED_KEY: True},
            ),
            scope,
        )
    emit.assert_not_called()


# --- dormancy: the only sanctioned off switch (ADR 0014 :39-44) ------------


def test_positive_control_dormant_when_roles_flag_off_leaves_no_tool_context() -> None:
    """cognitive_roles_enabled=False → PrepareContext emits {} → no gate.

    This is the single dormancy path ADR 0014 sanctions.
    """
    result = _run_step(_ctx(tool_context={}))
    assert result.status is LoopStepStatus.SUCCEEDED
    assert FAIL_CLOSED_MARKER_KEY not in result.metadata


def test_positive_control_no_role_id_leaves_the_gate_unentered() -> None:
    result = _run_step(_ctx(tool_context={"role_id": None, "tools": []}))
    assert result.status is LoopStepStatus.SUCCEEDED
    assert FAIL_CLOSED_MARKER_KEY not in result.metadata


def test_positive_control_role_without_the_marker_is_not_gated() -> None:
    result = _run_step(
        _ctx(
            tool_context={
                "role_id": "role-planner",
                "role_kind": "planner",
                "tools": [],
                "verification_required": False,
            }
        )
    )
    assert result.status is LoopStepStatus.SUCCEEDED
    assert FAIL_CLOSED_MARKER_KEY not in result.metadata


def test_missing_verification_required_key_is_not_gated() -> None:
    """A tool_context built before this change (no key) must not gate."""
    result = _run_step(
        _ctx(tool_context={"role_id": "role-x", "role_kind": "planner", "tools": []})
    )
    assert result.status is LoopStepStatus.SUCCEEDED


# --- ADR 0014 :39 "No bypass switch", proved structurally ------------------


def test_gate_consults_no_env_var_and_no_feature_flag() -> None:
    """ADR 0014 :39-44 forbids an env-var, a per-tenant override, an
    admin escape, and a feature flag of its own.

    Proved by AST over the gate's own source rather than by reading the
    docstring: any of those names appearing inside
    _check_claim_verification would be a bypass surface.
    """
    src = textwrap.dedent(inspect.getsource(ReasonStepImpl._check_claim_verification))
    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
    }
    forbidden = {
        "environ",
        "getenv",
        "is_flag_enabled",
        "os",
        "settings",
        "override",
    }
    assert not (names & forbidden), f"bypass surface in gate: {names & forbidden}"


def test_verification_kernel_imports_nothing_from_the_loop_package() -> None:
    """Keeps the capability-graph edge direction legal.

    app.cognitive.capability_graph declares loop -> agents; an
    agents -> loop import would be a cycle and _detect_cycles() rejects
    it at import time.
    """
    source = (APP_ROOT / "cognitive" / "agents" / "verification.py").read_text()
    tree = ast.parse(source)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
        elif isinstance(node, ast.Import):
            imported.extend(a.name for a in node.names)
    offenders = [m for m in imported if m.startswith("app.cognitive.loop")]
    assert not offenders, f"agents -> loop import cycle: {offenders}"


def test_prepare_context_propagates_the_role_marker() -> None:
    """The link that carries the marker from the role row to the gate."""
    source = (APP_ROOT / "cognitive" / "loop" / "steps" / "prepare_context.py").read_text()
    assert "role_requires_verification" in source
    assert '"verification_required"' in source


# ===========================================================================
# 4. Regression guards — these fail if the enforcement is REMOVED.
#
# Each is the exact inverse of one of the three verified defects. A
# behavioural test alone cannot catch deletion of the whole gate (the
# test would be deleted with it); these assert the production tree
# still contains a consumer, so they fail on removal even if every
# behavioural test above is also removed.
# ===========================================================================


def _production_modules() -> list[Path]:
    return [
        p for p in APP_ROOT.rglob("*.py") if "test" not in p.name and "__pycache__" not in str(p)
    ]


def _modules_referencing(needle: str, *, exclude: set[str]) -> list[str]:
    hits: list[str] = []
    for path in _production_modules():
        if path.name in exclude:
            continue
        try:
            if needle in path.read_text():
                hits.append(str(path.relative_to(APP_ROOT)))
        except OSError:
            continue
    return hits


def test_regression_guard_verification_required_has_a_production_reader() -> None:
    """ADR 0014 component 3 must not go back to having zero readers.

    Before this change, every reference to the metadata key in
    services/gateway/app/** was a definition, a docstring, or the
    setter in seed_roles.py.
    """
    readers = _modules_referencing(
        "role_requires_verification",
        # contract.py defines the key; verification.py defines the
        # reader. Neither counts as a consumer of the reader.
        exclude={"verification.py", "__init__.py"},
    )
    assert (
        readers
    ), "verification_required has no production reader again — ADR 0014 component 3 is inert"


def test_regression_guard_claim_unverified_trigger_has_a_populator() -> None:
    """The trigger must not go back to being a docstring-only literal.

    Before this change FailClosedMarker was constructed exactly once in
    the production tree, unconditionally with trigger="tool_acl_denied".
    """
    populators = _modules_referencing(
        "FAIL_CLOSED_TRIGGER_CLAIM_UNVERIFIED",
        exclude={"models.py"},  # models.py defines the constant
    )
    assert populators, (
        "claim_unverified_pending_6_8 has no populator again — "
        "ADR 0014 component 1's second trigger is unreachable"
    )


def test_regression_guard_blocked_audit_kind_has_an_emitter() -> None:
    """The audit kind must not go back to registered-but-never-emitted."""
    emitters = _modules_referencing(
        "COGNITIVE_CLAIM_UNVERIFIED_BLOCKED",
        # audit_kinds.py registers it; contract.py only cross-references
        # it in a docstring.
        exclude={"audit_kinds.py", "contract.py"},
    )
    assert emitters, (
        "cognitive_claim_unverified_blocked has no emitter again — "
        "ADR 0014 component 2 is a silent surface"
    )


def test_regression_guard_reason_step_still_calls_the_gate() -> None:
    """The gate must remain wired into execute(), not merely defined.

    A gate that exists but is never called is the same defect class this
    PR fixes, one level up.
    """
    source = inspect.getsource(ReasonStepImpl.execute)
    assert "_check_claim_verification" in source
