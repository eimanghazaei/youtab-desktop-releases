"""WP-11 — the ENABLED production entry path, on real PostgreSQL.

Drives the real production entry ``DefaultCognitiveLoop.iterate`` (not the runner
directly, and NOT hand-seeding ``verify_signals``) to prove:

* the flag-OFF default is a benign dormant STALL;
* when the governed loop is enabled, the entry instantiates the production step
  interceptors and REACHES the ACT step (it is not stuck at an unwired first step);
* it is fail-closed: with no trusted production ACT adapter registered (a real
  effect dispatcher/adapter is the separate effects / tool-executor workstream,
  out of scope here), ACT cannot produce a trusted effect, so the iteration
  fail-closes without ever reaching COMPLETE. Verification authority is never
  derived from caller input.

The COMPLETE control-flow mechanics (a trusted ACT → VERIFY-derived PASS →
COMPLETE) are proven separately in the runner-level PG suites using a test-only
adapter; that is control-flow evidence, NOT production-complete evidence.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime

import pytest

if os.getenv("CI") != "true":  # pragma: no cover
    pytest.skip("real-PostgreSQL WP-11 suite runs under CI=true", allow_module_level=True)

from app.cognitive.loop.models import (
    LoopContext,
    LoopIterationDecision,
    LoopStepName,
    LoopStepStatus,
)
from app.cognitive.loop.protocols import DefaultCognitiveLoop
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.model_registry import register_all_models

TENANT_ID = "_public"
USER_ID = "prod-path-user"


@pytest.fixture
def schema():
    register_all_models()
    from app.db.database import Base, SessionLocal

    Base.metadata.create_all(SessionLocal.kw["bind"])
    yield SessionLocal


def _ctx(iteration_id: str) -> LoopContext:
    return LoopContext(
        iteration_id=iteration_id,
        tenant_id=TENANT_ID,
        user_id=USER_ID,
        goal_summary="WP-11 production enabled-path fail-closed probe",
        started_at=datetime.now(UTC),
    )


def _scope() -> TenantScope:
    return TenantScope(tenant_id=TENANT_ID, user_id=USER_ID)


def test_flag_off_is_dormant_stall(schema, monkeypatch):
    monkeypatch.setattr("app.cognitive.feature_flags.is_flag_enabled", lambda *a, **k: False)
    out = DefaultCognitiveLoop().iterate(_ctx("prod-off"), _scope())
    assert out.decision == LoopIterationDecision.STALL
    assert out.summary == "cognitive_loop_disabled"


def test_enabled_path_reaches_act_and_is_fail_closed(schema, monkeypatch):
    """The enabled entry wires the production interceptors and reaches ACT; with no
    trusted ACT adapter it fail-closes (never COMPLETE)."""
    monkeypatch.setattr("app.cognitive.feature_flags.is_flag_enabled", lambda *a, **k: True)
    out = DefaultCognitiveLoop().iterate(_ctx("prod-on"), _scope())

    # The seam is wired: it did not stall on an unwired first step, and no step
    # raised NotImplementedYet (the iteration returned a decision).
    assert out.summary != "step_interceptor_missing"
    steps = {r.step: r for r in out.step_results}
    # It progressed through the real early interceptors up to ACT.
    assert LoopStepName.PREPARE_CONTEXT in steps
    assert steps[LoopStepName.PREPARE_CONTEXT].status == LoopStepStatus.SUCCEEDED
    assert LoopStepName.ACT in steps

    # Fail-closed: no trusted production ACT adapter → ACT cannot prove a verified
    # effect → the iteration never COMPLETEs. (A real dispatcher/adapter is the
    # separate effects / tool-executor workstream, out of #556.)
    assert out.decision != LoopIterationDecision.COMPLETE
    act = steps[LoopStepName.ACT]
    assert (
        act.status != LoopStepStatus.SUCCEEDED
        or act.metadata.get("wp11_act_admission") != "trusted"
    )


def test_enabled_path_never_completes_on_untrusted_act(schema, monkeypatch):
    """A run reaching ACT without a trusted, independently-verified effect never
    reaches VERIFY-authorised completion — completion is evidence-gated end to end."""
    monkeypatch.setattr("app.cognitive.feature_flags.is_flag_enabled", lambda *a, **k: True)
    out = DefaultCognitiveLoop().iterate(_ctx("prod-untrusted"), _scope())
    assert out.decision in (LoopIterationDecision.STALL, LoopIterationDecision.CONTINUE)
    assert out.decision != LoopIterationDecision.COMPLETE
