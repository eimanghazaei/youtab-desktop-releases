"""PII/data-class admission gate — pre-public-rollout bypass for the end-user role.

Owner decision (2026-07): while we are pre-public-rollout, the fail-closed
admission gate is bypassed for the regular end-user role on the engine chat
path. The regular end-user role is ``ROLE_VIEWER`` ("viewer") — the User.role
default and what every self-service signup receives; there is no literal "user"
role. The relaxation is deliberately narrow and reversible:

* only ``viewer`` is ever relaxed — every staff role stays fail-closed;
* ``YOUTAB_ENFORCE_PII_GATE_FOR_USER`` re-enables the gate for viewer too
  (default unset = relaxed);
* it lives in ``chat_via_engine`` only — the canonical ``/v1/youtab_chat`` path
  has no admission gate, so nothing here can alter that path.

These tests pin exactly that behaviour: a PII request to a CODE_ONLY provider
(normally DENIED by the data-class ceiling) is admitted for ``viewer`` and still
denied for every other role — including the non-existent literal ``"user"``.
"""

import pytest

from app.admin import engine_service as svc
from app.db.user_models import ROLE_VIEWER


# ---------------------------------------------------------------------------
# Pure decision — _pii_gate_bypassed_for.
# ---------------------------------------------------------------------------


def test_ct_bypass_applies_only_to_the_viewer_role(monkeypatch) -> None:
    monkeypatch.delenv("YOUTAB_ENFORCE_PII_GATE_FOR_USER", raising=False)
    # "viewer" is the regular end-user role (User.role default; every signup).
    assert ROLE_VIEWER == "viewer"
    assert svc._pii_gate_bypassed_for(ROLE_VIEWER) is True
    # Every other role stays gated (fail-closed): staff roles, the non-existent
    # literal "user" (regression guard — the relaxation must key on the REAL
    # end-user role, not the word "user"), None, and look-alikes.
    for role in (
        "super_admin",
        "tenant_admin",
        "operator",
        "support",
        "user",
        "owner",
        None,
        "Viewer",
        "viewers",
        "",
    ):
        assert svc._pii_gate_bypassed_for(role) is False, role


def test_ct_env_switch_re_enables_the_gate_for_viewer(monkeypatch) -> None:
    for truthy in ("1", "true", "TRUE", "yes"):
        monkeypatch.setenv("YOUTAB_ENFORCE_PII_GATE_FOR_USER", truthy)
        assert svc._pii_gate_bypassed_for(ROLE_VIEWER) is False, truthy
    # A non-truthy value leaves the relaxation in place.
    monkeypatch.setenv("YOUTAB_ENFORCE_PII_GATE_FOR_USER", "0")
    assert svc._pii_gate_bypassed_for(ROLE_VIEWER) is True


# ---------------------------------------------------------------------------
# Integration — chat_via_engine gate behaviour.
# ---------------------------------------------------------------------------


def _fake_code_only_engine() -> dict:
    # anthropic is a CODE_ONLY provider in provider_admission.json, so a PII
    # request to it is DENIED by the data-class ceiling unless the gate is
    # bypassed. The endpoint is unreachable, so a *bypassed* (admitted) request
    # fails later at the network step with a DIFFERENT error — that difference
    # is how we distinguish "admitted then failed to call" from "admission
    # denied".
    return {
        "engine_id": "ct-engine",
        "provider_id": "anthropic",
        "admin_enabled": True,
        "lifecycle_state": svc.store.STATE_ACTIVE,
        "endpoint": "http://127.0.0.1:9",
        "model_identifier": "ct-model",
    }


@pytest.fixture
def _patched_store(monkeypatch):
    monkeypatch.setattr(svc.store, "load", lambda: {"engines": []})
    monkeypatch.setattr(svc.store, "get_engine", lambda data, engine_id: _fake_code_only_engine())


@pytest.mark.asyncio
async def test_ct_non_viewer_role_pii_is_still_denied(monkeypatch, _patched_store) -> None:
    """Fail-closed for every non-viewer role: PII to a CODE_ONLY provider DENIES."""
    monkeypatch.delenv("YOUTAB_ENFORCE_PII_GATE_FOR_USER", raising=False)
    with pytest.raises(svc.EngineError, match="admission denied"):
        await svc.chat_via_engine(
            "ct-engine",
            "hi",
            "actor@example.test",
            svc.DataClass.PII,
            contains_pii=True,
            role="super_admin",
        )


@pytest.mark.asyncio
async def test_ct_viewer_role_pii_bypasses_the_gate(monkeypatch, _patched_store) -> None:
    """The viewer (end-user) role is admitted for the same PII request: it
    proceeds past the gate and fails only at the unreachable engine call —
    NOT at admission."""
    monkeypatch.delenv("YOUTAB_ENFORCE_PII_GATE_FOR_USER", raising=False)
    with pytest.raises(svc.EngineError) as exc:
        await svc.chat_via_engine(
            "ct-engine",
            "hi",
            "actor@example.test",
            svc.DataClass.PII,
            contains_pii=True,
            role=ROLE_VIEWER,
        )
    assert "admission denied" not in str(exc.value)
    assert "engine_call_failed" in str(exc.value)


@pytest.mark.asyncio
async def test_ct_env_switch_re_gates_the_viewer_role(monkeypatch, _patched_store) -> None:
    """With the re-enable switch set, the viewer role is fail-closed again."""
    monkeypatch.setenv("YOUTAB_ENFORCE_PII_GATE_FOR_USER", "1")
    with pytest.raises(svc.EngineError, match="admission denied"):
        await svc.chat_via_engine(
            "ct-engine",
            "hi",
            "actor@example.test",
            svc.DataClass.PII,
            contains_pii=True,
            role=ROLE_VIEWER,
        )
