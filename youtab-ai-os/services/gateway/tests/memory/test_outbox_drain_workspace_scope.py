"""The outbox drain must project WORKSPACE-scoped memory, not just bare personal writes.

Regression for a governed-projection completeness gap: the public
``POST /v1/memory/remember`` path always resolves a private workspace, so the
persisted authority decision carries a ``workspace_id``. The drain used to rebuild
its validation scope WITHOUT any workspace, so ``_validate_scope`` compared the
decision's workspace tuple against ``(None, None, None, None, None)`` and refused
EVERY such write as ``authority_invalid`` — leaving the Qdrant mirror permanently
empty for all public-API memory.

These are fast unit tests (no PostgreSQL, no Qdrant): they isolate the exact
failing check and drive the real ``OutboxDrain._load_governed_authority`` with a
mock session, a fake authority-decision row, and a fake memory row. The end-to-end
PostgreSQL + FakeQdrant proof lives in ``test_outbox_drain_convergence.py``
(``test_convergence_projects_workspace_scoped_writes``).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from app.memory.authority import (
    MEMORY_AUTHORITY_POLICY_EPOCH,
    MemoryAuthorityValidationError,
    MemoryWriteAuthority,
    _validate_scope,
)
from app.memory.outbox_drain import (
    OutboxDrain,
    OutboxEffectRefusedError,
    _DecisionWorkspaceEvidence,
    _DrainValidationScope,
)

# --------------------------------------------------------------------------- #
# 1. Isolate the exact failing line (independent of the drain).
# --------------------------------------------------------------------------- #


def _workspace_envelope(**overrides) -> MemoryWriteAuthority:
    base = {
        "tenant_id": "t1",
        "user_id": "u1",
        "agent_id": None,
        "operation": "write",
        "purpose": "personal_continuity",
        "consent_basis": "explicit_user_action",
        "retention_class": "user_managed",
        "source_surface": "public_memory_api",
        "grant_reference": "user-action:corr-1",
        "actor_id": "u1",
        "correlation_id": "corr-1",
        "policy_epoch": MEMORY_AUTHORITY_POLICY_EPOCH,
        "consent_epoch": 1,
        "workspace_id": "ws-1",
        "membership_id": "m-1",
        "membership_generation": 1,
        "workspace_authorization_version": 1,
        "workspace_epoch": 1,
    }
    base.update(overrides)
    return MemoryWriteAuthority(**base)


def test_validate_scope_rejects_workspace_envelope_against_workspaceless_scope():
    """The exact pre-fix failure: an envelope carrying workspace evidence validated
    against a scope with no workspace raises the workspace-scope mismatch — NOT an
    envelope-reconstruction error and not any other check."""
    envelope = _workspace_envelope()
    scope_without_workspace = SimpleNamespace(
        tenant_id="t1", user_id="u1", agent_id=None, workspace=None
    )
    with pytest.raises(MemoryAuthorityValidationError, match="workspace scope"):
        _validate_scope(scope_without_workspace, envelope)


def test_validate_scope_admits_workspace_envelope_against_matching_workspace():
    """With the drain's reconstructed workspace evidence, the same envelope validates."""
    envelope = _workspace_envelope()
    scope = _DrainValidationScope(
        tenant_id="t1",
        user_id="u1",
        agent_id=None,
        workspace=_DecisionWorkspaceEvidence(
            workspace_id="ws-1",
            membership_id="m-1",
            membership_generation=1,
            authorization_version=1,
            workspace_epoch=1,
        ),
    )
    _validate_scope(scope, envelope)  # must not raise


# --------------------------------------------------------------------------- #
# 2. Drive the real _load_governed_authority (mock session).
# --------------------------------------------------------------------------- #


class _StubResult:
    def __init__(self, value):
        self._value = value

    def scalar_one_or_none(self):
        return self._value


class _StubSession:
    """Only ``execute(...).scalar_one_or_none()`` is used by _load_governed_authority."""

    def __init__(self, decision):
        self._decision = decision

    def execute(self, _query):
        return _StubResult(self._decision)


def _decision(**overrides) -> SimpleNamespace:
    """A fake ``memory_authority_decisions`` row for a workspace-scoped write."""
    base = {
        "id": "dec-1",
        "tenant_id": "t1",
        "user_id": "u1",
        "agent_id": None,
        "operation": "write",
        "purpose": "personal_continuity",
        "consent_basis": "explicit_user_action",
        "retention_class": "user_managed",
        "retention_expires_at": None,
        "source_surface": "public_memory_api",
        "grant_reference": "user-action:corr-1",
        "actor_id": "u1",
        "correlation_id": "corr-1",
        "policy_epoch": MEMORY_AUTHORITY_POLICY_EPOCH,
        "consent_epoch": 1,
        "workspace_id": "ws-1",
        "membership_id": "m-1",
        "membership_generation": 1,
        "workspace_authorization_version": 1,
        "workspace_epoch": 1,
        "decision": "allow",
        "governance_state": "admitted",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _episodic_row(**overrides) -> SimpleNamespace:
    """A fake ``memory_episodic`` row (note: it persists NO workspace_id)."""
    base = {
        "tenant_id": "t1",
        "user_id": "u1",
        "agent_id": None,
        "authority_decision_id": "dec-1",
        "source": "user_assertion",
        "governance_state": "admitted",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _outbox(**overrides) -> SimpleNamespace:
    base = {
        "kind": "episodic",
        "tenant_id": "t1",
        "authority_decision_id": "dec-1",
        "operation": "upsert",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _drain() -> OutboxDrain:
    # _load_governed_authority reads no instance attributes, so bypass __init__
    # (which resolves config + a graph adapter) and exercise the method directly.
    return OutboxDrain.__new__(OutboxDrain)


def test_load_governed_authority_admits_workspace_scoped_upsert():
    """The gap fix: a workspace-scoped episodic upsert is ADMITTED (returns the
    decision) instead of refused authority_invalid."""
    decision = _decision()
    result = _drain()._load_governed_authority(_StubSession(decision), _outbox(), _episodic_row())
    assert result is decision


def test_load_governed_authority_still_refuses_stale_policy_epoch():
    """Non-weakening control: a decision on a stale policy epoch is still refused."""
    decision = _decision(policy_epoch="epoch-that-is-not-current")
    with pytest.raises(OutboxEffectRefusedError) as exc:
        _drain()._load_governed_authority(_StubSession(decision), _outbox(), _episodic_row())
    assert exc.value.reason == "authority_invalid"


def test_load_governed_authority_still_refuses_incomplete_workspace_evidence():
    """Non-weakening control: a decision whose workspace evidence is partial
    (workspace_id set but membership_id NULL) fails envelope reconstruction and is
    refused — the drain never fabricates the missing evidence."""
    decision = _decision(membership_id=None)
    with pytest.raises(OutboxEffectRefusedError) as exc:
        _drain()._load_governed_authority(_StubSession(decision), _outbox(), _episodic_row())
    assert exc.value.reason == "authority_invalid"


def test_load_governed_authority_still_refuses_source_purpose_mismatch():
    """Non-weakening control: a decision whose purpose/consent do not match the
    write source is still refused (validate_write_authority contract intact)."""
    # Row source 'user_assertion' requires (personal_continuity, explicit_user_action);
    # a governed_maintenance consent basis must not validate.
    decision = _decision(purpose="consolidation", consent_basis="governed_maintenance")
    with pytest.raises(OutboxEffectRefusedError) as exc:
        _drain()._load_governed_authority(_StubSession(decision), _outbox(), _episodic_row())
    assert exc.value.reason == "authority_invalid"


def test_load_governed_authority_admits_bare_personal_write_unchanged():
    """A non-workspace personal write (all workspace fields NULL) still admits —
    unchanged behavior, proving the fix is additive."""
    decision = _decision(
        workspace_id=None,
        membership_id=None,
        membership_generation=None,
        workspace_authorization_version=None,
        workspace_epoch=None,
    )
    result = _drain()._load_governed_authority(_StubSession(decision), _outbox(), _episodic_row())
    assert result is decision
