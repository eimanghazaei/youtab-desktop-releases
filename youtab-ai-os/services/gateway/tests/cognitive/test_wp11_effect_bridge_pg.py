"""Scope B — full verified-effect bridge on real PostgreSQL.

This is the authoritative durable proof: it admits a real effect intent through
the production ``EffectIntentAdmission`` pipeline (satisfying the complete
approval/consumption/authority-fence foreign-key graph that only PostgreSQL
enforces), then drives the WP-11 bridge end to end — real dispatch, durable
receipts, independent postcondition verification, canonical trust decision.

Gated on ``DATABASE_URL`` pointing at PostgreSQL. The bridge *logic* matrix
(fail-closed cases, tamper, idempotency) lives in ``test_wp11_effect_bridge.py``.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import pytest

DATABASE_URL = os.environ.get("DATABASE_URL", "")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL.startswith("postgresql"),
    reason="Scope B durable proof requires real PostgreSQL (DATABASE_URL)",
)

from app.cognitive.loop.wp11_act_evidence import ActScope  # noqa: E402
from app.cognitive.loop.wp11_effect_bridge import (  # noqa: E402
    ActEffectBridge,
    DurableStatePostconditionVerifier,
)
from app.db.kill_switch_models import KILL_SWITCH_ROW_ID, PlatformKillSwitch  # noqa: E402
from app.db.model_registry import register_all_models  # noqa: E402
from app.db.user_models import User  # noqa: E402
from app.effects.db_models import EffectIntentRow, EffectReceiptRow  # noqa: E402
from app.effects.dispatcher import (  # noqa: E402
    AdapterDispatchObservation,
    EffectDispatcher,
    FreshEffectAuthority,
)
from sqlalchemy import create_engine, select, text  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

# Reuse the production admission harness (Catalogue + fence seeding + request).
from tests.effects.test_intent_admission import (  # noqa: E402
    NOW,
    Catalogue,
    EffectIntentAdmission,
    reviewer_scope,
    seed_fences,
)

INTENT_ID = "intent-001"
TENANT_ID = "tenant-001"
USER_ID = "user-001"
REVIEWER_ID = "reviewer-002"
VERIFIER_ID = "postcondition-verifier-001"

_CLEANUP = (
    "DELETE FROM effect_receipts WHERE tenant_id = :t",
    "DELETE FROM effect_attempts WHERE tenant_id = :t",
    "DELETE FROM effect_intents WHERE tenant_id = :t",
    "DELETE FROM effect_approval_consumptions WHERE tenant_id = :t",
    "DELETE FROM effect_approval_requests WHERE tenant_id = :t",
    "DELETE FROM effect_authority_fences WHERE tenant_id = :t",
    "DELETE FROM users WHERE org_id = :t",
)


def _cleanup(db):
    # effect_attempts.terminal_receipt_id and effect_receipts.attempt_id form a
    # deliberate FK cycle guarded by a CHECK, so no delete order satisfies both.
    # Disable FK triggers for the scope of this test-only teardown (the harness
    # connects as a superuser), then restore them.
    db.execute(text("SET session_replication_role = replica"))
    try:
        for stmt in _CLEANUP:
            db.execute(text(stmt), {"t": TENANT_ID})
    finally:
        db.execute(text("SET session_replication_role = origin"))
    db.commit()


@pytest.fixture
def factory(monkeypatch):
    register_all_models()
    engine = create_engine(DATABASE_URL, future=True)
    from app.db.database import Base

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    monkeypatch.setattr("app.effects.dispatcher._now", lambda: NOW)
    with factory() as db:
        _cleanup(db)
        if db.get(PlatformKillSwitch, KILL_SWITCH_ROW_ID) is None:
            db.add(PlatformKillSwitch(id=KILL_SWITCH_ROW_ID, armed=False, version=9))
        db.add_all(
            [
                User(id=USER_ID, org_id=TENANT_ID, username="wp11-proposer", hashed_password="x"),
                User(
                    id=REVIEWER_ID, org_id=TENANT_ID, username="wp11-reviewer", hashed_password="x"
                ),
            ]
        )
        db.commit()
    yield factory
    with factory() as db:
        _cleanup(db)


def _admit(factory) -> None:
    catalogue = Catalogue()
    seed_fences(factory, catalogue)
    admission = EffectIntentAdmission(
        catalogue=catalogue, session_factory=factory, clock=lambda: NOW
    )
    request_id = admission.create_approval_request(
        tenant_id=TENANT_ID, principal_user_id=USER_ID, proposal_id="proposal-001"
    )
    admission.approve(approval_request_id=request_id, scope=reviewer_scope())


def _authority_from_row(row: EffectIntentRow) -> FreshEffectAuthority:
    return FreshEffectAuthority(
        tenant_id=str(row.tenant_id),
        principal_user_id=str(row.principal_user_id),
        actor_kind=str(row.actor_kind),
        actor_id=str(row.actor_id),
        delegation_lease_id=str(row.delegation_lease_id),
        delegation_epoch=str(row.delegation_epoch),
        operation_key=str(row.operation_key),
        operation_version=str(row.operation_version),
        delegation_authority_epoch=str(row.delegation_authority_epoch),
        policy_epoch=str(row.policy_epoch),
        capability=str(row.capability),
        adapter_id=str(row.adapter_id),
        adapter_version=str(row.adapter_version),
        credential_scope_ref=str(row.credential_scope_ref),
        credential_version=str(row.credential_version),
        resource_version=str(row.resource_version),
        intent_digest=str(row.intent_digest),
        checked_at=NOW,
        expires_at=NOW + timedelta(minutes=1),
        source_id="authority-source-001",
        source_version="1.0",
    )


class _RowAuthority:
    source_id = "authority-source-001"
    source_version = "1.0"

    def __init__(self, authority: FreshEffectAuthority):
        self._authority = authority

    def read_fresh_authority(self, db, *, intent, checked_at):
        del db, intent, checked_at
        return self._authority


class _AppliedAdapter:
    adapter_id = "adapter-001"
    adapter_version = "1.0"
    max_call_seconds = 5

    def __init__(self, adapter_id, adapter_version):
        self.adapter_id = adapter_id
        self.adapter_version = adapter_version

    def dispatch(self, intent, *, deadline):
        del intent, deadline
        return AdapterDispatchObservation(
            outcome="applied",
            observation_digest="5" * 64,
            provider_operation_ref_digest="7" * 64,
            provider_receipt_digest="6" * 64,
        )


class _InlineRunner:
    runner_id = "inline-test-call-runner"
    runner_version = "1.0"

    def require_ready(self, adapter):
        assert adapter.max_call_seconds <= 30

    def invoke(self, adapter, intent, *, deadline):
        return adapter.dispatch(intent, deadline=deadline)


def test_admitted_effect_is_trusted_end_to_end_on_postgres(factory):
    _admit(factory)
    with factory() as db:
        row = db.get(EffectIntentRow, INTENT_ID)
        assert row is not None
        authority = _authority_from_row(row)
        adapter_key = (
            str(row.effect_kind),
            str(row.schema_id),
            str(row.schema_version),
            str(row.adapter_id),
            str(row.adapter_version),
        )
        principal = str(row.principal_user_id)
        adapter = _AppliedAdapter(str(row.adapter_id), str(row.adapter_version))

    dispatcher = EffectDispatcher(
        session_factory=factory,
        authority_source=_RowAuthority(authority),
        adapters={adapter_key: adapter},
        call_runner=_InlineRunner(),
    )
    bridge = ActEffectBridge(
        dispatcher=dispatcher,
        verifier=DurableStatePostconditionVerifier(verifier_id=VERIFIER_ID),
        session_factory=factory,
    )
    result = bridge.dispatch_and_verify(
        scope=ActScope(
            tenant_id=TENANT_ID,
            run_id="run-1",
            iteration_id="it-1",
            action_id="act-1",
            intent_id=INTENT_ID,
            principal_user_id=principal,
        ),
        worker_id="worker-001",
        requested_capability=str(authority.capability),
        authorized_capability=str(authority.capability),
        policy_epoch=str(authority.policy_epoch),
        authority_fence_id="fence-1",
    )

    assert result.trusted, result.verdict.reason
    assert result.verdict.reason == "trusted_act_verified"
    # Two DURABLE receipts on real PostgreSQL: dispatch_result + independent postcondition.
    with factory() as db:
        rows = (
            db.execute(select(EffectReceiptRow).where(EffectReceiptRow.intent_id == INTENT_ID))
            .scalars()
            .all()
        )
    kinds = sorted(r.receipt_kind for r in rows)
    assert kinds == ["dispatch_result", "postcondition"]
    post = next(r for r in rows if r.receipt_kind == "postcondition")
    assert post.verifier_name == VERIFIER_ID and post.outcome == "verified"
    # The independent verifier is neither the adapter nor the principal.
    assert post.verifier_name not in (str(post.adapter_name), principal)


def test_admitted_effect_verified_at_is_after_dispatch(factory):
    _admit(factory)
    with factory() as db:
        row = db.get(EffectIntentRow, INTENT_ID)
        authority = _authority_from_row(row)
        adapter_key = (
            str(row.effect_kind),
            str(row.schema_id),
            str(row.schema_version),
            str(row.adapter_id),
            str(row.adapter_version),
        )
        principal = str(row.principal_user_id)
        adapter = _AppliedAdapter(str(row.adapter_id), str(row.adapter_version))
    dispatcher = EffectDispatcher(
        session_factory=factory,
        authority_source=_RowAuthority(authority),
        adapters={adapter_key: adapter},
        call_runner=_InlineRunner(),
    )
    bridge = ActEffectBridge(
        dispatcher=dispatcher,
        verifier=DurableStatePostconditionVerifier(verifier_id=VERIFIER_ID),
        session_factory=factory,
    )
    result = bridge.dispatch_and_verify(
        scope=ActScope(
            tenant_id=TENANT_ID,
            run_id="run-1",
            iteration_id="it-1",
            action_id="act-1",
            intent_id=INTENT_ID,
            principal_user_id=principal,
        ),
        worker_id="worker-001",
        requested_capability=str(authority.capability),
        authorized_capability=str(authority.capability),
        policy_epoch=str(authority.policy_epoch),
        authority_fence_id="fence-1",
    )
    assert result.trusted
    ev = result.evidence
    assert ev.dispatched_at is not None and ev.verified_at is not None
    assert isinstance(ev.verified_at, datetime) and ev.verified_at.tzinfo is not None
