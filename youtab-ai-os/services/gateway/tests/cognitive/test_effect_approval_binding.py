from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
import re

from app.cognitive.constraint_aware_execution.models import ConstraintEnvelope, ExecutableAction
from app.cognitive.loop._checkpoint import approval_effect_digest
from app.cognitive.loop._approval import _has_actionable_effect_binding
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.cognitive_loop_models import LoopCheckpointRow


def _digest(*, payload: dict, epoch: str = "policy-7", user: str = "u-1") -> str:
    return approval_effect_digest(
        action=ExecutableAction(
            action_id="action-1",
            tenant_id="tenant-1",
            action_kind="outbound_message",
            payload=payload,
        ),
        envelope=ConstraintEnvelope(
            envelope_id="envelope-1",
            tenant_id="tenant-1",
            policy_epoch=epoch,
            traceable_to="policy:test",
            composed_at=datetime(2026, 8, 18, tzinfo=UTC),
        ),
        scope=TenantScope(tenant_id="tenant-1", user_id=user),
    )


def test_effect_digest_is_canonical_across_mapping_order() -> None:
    assert _digest(payload={"a": 1, "b": 2}) == _digest(payload={"b": 2, "a": 1})


def test_effect_digest_changes_with_exact_arguments_policy_or_actor() -> None:
    baseline = _digest(payload={"target": "one"})
    assert baseline != _digest(payload={"target": "two"})
    assert baseline != _digest(payload={"target": "one"}, epoch="policy-8")
    assert baseline != _digest(payload={"target": "one"}, user="u-2")


def test_new_digest_is_domain_separated_while_historical_shape_remains_compatible() -> None:
    action = ExecutableAction(
        action_id="action-1",
        tenant_id="tenant-1",
        action_kind="outbound_message",
        payload={"target": "one"},
    )
    envelope = ConstraintEnvelope(
        envelope_id="envelope-1",
        tenant_id="tenant-1",
        policy_epoch="policy-7",
        traceable_to="policy:test",
        composed_at=datetime(2026, 8, 18, tzinfo=UTC),
    )
    scope = TenantScope(tenant_id="tenant-1", user_id="u-1")
    historical_payload = {
        "action": action.model_dump(mode="json"),
        "envelope": envelope.model_dump(mode="json"),
        "tenant_id": scope.tenant_id,
        "user_id": scope.user_id,
    }
    historical = hashlib.sha256(
        json.dumps(historical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    current = approval_effect_digest(action=action, envelope=envelope, scope=scope)

    assert current != historical
    assert re.fullmatch(r"[0-9a-f]{64}", current)
    assert re.fullmatch(r"[0-9a-f]{64}", historical)


def test_bound_legacy_checkpoint_without_proven_actor_is_not_actionable() -> None:
    checkpoint = LoopCheckpointRow(
        effect_digest="a" * 64,
        policy_epoch="policy-7",
        actor_user_id=None,
    )
    assert not _has_actionable_effect_binding(checkpoint)
