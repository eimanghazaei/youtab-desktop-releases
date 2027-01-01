from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

MIGRATION = (
    Path(__file__).resolve().parents[2]
    / "alembic"
    / "versions"
    / "0080_canonical_effect_intent_admission.py"
)


def migration():
    spec = importlib.util.spec_from_file_location("_migration_0080", MIGRATION)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _result(value: int):
    return type("Result", (), {"scalar_one": lambda self: value})()


def test_0080_is_linear_and_installs_canonical_approval_boundary(monkeypatch) -> None:
    item = migration()
    created: dict[str, tuple[object, ...]] = {}
    calls: list[tuple[str, str]] = []
    sql: list[str] = []
    bind = type("Bind", (), {"execute": lambda self, _statement: _result(0)})()
    monkeypatch.setattr(item.op, "get_bind", lambda: bind)
    monkeypatch.setattr(
        item.op, "create_table", lambda name, *parts, **_kw: created.setdefault(name, parts)
    )
    monkeypatch.setattr(item.op, "create_index", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(item.op, "add_column", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(item.op, "alter_column", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(item.op, "drop_index", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(item.op, "drop_constraint", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        item.op,
        "create_unique_constraint",
        lambda name, table, *_args, **_kwargs: calls.append((name, table)),
    )
    monkeypatch.setattr(
        item.op,
        "create_check_constraint",
        lambda name, table, *_args, **_kwargs: calls.append((name, table)),
    )
    monkeypatch.setattr(
        item.op,
        "create_foreign_key",
        lambda name, table, *_args, **_kwargs: calls.append((name, table)),
    )
    monkeypatch.setattr(item.op, "execute", lambda statement: sql.append(str(statement)))

    item.upgrade()

    assert item.revision == "0080_effect_intent_admission"
    assert item.down_revision == "0079_effect_dispatch_fencing"
    assert set(created) == {
        "effect_authority_fences",
        "effect_approval_requests",
        "effect_approval_consumptions",
    }
    request_columns = {
        part.name for part in created["effect_approval_requests"] if hasattr(part, "name")
    }
    assert {
        "draft_payload",
        "intent_digest",
        "policy_epoch",
        "delegation_authority_epoch",
        "reviewer_authority_epoch",
        "authorization_kind",
        "machine_authority_id",
        "reviewer_role_ids",
        "reviewer_user_ids",
    } <= request_columns
    assert ("fk_effect_intent_canonical_approval", "effect_intents") in calls
    assert ("ck_effect_intent_approval_shape", "effect_intents") in calls
    trigger_sql = " ".join(sql)
    assert "effect_approval_requests is retained immutable evidence" in trigger_sql
    assert "effect_approval_consumptions is retained immutable evidence" in trigger_sql
    assert "effect authority fence updates must advance monotonically" in trigger_sql


def test_0080_upgrade_refuses_legacy_or_unreconstructable_intents(monkeypatch) -> None:
    item = migration()
    bind = type("Bind", (), {"execute": lambda self, _statement: _result(1)})()
    monkeypatch.setattr(item.op, "get_bind", lambda: bind)
    with pytest.raises(RuntimeError, match="cannot be backfilled"):
        item.upgrade()


def test_0080_downgrade_refuses_retained_authority_evidence(monkeypatch) -> None:
    item = migration()
    bind = type("Bind", (), {"execute": lambda self, _statement: _result(1)})()
    monkeypatch.setattr(item.op, "get_bind", lambda: bind)
    with pytest.raises(RuntimeError, match="must be retained"):
        item.downgrade()


def test_0080_models_match_new_tables_and_exact_foreign_keys() -> None:
    from app.effects.db_models import (
        EffectApprovalConsumptionRow,
        EffectApprovalRequestRow,
        EffectAuthorityFenceRow,
        EffectIntentRow,
    )

    tables = (
        EffectAuthorityFenceRow,
        EffectApprovalRequestRow,
        EffectApprovalConsumptionRow,
        EffectIntentRow,
    )
    constraints = {
        constraint.name for table in tables for constraint in table.__table__.constraints
    }
    assert {
        "fk_effect_approval_consumption_exact_request",
        "fk_effect_intent_canonical_approval",
        "uq_effect_approval_consumption_once",
        "uq_effect_intent_consumption_once",
        "ck_effect_intent_approval_shape",
    } <= constraints
    assert "fk_effect_intent_exact_approval" not in constraints
    approval_shape = next(
        constraint
        for constraint in EffectIntentRow.__table__.constraints
        if constraint.name == "ck_effect_intent_approval_shape"
    )
    assert "approval_required = true" in str(approval_shape.sqltext)
    assert "approval_required = false" not in str(approval_shape.sqltext)
    intent_fk = next(
        constraint
        for constraint in EffectIntentRow.__table__.constraints
        if constraint.name == "fk_effect_intent_canonical_approval"
    )
    local_remote = {(element.parent.name, element.column.name) for element in intent_fk.elements}
    assert ("id", "intent_id") in local_remote
    assert ("approval_consumption_id", "id") in local_remote
    assert ("approval_request_id", "approval_request_id") in local_remote
