from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

MIGRATION = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0077_typed_effect_journal.py"
)


def migration():
    spec = importlib.util.spec_from_file_location("_migration_0077", MIGRATION)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_0077_is_linear_successor_to_current_head() -> None:
    item = migration()
    assert item.revision == "0077_typed_effect_journal"
    assert item.down_revision == "0076_no_implicit_plan_price"


def test_0077_creates_payload_free_journal_and_exact_approval_fk(monkeypatch) -> None:
    item = migration()
    created: dict[str, tuple[object, ...]] = {}
    foreign_keys: list[str] = []
    monkeypatch.setattr(item.op, "add_column", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(item.op, "drop_constraint", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(item.op, "create_check_constraint", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(item.op, "create_unique_constraint", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        item.op, "create_table", lambda name, *parts, **_kwargs: created.setdefault(name, parts)
    )
    monkeypatch.setattr(item.op, "create_index", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        item.op, "create_foreign_key", lambda name, *_args, **_kwargs: foreign_keys.append(name)
    )
    monkeypatch.setattr(item.op, "execute", lambda *_args, **_kwargs: None)
    item.upgrade()
    assert set(created) == {
        "effect_intents",
        "effect_attempts",
        "effect_receipts",
        "effect_compensations",
    }
    columns = {part.name for part in created["effect_intents"] if hasattr(part, "name")}
    assert {
        "intent_digest",
        "authority_epoch",
        "policy_epoch",
        "approval_effect_digest",
        "credential_scope_ref",
    } <= columns
    assert not {"payload", "credential", "prompt", "response", "tool_output"} & columns
    intent_constraints = {
        part.name for part in created["effect_intents"] if getattr(part, "name", None)
    }
    assert "fk_effect_intent_exact_approval" in intent_constraints
    assert "ck_effect_intent_approval_shape" in intent_constraints
    assert foreign_keys == [
        "fk_effect_attempt_compensation_tenant",
        "fk_effect_attempt_terminal_receipt",
    ]


def test_0077_constraint_names_match_orm() -> None:
    from app.effects.db_models import (
        EffectAttemptRow,
        EffectCompensationRow,
        EffectIntentRow,
        EffectReceiptRow,
    )

    tables = (EffectIntentRow, EffectAttemptRow, EffectReceiptRow, EffectCompensationRow)
    names = {constraint.name for row in tables for constraint in row.__table__.constraints}
    assert {
        "ck_effect_intent_approval_shape",
        "ck_effect_attempt_dispatch_watermark",
        "fk_effect_attempt_terminal_receipt",
        "ck_effect_receipt_kind_outcome",
        "ck_effect_compensation_reversibility",
    } <= names


def test_0077_downgrade_refuses_retained_evidence(monkeypatch) -> None:
    item = migration()
    result = type("Result", (), {"scalar_one": lambda self: 1})()
    bind = type("Bind", (), {"execute": lambda self, _statement: result})()
    monkeypatch.setattr(item.op, "get_bind", lambda: bind)
    with pytest.raises(RuntimeError, match="retained effect evidence"):
        item.downgrade()


def test_0077_downgrade_refuses_bound_approval_authority_evidence(monkeypatch) -> None:
    item = migration()
    results = iter(
        [
            type("Result", (), {"scalar_one": lambda self: 0})(),
            type("Result", (), {"scalar_one": lambda self: 1})(),
        ]
    )
    bind = type("Bind", (), {"execute": lambda self, _statement: next(results)})()
    monkeypatch.setattr(item.op, "get_bind", lambda: bind)
    with pytest.raises(RuntimeError, match="approval authority evidence"):
        item.downgrade()
