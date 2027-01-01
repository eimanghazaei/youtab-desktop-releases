from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

MIGRATION = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0079_effect_dispatch_fencing.py"
)


def migration():
    spec = importlib.util.spec_from_file_location("_migration_0079", MIGRATION)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_0079_is_linear_and_installs_dispatch_fences(monkeypatch) -> None:
    item = migration()
    calls: list[tuple[str, str]] = []
    sql: list[str] = []
    empty = type("Result", (), {"scalar_one": lambda self: 0})()
    bind = type("Bind", (), {"execute": lambda self, _statement: empty})()
    monkeypatch.setattr(item.op, "get_bind", lambda: bind)
    monkeypatch.setattr(item.op, "add_column", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        item.op,
        "create_unique_constraint",
        lambda name, table, *_args, **_kwargs: calls.append((name, table)),
    )
    monkeypatch.setattr(
        item.op,
        "create_index",
        lambda name, table, *_args, **_kwargs: calls.append((name, table)),
    )
    monkeypatch.setattr(
        item.op,
        "create_foreign_key",
        lambda name, table, *_args, **_kwargs: calls.append((name, table)),
    )
    monkeypatch.setattr(
        item.op,
        "create_check_constraint",
        lambda name, table, *_args, **_kwargs: calls.append((name, table)),
    )
    monkeypatch.setattr(item.op, "drop_constraint", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(item.op, "execute", lambda statement: sql.append(str(statement)))

    item.upgrade()

    assert item.revision == "0079_effect_dispatch_fencing"
    assert item.down_revision == "0078_superadmin_control_records"
    assert {
        ("uq_effect_intent_adapter_identity", "effect_intents"),
        ("ux_effect_intent_approval_once", "effect_intents"),
        ("fk_effect_receipt_exact_adapter", "effect_receipts"),
        ("ck_effect_attempt_closed_dispatch_resolved", "effect_attempts"),
        ("ck_effect_receipt_provider_operation_digest", "effect_receipts"),
        ("ck_effect_receipt_observation_digest", "effect_receipts"),
    } <= set(calls)
    trigger = " ".join(sql)
    assert "dispatch watermark is immutable" in trigger
    assert "state transition is not monotonic" in trigger
    assert "NEW.claim_version" in trigger
    assert "NEW.lease_token" in trigger


def test_0079_downgrade_refuses_fenced_evidence(monkeypatch) -> None:
    item = migration()
    result = type("Result", (), {"scalar_one": lambda self: 1})()
    bind = type("Bind", (), {"execute": lambda self, _statement: result})()
    monkeypatch.setattr(item.op, "get_bind", lambda: bind)
    with pytest.raises(RuntimeError, match="fenced effect evidence"):
        item.downgrade()


def test_0079_upgrade_refuses_unreconstructable_legacy_receipts(monkeypatch) -> None:
    item = migration()
    result = type("Result", (), {"scalar_one": lambda self: 1})()
    bind = type("Bind", (), {"execute": lambda self, _statement: result})()
    monkeypatch.setattr(item.op, "get_bind", lambda: bind)
    with pytest.raises(RuntimeError, match="lack reconstructable observation evidence"):
        item.upgrade()
