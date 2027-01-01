from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from app.db.model_registry import MODEL_MODULES

MIGRATION = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0072_durable_agent_goal_runs.py"
)


def _migration():
    spec = importlib.util.spec_from_file_location("_migration_0072_goal_runs", MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_0072_is_the_linear_successor_to_current_head() -> None:
    migration = _migration()
    assert migration.revision == "0072_durable_agent_goal_runs"
    assert migration.down_revision == "0071_youtab_chat_ep0_flag"


def test_0072_creates_payload_free_durable_journals(monkeypatch) -> None:
    migration = _migration()
    created: dict[str, tuple[object, ...]] = {}
    indexes: list[tuple[str, str]] = []

    monkeypatch.setattr(
        migration.op,
        "create_table",
        lambda name, *parts, **_kwargs: created.setdefault(name, parts),
    )
    monkeypatch.setattr(
        migration.op,
        "create_index",
        lambda name, table, *_args, **_kwargs: indexes.append((name, table)),
    )
    foreign_keys: list[str] = []
    monkeypatch.setattr(
        migration.op,
        "create_foreign_key",
        lambda name, *_args, **_kwargs: foreign_keys.append(name),
    )
    migration.upgrade()

    assert set(created) == {
        "agent_goal_runs",
        "agent_goal_attempts",
        "agent_goal_checkpoints",
        "agent_goal_evidence",
    }
    run_columns = {part.name for part in created["agent_goal_runs"] if hasattr(part, "name")}
    assert {"verified_marker", "verifier_receipt_id", "verifier_receipt_digest"} <= run_columns
    assert not ({"prompt", "response", "tool_input", "tool_output", "secret"} & run_columns)
    constraint_names = {
        part.name for parts in created.values() for part in parts if getattr(part, "name", None)
    }
    assert "ck_agent_goal_run_verified_success" in constraint_names
    assert "uq_agent_goal_run_principal_idempotency" in constraint_names
    assert "uq_agent_goal_run_principal_lease" in constraint_names
    assert len(indexes) == 5
    assert foreign_keys == ["fk_agent_goal_run_verified_receipt"]


def test_0072_downgrade_removes_children_before_parent(monkeypatch) -> None:
    migration = _migration()
    dropped: list[str] = []
    result = type("Result", (), {"scalar_one": lambda self: 0})()
    bind = type("Bind", (), {"execute": lambda self, _statement: result})()
    monkeypatch.setattr(migration.op, "get_bind", lambda: bind)
    monkeypatch.setattr(migration.op, "drop_index", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(migration.op, "drop_constraint", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(migration.op, "drop_table", dropped.append)

    migration.downgrade()

    assert dropped == [
        "agent_goal_evidence",
        "agent_goal_checkpoints",
        "agent_goal_attempts",
        "agent_goal_runs",
    ]


def test_0072_downgrade_refuses_to_destroy_durable_run_evidence(monkeypatch) -> None:
    migration = _migration()
    counts = iter((1, 0, 0, 0))
    result = type("Result", (), {"scalar_one": lambda self: next(counts)})()
    bind = type("Bind", (), {"execute": lambda self, _statement: result})()
    monkeypatch.setattr(migration.op, "get_bind", lambda: bind)

    with pytest.raises(RuntimeError, match="downgrade refused"):
        migration.downgrade()


def test_goal_models_are_in_the_canonical_registry() -> None:
    assert "app.agents.goal_db_models" in MODEL_MODULES
