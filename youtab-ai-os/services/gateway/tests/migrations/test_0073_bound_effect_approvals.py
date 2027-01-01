from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

MIGRATION = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0073_bound_effect_approvals.py"
)


def _migration():
    spec = importlib.util.spec_from_file_location("_migration_0073", MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_0073_follows_durable_agent_runtime() -> None:
    migration = _migration()
    assert migration.revision == "0073_bound_effect_approvals"
    assert migration.down_revision == "0072_durable_agent_goal_runs"


def test_0073_named_constraints_match_orm_bootstrap_schema() -> None:
    """Keep create_all -> stamp head -> downgrade safe in the CI/production topology."""
    from app.db.cognitive_loop_models import ApprovalDecisionRow, LoopCheckpointRow

    checkpoint_constraints = {item.name for item in LoopCheckpointRow.__table__.constraints}
    decision_constraints = {item.name for item in ApprovalDecisionRow.__table__.constraints}

    assert "ck_loop_checkpoint_effect_binding" in checkpoint_constraints
    assert "uq_loop_checkpoint_tenant_identity" in checkpoint_constraints
    assert "ck_approval_decision_effect_binding" in decision_constraints
    assert "fk_approval_decision_checkpoint_tenant" in decision_constraints


def test_0073_adds_binding_identity_and_terminal_guards(monkeypatch) -> None:
    migration = _migration()
    columns: list[tuple[str, str]] = []
    constraints: list[str] = []
    indexes: list[str] = []
    result = type("Result", (), {"scalar_one": lambda self: 0})()
    bind = type("Bind", (), {"execute": lambda self, _statement: result})()
    monkeypatch.setattr(migration.op, "get_bind", lambda: bind)
    monkeypatch.setattr(
        migration.op,
        "add_column",
        lambda table, column: columns.append((table, column.name)),
    )
    monkeypatch.setattr(
        migration.op,
        "create_check_constraint",
        lambda name, *_args, **_kwargs: constraints.append(name),
    )
    monkeypatch.setattr(
        migration.op,
        "create_unique_constraint",
        lambda name, *_args, **_kwargs: constraints.append(name),
    )
    monkeypatch.setattr(migration.op, "drop_constraint", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        migration.op,
        "create_foreign_key",
        lambda name, *_args, **_kwargs: constraints.append(name),
    )
    monkeypatch.setattr(
        migration.op,
        "create_index",
        lambda name, *_args, **_kwargs: indexes.append(name),
    )
    migration.upgrade()
    assert ("loop_checkpoint", "effect_digest") in columns
    assert ("loop_checkpoint", "policy_epoch") in columns
    assert ("approval_decision", "decided_by_user_id") in columns
    assert "fk_approval_decision_checkpoint_tenant" in constraints
    assert "ux_approval_decision_one_terminal_per_checkpoint" in indexes


def test_0073_downgrade_refuses_bound_evidence(monkeypatch) -> None:
    migration = _migration()
    result = type("Result", (), {"scalar_one": lambda self: 1})()
    bind = type("Bind", (), {"execute": lambda self, _statement: result})()
    monkeypatch.setattr(migration.op, "get_bind", lambda: bind)
    with pytest.raises(RuntimeError, match="downgrade refused"):
        migration.downgrade()


def test_0073_upgrade_refuses_legacy_authority_conflicts(monkeypatch) -> None:
    migration = _migration()
    results = iter((1, 0))
    bind = type(
        "Bind",
        (),
        {
            "execute": lambda self, _statement: type(
                "Result", (), {"scalar_one": lambda self: next(results)}
            )()
        },
    )()
    monkeypatch.setattr(migration.op, "get_bind", lambda: bind)
    monkeypatch.setattr(migration.op, "add_column", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(migration.op, "create_check_constraint", lambda *_args, **_kwargs: None)
    with pytest.raises(RuntimeError, match="upgrade refused"):
        migration.upgrade()
