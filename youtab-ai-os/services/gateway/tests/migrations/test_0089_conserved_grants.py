from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

MIGRATION = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0089_conserved_grants.py"
)


def _migration():
    spec = importlib.util.spec_from_file_location("_migration_0078_grants", MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_0078_is_the_linear_successor_to_the_typed_effect_journal_head() -> None:
    migration = _migration()
    assert migration.revision == "0089_conserved_grants"
    # Relinearized into the CP-02 single chain: parent is the shared-enforcement
    # migration, not main's 0077 head it was originally authored above.
    assert migration.down_revision == "0088_shared_durable_enforcement"


def test_0078_upgrade_adds_lineage_columns_and_widens_the_state_domain(monkeypatch) -> None:
    migration = _migration()
    added: list[tuple[str, str]] = []
    checks: dict[str, str] = {}
    fks: list[str] = []
    indexes: list[str] = []
    dropped_checks: list[str] = []

    monkeypatch.setattr(
        migration.op, "add_column", lambda table, col, **_k: added.append((table, col.name))
    )
    monkeypatch.setattr(
        migration.op,
        "create_check_constraint",
        lambda name, table, expr, **_k: checks.__setitem__(name, expr),
    )
    monkeypatch.setattr(
        migration.op,
        "drop_constraint",
        lambda name, table, **_k: dropped_checks.append(name),
    )
    monkeypatch.setattr(
        migration.op, "create_foreign_key", lambda name, *_a, **_k: fks.append(name)
    )
    monkeypatch.setattr(migration.op, "create_index", lambda name, *_a, **_k: indexes.append(name))
    migration.upgrade()

    assert {name for _t, name in added} == {"parent_run_id", "spawn_depth", "grant_settled"}
    # The state domain and terminal-time equivalence are re-created to admit 'orphaned'.
    assert "orphaned" in checks["ck_agent_goal_run_state"]
    assert "orphaned" in checks["ck_agent_goal_run_terminal_time"]
    assert "ck_agent_goal_run_state" in dropped_checks
    assert "ck_agent_goal_run_terminal_time" in dropped_checks
    # Lineage is well-founded and self-referential integrity is enforced.
    assert "ck_agent_goal_run_lineage" in checks
    assert "ck_agent_goal_run_not_self_parent" in checks
    assert fks == ["fk_agent_goal_run_parent_identity"]
    assert indexes == ["ix_agent_goal_run_parent"]


def test_0078_downgrade_refuses_to_strand_delegation_lineage(monkeypatch) -> None:
    migration = _migration()
    # One child row still exists: dropping the columns would strand its share.
    result = type("R", (), {"scalar_one": lambda self: 1})()
    bind = type("B", (), {"execute": lambda self, _s: result})()
    monkeypatch.setattr(migration.op, "get_bind", lambda: bind)

    with pytest.raises(RuntimeError, match="downgrade refused"):
        migration.downgrade()


def test_0078_downgrade_restores_the_original_state_domain(monkeypatch) -> None:
    migration = _migration()
    result = type("R", (), {"scalar_one": lambda self: 0})()  # no lineage left
    bind = type("B", (), {"execute": lambda self, _s: result})()
    monkeypatch.setattr(migration.op, "get_bind", lambda: bind)

    dropped_cols: list[str] = []
    recreated: dict[str, str] = {}
    monkeypatch.setattr(migration.op, "get_bind", lambda: bind)
    monkeypatch.setattr(migration.op, "drop_index", lambda *_a, **_k: None)
    monkeypatch.setattr(migration.op, "drop_constraint", lambda *_a, **_k: None)
    monkeypatch.setattr(
        migration.op,
        "create_check_constraint",
        lambda name, table, expr, **_k: recreated.__setitem__(name, expr),
    )
    monkeypatch.setattr(migration.op, "drop_column", lambda _t, col, **_k: dropped_cols.append(col))
    migration.downgrade()

    assert dropped_cols == ["grant_settled", "spawn_depth", "parent_run_id"]
    # The restored domains are the WP-10 originals — 'orphaned' is gone again.
    assert "orphaned" not in recreated["ck_agent_goal_run_state"]
    assert "orphaned" not in recreated["ck_agent_goal_run_terminal_time"]
