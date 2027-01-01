from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

MIGRATION = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0091_memory_delete_authority.py"
)


def _migration():
    spec = importlib.util.spec_from_file_location("_migration_0091", MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _capture_replaced_domains(monkeypatch, migration) -> tuple[list[str], dict[str, str]]:
    dropped: list[str] = []
    created: dict[str, str] = {}
    monkeypatch.setattr(
        migration.op,
        "drop_constraint",
        lambda name, table, **_kwargs: dropped.append(f"{table}.{name}"),
    )
    monkeypatch.setattr(
        migration.op,
        "create_check_constraint",
        lambda name, table, expression, **_kwargs: created.__setitem__(
            f"{table}.{name}", expression
        ),
    )
    return dropped, created


def test_0091_is_linear_and_adds_delete_authority_and_refusal_evidence(monkeypatch) -> None:
    migration = _migration()
    dropped, created = _capture_replaced_domains(monkeypatch, migration)
    added: list[str] = []
    monkeypatch.setattr(
        migration.op,
        "add_column",
        lambda table, column: added.append(f"{table}.{column.name}"),
    )

    migration.upgrade()

    assert migration.revision == "0091_memory_delete_authority"
    assert migration.down_revision == "0090_memory_authority"
    assert dropped == [
        "memory_authority_decisions.ck_memory_authority_operation",
        "memory_authority_decisions.ck_memory_authority_purpose",
    ]
    assert set(dropped) == {
        "memory_authority_decisions.ck_memory_authority_operation",
        "memory_authority_decisions.ck_memory_authority_purpose",
    }
    assert set(dropped).issubset(created)
    assert "'delete'" in created[dropped[0]]
    assert "'lifecycle'" in created[dropped[1]]
    assert added == ["memory_outbox.refused_at", "memory_outbox.refusal_reason"]
    assert "memory_outbox.ck_memory_outbox_refusal_evidence_complete" in created
    assert "memory_outbox.ck_memory_outbox_delivery_or_refusal" in created


def test_0091_downgrade_refuses_retained_delete_authority_evidence(monkeypatch) -> None:
    migration = _migration()
    statements: list[str] = []
    result = type("Result", (), {"scalar_one": lambda self: 1})()
    bind = type(
        "Bind",
        (),
        {"execute": lambda self, statement: (statements.append(str(statement)) or result)},
    )()
    monkeypatch.setattr(migration.op, "get_bind", lambda: bind)
    monkeypatch.setattr(
        migration.op,
        "drop_constraint",
        lambda *_args, **_kwargs: pytest.fail("refusal must precede constraint changes"),
    )

    with pytest.raises(RuntimeError, match="retained Memory lifecycle-delete authority"):
        migration.downgrade()

    assert len(statements) == 1
    assert "operation = 'delete'" in statements[0]
    assert "purpose = 'lifecycle'" in statements[0]


def test_0091_downgrade_refuses_retained_outbox_refusal_evidence(monkeypatch) -> None:
    migration = _migration()
    statements: list[str] = []
    counts = iter((0, 1))

    class Result:
        def scalar_one(self):
            return next(counts)

    bind = type(
        "Bind",
        (),
        {"execute": lambda self, statement: (statements.append(str(statement)) or Result())},
    )()
    monkeypatch.setattr(migration.op, "get_bind", lambda: bind)
    monkeypatch.setattr(
        migration.op,
        "drop_constraint",
        lambda *_args, **_kwargs: pytest.fail("refusal must precede schema changes"),
    )

    with pytest.raises(RuntimeError, match="retained Memory outbox refusal evidence"):
        migration.downgrade()

    assert len(statements) == 2
    assert "refused_at IS NOT NULL" in statements[1]


def test_0091_empty_downgrade_restores_0090_domains(monkeypatch) -> None:
    migration = _migration()
    result = type("Result", (), {"scalar_one": lambda self: 0})()
    bind = type("Bind", (), {"execute": lambda self, _statement: result})()
    monkeypatch.setattr(migration.op, "get_bind", lambda: bind)
    dropped, created = _capture_replaced_domains(monkeypatch, migration)
    dropped_columns: list[str] = []
    monkeypatch.setattr(
        migration.op,
        "drop_column",
        lambda table, column: dropped_columns.append(f"{table}.{column}"),
    )

    migration.downgrade()

    operation_key = "memory_authority_decisions.ck_memory_authority_operation"
    purpose_key = "memory_authority_decisions.ck_memory_authority_purpose"
    assert "'delete'" not in created[operation_key]
    assert "'lifecycle'" not in created[purpose_key]
    assert "'write'" in created[operation_key]
    assert "'reflect'" in created[operation_key]
    assert "'legacy_unresolved'" in created[purpose_key]
    assert dropped_columns == [
        "memory_outbox.refusal_reason",
        "memory_outbox.refused_at",
    ]
