from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from app.db.mfa_recovery_models import MfaRecoveryNotificationOutbox

MIGRATION = (
    Path(__file__).resolve().parents[2]
    / "alembic"
    / "versions"
    / "0081_mfa_recovery_notification_outbox.py"
)


def migration():
    spec = importlib.util.spec_from_file_location("_migration_0081", MIGRATION)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_0081_is_linear_and_installs_durable_outbox(monkeypatch) -> None:
    item = migration()
    tables: list[str] = []
    indexes: list[tuple[str, str]] = []
    constraints: list[tuple[str, str]] = []
    sql: list[str] = []
    monkeypatch.setattr(
        item.op,
        "create_table",
        lambda name, *_args, **_kwargs: tables.append(name),
    )
    monkeypatch.setattr(
        item.op,
        "create_index",
        lambda name, table, *_args, **_kwargs: indexes.append((name, table)),
    )
    monkeypatch.setattr(
        item.op,
        "create_unique_constraint",
        lambda name, table, *_args, **_kwargs: constraints.append((name, table)),
    )
    monkeypatch.setattr(item.op, "execute", lambda statement: sql.append(str(statement)))

    item.upgrade()

    assert item.revision == "0081_mfa_recovery_outbox"
    assert item.down_revision == "0080_effect_intent_admission"
    assert tables == ["mfa_recovery_notification_outbox"]
    assert indexes == [
        (
            "ix_mfa_recovery_notification_tenant_status",
            "mfa_recovery_notification_outbox",
        )
    ]
    assert constraints == [("uq_mfa_recovery_request_tenant_target", "mfa_recovery_requests")]
    trigger = " ".join(sql)
    assert "MFA recovery notification identity is immutable" in trigger
    assert "MFA recovery notification transition is not monotonic" in trigger
    assert "MFA recovery notification evidence is immutable" in trigger
    assert str(item.MFA_RECOVERY_NOTIFICATION_TRIGGER_DDL) in trigger


def test_0081_indexes_match_the_orm_contract() -> None:
    # Keep Alembic's drift gate deterministic: tenant/status is the only
    # non-unique lookup index required by the recovery delivery path.
    assert {
        (index.name, tuple(column.name for column in index.columns))
        for index in MfaRecoveryNotificationOutbox.__table__.indexes
    } == {
        (
            "ix_mfa_recovery_notification_tenant_status",
            ("org_id", "target_user_id", "status"),
        )
    }


def test_0081_downgrade_refuses_retained_notification_evidence(monkeypatch) -> None:
    item = migration()
    result = type("Result", (), {"scalar_one": lambda self: 1})()
    bind = type("Bind", (), {"execute": lambda self, _statement: result})()
    monkeypatch.setattr(item.op, "get_bind", lambda: bind)
    with pytest.raises(RuntimeError, match="notification evidence is retained"):
        item.downgrade()
