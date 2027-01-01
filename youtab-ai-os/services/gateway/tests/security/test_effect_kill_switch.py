from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from app.db.kill_switch_models import PlatformKillSwitch
from app.security.effect_kill_switch import (
    EffectKillSwitchRefused,
    require_effect_execution_enabled,
)
from sqlalchemy import select
from sqlalchemy.dialects import postgresql


def _db_returning(row):
    db = MagicMock()
    db.query.return_value.filter.return_value.with_for_update.return_value.one_or_none.return_value = row
    return db


def test_disarmed_state_returns_version_bound_snapshot() -> None:
    row = MagicMock(armed=False, version=17)
    assert require_effect_execution_enabled(_db_returning(row)).version == 17


def test_shared_mode_requests_postgresql_read_lock() -> None:
    row = MagicMock(armed=False, version=17)
    db = _db_returning(row)

    require_effect_execution_enabled(db, lock_mode="shared")

    db.query.return_value.filter.return_value.with_for_update.assert_called_once_with(read=True)


def test_shared_lock_contract_compiles_to_postgresql_for_share() -> None:
    statement = select(PlatformKillSwitch).with_for_update(read=True)

    rendered = str(statement.compile(dialect=postgresql.dialect()))

    assert rendered.rstrip().endswith("FOR SHARE")


def test_armed_state_denies_effect_execution() -> None:
    with pytest.raises(EffectKillSwitchRefused, match="kill_switch_active"):
        require_effect_execution_enabled(_db_returning(MagicMock(armed=True, version=18)))


def test_missing_state_denies_effect_execution() -> None:
    with pytest.raises(EffectKillSwitchRefused, match="kill_switch_state_missing"):
        require_effect_execution_enabled(_db_returning(None))


def test_database_error_denies_effect_execution() -> None:
    db = MagicMock()
    db.query.side_effect = RuntimeError("database unavailable")
    with pytest.raises(EffectKillSwitchRefused, match="kill_switch_state_unavailable"):
        require_effect_execution_enabled(db)
