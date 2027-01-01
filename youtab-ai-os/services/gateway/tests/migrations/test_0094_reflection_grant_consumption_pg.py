"""Real-PostgreSQL proof for canonical C 0093 -> D 0094."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext

_REQUIRED = os.environ.get("YOUTAB_REQUIRE_REFLECTION_LEDGER_MIGRATION_PG") == "1"
pytestmark = pytest.mark.skipif(
    not _REQUIRED,
    reason="0094 proof mutates a dedicated real PostgreSQL database",
)

_GATEWAY = Path(__file__).resolve().parents[2]
_REVISION_0093 = "0093_agent_continuation_queue"
_REVISION_0094 = "0094_reflection_grant_consumption"


def _database_url() -> str:
    url = os.environ.get("REFLECTION_LEDGER_MIGRATION_TEST_DATABASE_URL", "")
    if not url.startswith(("postgresql://", "postgresql+psycopg2://")):
        pytest.fail("REFLECTION_LEDGER_MIGRATION_TEST_DATABASE_URL must be real PostgreSQL")
    return url


def _config(url: str) -> Config:
    config = Config(str(_GATEWAY / "alembic.ini"))
    config.set_main_option("script_location", str(_GATEWAY / "alembic"))
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config


def _revision(engine: sa.Engine) -> str | None:
    with engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision()


def _version_width(engine: sa.Engine) -> int:
    with engine.connect() as connection:
        return int(
            connection.execute(
                sa.text(
                    "SELECT character_maximum_length FROM information_schema.columns "
                    "WHERE table_schema = current_schema() "
                    "AND table_name = 'alembic_version' AND column_name = 'version_num'"
                )
            ).scalar_one()
        )


def test_0094_widens_revision_storage_and_retains_consumption_evidence() -> None:
    url = _database_url()
    engine = sa.create_engine(url)
    config = _config(url)

    assert _revision(engine) == _REVISION_0093
    assert _version_width(engine) == 32
    with engine.connect() as connection:
        assert connection.execute(sa.text("SELECT to_regclass('agent_goal_queue')")).scalar_one()

    command.upgrade(config, _REVISION_0094)
    assert _revision(engine) == _REVISION_0094
    assert _version_width(engine) == 64

    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "INSERT INTO memory_reflection_grant_consumptions ("
                "cursor_digest, tenant_id, authorization_id, request_digest, status, "
                "execution_phase, execution_owner, lease_expires_at) VALUES ("
                ":digest, 'tenant-0094', 'authorization-0094', :request_digest, "
                "'processing', 'claimed', 'migration-proof', now() + interval '1 minute')"
            ),
            {"digest": "a" * 64, "request_digest": "b" * 64},
        )

    with pytest.raises(RuntimeError, match="0094 downgrade refused"):
        command.downgrade(config, _REVISION_0093)
    assert _revision(engine) == _REVISION_0094
    assert _version_width(engine) == 64
    engine.dispose()
