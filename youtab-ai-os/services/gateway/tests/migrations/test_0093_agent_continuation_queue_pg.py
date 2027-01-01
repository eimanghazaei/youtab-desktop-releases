"""Executable real-PostgreSQL lifecycle proof for migration 0093."""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext

_REQUIRED = os.environ.get("YOUTAB_REQUIRE_AGENT_CONTINUATION_MIGRATION_PG") == "1"
pytestmark = pytest.mark.skipif(
    not _REQUIRED,
    reason="0093 proof moves a dedicated real PostgreSQL database through the migration chain",
)

_GATEWAY = Path(__file__).resolve().parents[2]
_REVISION_0092 = "0092_private_ws_backfill"
_REVISION_0093 = "0093_agent_continuation_queue"


def _database_url() -> str:
    url = os.environ.get("AGENT_CONTINUATION_MIGRATION_TEST_DATABASE_URL", "")
    if not url.startswith(("postgresql://", "postgresql+psycopg2://")):
        pytest.fail("AGENT_CONTINUATION_MIGRATION_TEST_DATABASE_URL must be real PostgreSQL")
    return url


def _config(url: str) -> Config:
    config = Config(str(_GATEWAY / "alembic.ini"))
    config.set_main_option("script_location", str(_GATEWAY / "alembic"))
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config


def _revision(engine: sa.Engine) -> str | None:
    with engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision()


def _insert_0092_runs(engine: sa.Engine) -> dict[str, tuple[object, ...]]:
    now = datetime.now(UTC)
    tenant_id = f"0093-tenant-{uuid.uuid4().hex}"
    user_id = f"0093-user-{uuid.uuid4().hex}"
    states = ("queued", "running", "blocked", "failed")
    expected: dict[str, tuple[object, ...]] = {}
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "INSERT INTO users (id, org_id, username, hashed_password, role, permissions, "
                "active, must_change_password, email_verified, locked, failed_login_count, "
                "mfa_enabled, webauthn_policy) VALUES "
                "(:id, :tenant, :username, 'unused', 'viewer', CAST('[]' AS json), true, "
                "false, true, false, 0, false, 'webauthn_optional')"
            ),
            {"id": user_id, "tenant": tenant_id, "username": f"{user_id}@example.test"},
        )
        for index, state in enumerate(states, start=1):
            run_id = f"0093-run-{state}-{uuid.uuid4().hex}"
            authority_epoch = index + 10
            iterations = index
            cost = index * 101
            input_tokens = index * 103
            output_tokens = index * 107
            running = state == "running"
            terminal = state == "failed"
            connection.execute(
                sa.text(
                    "INSERT INTO agent_goal_runs ("
                    "id, tenant_id, user_id, goal_id, agent_id, delegation_lease_id, "
                    "delegation_issued_at, delegation_expires_at, authority_epoch, verifier_name, "
                    "verifier_version, verifier_policy_version, idempotency_key, goal_digest, "
                    "state, version, max_attempts, max_iterations, max_elapsed_seconds, "
                    "max_cost_microunits, max_input_tokens, max_output_tokens, attempts_started, "
                    "iterations_completed, cost_microunits, input_tokens, output_tokens, "
                    "parent_run_id, spawn_depth, grant_settled, lease_owner, lease_token, "
                    "lease_expires_at, heartbeat_at, blocked_reason_code, failure_code, "
                    "verified_marker, created_at, updated_at, terminal_at) VALUES ("
                    ":id, :tenant, :user, :goal, :agent, :lease, :issued, :expires, :epoch, "
                    "'migration-verifier', '1', '1', :idempotency, :digest, :state, 7, 5, 100, "
                    "3600, 1000000, 1000000, 1000000, 1, :iterations, :cost, :input, :output, "
                    "NULL, 0, false, :lease_owner, :lease_token, :lease_expires, :heartbeat, "
                    ":blocked, :failure, false, :created, :updated, :terminal)"
                ),
                {
                    "id": run_id,
                    "tenant": tenant_id,
                    "user": user_id,
                    "goal": f"goal-{state}",
                    "agent": f"agent-{state}",
                    "lease": f"lease-{state}-{uuid.uuid4().hex}",
                    "issued": now,
                    "expires": now + timedelta(hours=1),
                    "epoch": authority_epoch,
                    "idempotency": f"idempotency-{state}-{uuid.uuid4().hex}",
                    "digest": f"{index:x}" * 64,
                    "state": state,
                    "iterations": iterations,
                    "cost": cost,
                    "input": input_tokens,
                    "output": output_tokens,
                    "lease_owner": "0093-live-worker" if running else None,
                    "lease_token": uuid.uuid4().hex if running else None,
                    "lease_expires": now + timedelta(minutes=5) if running else None,
                    "heartbeat": now if running else None,
                    "blocked": "continuation_concurrency_capacity" if state == "blocked" else None,
                    "failure": "migration-fixture-terminal" if terminal else None,
                    "created": now - timedelta(minutes=index),
                    "updated": now,
                    "terminal": now if terminal else None,
                },
            )
            expected[run_id] = (
                state,
                authority_epoch,
                iterations,
                cost,
                input_tokens,
                output_tokens,
                "0093-live-worker" if running else None,
            )
    return expected


def _run_projection(engine: sa.Engine) -> dict[str, tuple[object, ...]]:
    with engine.connect() as connection:
        rows = connection.execute(
            sa.text(
                "SELECT id, state, authority_epoch, iterations_completed, cost_microunits, "
                "input_tokens, output_tokens, lease_owner FROM agent_goal_runs "
                "WHERE id LIKE '0093-run-%' ORDER BY id"
            )
        )
    return {str(row[0]): tuple(row[1:]) for row in rows}


def test_0093_real_chain_preserves_populated_runs_and_has_safe_rollback() -> None:
    url = _database_url()
    engine = sa.create_engine(url)
    config = _config(url)
    # CI supplies a disposable clone after its governed 0046 -> 0092 migration
    # chain has executed.  Requiring 0092 here prevents this proof from being
    # replaced with an ORM-current create_all/stamp/downgrade facsimile.
    assert _revision(engine) == _REVISION_0092
    with engine.connect() as connection:
        assert connection.execute(
            sa.text("SELECT to_regprocedure('refuse_memory_authority_mutation()')")
        ).scalar_one(), "0090 migration body did not execute"
    expected = _insert_0092_runs(engine)
    assert _run_projection(engine) == expected

    command.upgrade(config, _REVISION_0093)
    assert _revision(engine) == _REVISION_0093
    assert _run_projection(engine) == expected
    with engine.connect() as connection:
        assert (
            connection.execute(sa.text("SELECT count(*) FROM agent_goal_queue")).scalar_one() == 0
        )
        assert (
            connection.execute(
                sa.text("SELECT count(*) FROM agent_goal_iteration_work")
            ).scalar_one()
            == 0
        )

    # Empty 0093 operational tables are safely reversible and can be upgraded
    # again without altering the populated 0092 run projection.
    command.downgrade(config, _REVISION_0092)
    assert _revision(engine) == _REVISION_0092
    assert _run_projection(engine) == expected
    command.upgrade(config, _REVISION_0093)
    assert _revision(engine) == _REVISION_0093
    assert _run_projection(engine) == expected

    run_id = next(iter(expected))
    with engine.begin() as connection:
        identity = connection.execute(
            sa.text("SELECT tenant_id, user_id FROM agent_goal_runs WHERE id = :id"),
            {"id": run_id},
        ).one()
        connection.execute(
            sa.text(
                "INSERT INTO agent_goal_iteration_work (id, run_id, tenant_id, user_id, "
                "attempt_number, iteration_number, authority_epoch, state, effect_idempotency_key, "
                "reserved_cost_microunits, reserved_input_tokens, reserved_output_tokens, "
                "created_at, updated_at) VALUES (:work, :run, :tenant, :user, 1, 99, 11, "
                "'reserved', :effect_key, 1, 1, 1, now(), now())"
            ),
            {
                "work": f"work-{uuid.uuid4().hex}",
                "run": run_id,
                "tenant": identity.tenant_id,
                "user": identity.user_id,
                "effect_key": f"effect-{uuid.uuid4().hex}",
            },
        )

    with pytest.raises(RuntimeError, match="0093 downgrade refused"):
        command.downgrade(config, _REVISION_0092)
    assert _revision(engine) == _REVISION_0093
    assert _run_projection(engine) == expected
    engine.dispose()
