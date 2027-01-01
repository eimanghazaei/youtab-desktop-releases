"""add a durable claim lease and enforce one VoiceCall per agent task

Revision ID: 0059_agent_call_claim_lease
Revises: 0058_per_account_tenants

Legacy releases allowed repeated execution of one AgentCallTask. Before adding
DB uniqueness, detach all but the newest linked VoiceCall while preserving the
original task link in provenance. Call, billing, recording, and audit rows are
never deleted. Ownership inconsistencies abort the transactional migration for
manual investigation rather than guessing across tenant/user boundaries.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import sqlalchemy as sa

from alembic import op

# Migration graph tooling imports revisions from the repository root, where the
# gateway's ``app`` package is intentionally not importable. Load the shared,
# dependency-free planner by file so the graph remains readable while migration
# execution and behavioral tests still use the exact same implementation.
_planner_path = Path(__file__).resolve().parents[2] / "app/db/migration_safety.py"
_planner_spec = spec_from_file_location("agent_call_migration_safety", _planner_path)
if _planner_spec is None or _planner_spec.loader is None:  # pragma: no cover
    raise RuntimeError("unable to load agent-call migration safety planner")
_planner = module_from_spec(_planner_spec)
_planner_spec.loader.exec_module(_planner)
plan_legacy_duplicate_detachments = _planner.plan_legacy_duplicate_detachments
plan_legacy_duplicate_restore = _planner.plan_legacy_duplicate_restore
validate_no_reserved_migration_provenance = (
    _planner.validate_no_reserved_migration_provenance
)

revision = "0059_agent_call_claim_lease"
down_revision = "0058_per_account_tenants"
branch_labels = None
depends_on = None

_MARKER_REVISION = revision

_voice_calls = sa.table(
    "voice_calls",
    sa.column("id", sa.String()),
    sa.column("tenant_id", sa.String()),
    sa.column("user_id", sa.String()),
    sa.column("agent_call_task_id", sa.String()),
    sa.column("started_at", sa.DateTime(timezone=True)),
    sa.column("provenance", sa.JSON()),
)
_agent_call_tasks = sa.table(
    "agent_call_tasks",
    sa.column("id", sa.String()),
    sa.column("org_id", sa.String()),
    sa.column("user_id", sa.String()),
)


def _validate_reserved_provenance_is_absent(bind) -> None:
    calls = list(
        bind.execute(
            sa.select(_voice_calls.c.id, _voice_calls.c.provenance)
        ).mappings()
    )
    validate_no_reserved_migration_provenance(calls)


def _reconcile_legacy_duplicate_task_links(bind) -> None:
    duplicate_task_ids = list(
        bind.execute(
            sa.select(_voice_calls.c.agent_call_task_id)
            .where(_voice_calls.c.agent_call_task_id.is_not(None))
            .group_by(_voice_calls.c.agent_call_task_id)
            .having(sa.func.count() > 1)
        ).scalars()
    )

    for task_id in duplicate_task_ids:
        calls = list(
            bind.execute(
                sa.select(
                    _voice_calls.c.id,
                    _voice_calls.c.tenant_id,
                    _voice_calls.c.user_id,
                    _voice_calls.c.provenance,
                )
                .where(_voice_calls.c.agent_call_task_id == task_id)
                .order_by(_voice_calls.c.started_at.desc(), _voice_calls.c.id.desc())
            ).mappings()
        )
        task = (
            bind.execute(
                sa.select(
                    _agent_call_tasks.c.org_id,
                    _agent_call_tasks.c.user_id,
                ).where(_agent_call_tasks.c.id == task_id)
            )
            .mappings()
            .one_or_none()
        )

        task_owner = None if task is None else (task["org_id"], task["user_id"])
        updates = plan_legacy_duplicate_detachments(
            calls=calls,
            task_id=task_id,
            task_owner=task_owner,
            revision=_MARKER_REVISION,
        )
        for update in updates:
            bind.execute(
                sa.update(_voice_calls)
                .where(_voice_calls.c.id == update["id"])
                .values(
                    agent_call_task_id=update["agent_call_task_id"],
                    provenance=update["provenance"],
                )
            )


def _restore_legacy_duplicate_task_links(bind) -> None:
    calls = list(
        bind.execute(
            sa.select(
                _voice_calls.c.id,
                _voice_calls.c.agent_call_task_id,
                _voice_calls.c.provenance,
            )
        ).mappings()
    )
    for call in calls:
        restore = plan_legacy_duplicate_restore(call=call, revision=_MARKER_REVISION)
        if restore is None:
            continue
        bind.execute(
            sa.update(_voice_calls)
            .where(_voice_calls.c.id == restore["id"])
            .values(
                agent_call_task_id=restore["agent_call_task_id"],
                provenance=restore["provenance"],
            )
        )


def upgrade() -> None:
    op.add_column(
        "agent_call_tasks",
        sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True),
    )
    _validate_reserved_provenance_is_absent(op.get_bind())
    _reconcile_legacy_duplicate_task_links(op.get_bind())
    op.create_index(
        "uq_voice_calls_agent_call_task_id",
        "voice_calls",
        ["agent_call_task_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("uq_voice_calls_agent_call_task_id", table_name="voice_calls")
    _restore_legacy_duplicate_task_links(op.get_bind())
    op.drop_column("agent_call_tasks", "claimed_at")
