"""Static guards for the corrective WP-A-04 database migration.

The blocking CI migration job supplies the real PostgreSQL downgrade/upgrade
round trip.  These tests guard revision topology and the required migrate and
rollback operations even in lightweight test environments.
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

_MIGRATION = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0044_chat_lifecycle_runtime.py"
)


def _module():
    """Import the migration directly without starting Alembic."""

    spec = importlib.util.spec_from_file_location("_migration_0044", _MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_0044_revision_is_linear_and_fits_alembic_column() -> None:
    """The corrective migration follows 0043 and uses a safe revision width."""

    migration = _module()
    assert migration.revision == "0044_chat_lifecycle_runtime"
    assert migration.down_revision == "0043_oauth_flow_state"
    assert len(migration.revision) <= 32


def test_0044_upgrade_backfills_existing_message_stream_and_cursor() -> None:
    """Migration code includes both shared-stream and last-sequence backfills."""

    source = inspect.getsource(_module().upgrade)
    assert "INSERT INTO youtab_chat_stream_event" in source
    assert "FROM youtab_chat_message" in source
    assert "UPDATE youtab_chat_thread SET last_sequence" in source
    assert "schema_version = 2" in source


def test_0044_downgrade_removes_only_additive_runtime_schema() -> None:
    """Rollback drops new lifecycle substrate but never legacy Chat tables."""

    source = inspect.getsource(_module().downgrade)
    assert 'op.drop_table("youtab_chat_lifecycle_event")' in source
    assert 'op.drop_table("youtab_chat_stream_event")' in source
    assert 'op.drop_table("youtab_chat_message")' not in source
    assert 'op.drop_table("youtab_chat_thread")' not in source
