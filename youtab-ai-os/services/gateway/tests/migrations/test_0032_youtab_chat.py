"""Unit tests for migration 0032 (youtab_chat Layer 1 tables) and
migration 0033 (flags CHECK extension adding ``youtab_chat_enabled``).

The full schema exercise lives in scripts/ops/dry_run_0032_on_vps.sh
(VPS sandbox), scripts/ops/dry_run_0033_on_vps.sh, and the operator's
prove-local Docker Desktop cycle. This file holds the LIGHTWEIGHT
smoke tests that pytest can run without a live Postgres:

* Migration modules import cleanly + have correct revision/down_revision.
* Role values tuple matches between migration 0032 + ORM (three-way
  lockstep guard).
* Migration 0033's new flag list is a strict superset of the old, with
  ``youtab_chat_enabled`` as the single added element.
* Migration 0033's new flag list matches
  ``app.cognitive.flags_registry.KNOWN_FLAG_NAMES``.

The DB-level proofs (composite-FK rejects mismatched tenant_id,
role-CHECK rejects 'admin', UNIQUE rejects duplicate (thread_id,
sequence), CASCADE on parent delete) are exercised by the dry-run
scripts on a real Postgres-16 sandbox + the operator's prove-local
cycle. Recreating those in pytest with SQLite would test the wrong
engine.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


# Path math (anchored on this file's location):
#   __file__                       = .../services/gateway/tests/migrations/test_0032_youtab_chat.py
#   parents[0] = migrations/        parents[1] = tests/
#   parents[2] = gateway/  ← we want alembic/versions/ INSIDE this dir
#   parents[3] = services/  (DO NOT use — off-by-one, points at the wrong dir)
_VERSIONS_DIR = Path(__file__).resolve().parents[2] / "alembic" / "versions"

# Fail-loud at IMPORT time if the path is wrong (catches off-by-one
# parents[N] mistakes immediately, instead of failing later with a
# confusing FileNotFoundError inside individual test bodies).
assert _VERSIONS_DIR.is_dir(), (
    f"alembic versions directory not found: {_VERSIONS_DIR} -- "
    f"check parents[N] math in this file"
)

_MIGRATION_0032 = _VERSIONS_DIR / "0032_youtab_chat_layer1_tables.py"
_MIGRATION_0033 = _VERSIONS_DIR / "0033_flags_youtab_chat_enabled.py"
assert _MIGRATION_0032.is_file(), f"migration 0032 not found: {_MIGRATION_0032}"
assert _MIGRATION_0033.is_file(), f"migration 0033 not found: {_MIGRATION_0033}"


def _import_migration(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Migration 0032 -- youtab_chat Layer 1 tables.
# ---------------------------------------------------------------------------


def test_migration_0032_imports_cleanly() -> None:
    mod = _import_migration(_MIGRATION_0032, "_mig_0032")
    assert mod.revision == "0032_youtab_chat_layer1_tables"
    assert mod.down_revision == "0031_flags_safety_reviewer_auto"
    assert mod.branch_labels is None
    assert mod.depends_on is None


def test_migration_0032_role_values_sorted_and_canonical() -> None:
    mod = _import_migration(_MIGRATION_0032, "_mig_0032_role")
    assert mod._ROLE_VALUES == ("assistant", "system", "user")
    # Sorted output is stable across re-runs.
    assert mod._role_check_expression() == ("role IN ('assistant', 'system', 'user')")


def test_migration_0032_role_values_match_orm() -> None:
    """Three-way lockstep: migration's _ROLE_VALUES matches ORM."""
    from app.youtab_chat.orm import _ROLE_VALUES as orm_role_values

    mod = _import_migration(_MIGRATION_0032, "_mig_0032_role_orm")
    assert mod._ROLE_VALUES == orm_role_values


def test_migration_0032_has_upgrade_and_downgrade() -> None:
    mod = _import_migration(_MIGRATION_0032, "_mig_0032_funcs")
    assert callable(mod.upgrade)
    assert callable(mod.downgrade)


# ---------------------------------------------------------------------------
# Migration 0033 -- flags CHECK extension.
# ---------------------------------------------------------------------------


def test_migration_0033_imports_cleanly() -> None:
    mod = _import_migration(_MIGRATION_0033, "_mig_0033")
    assert mod.revision == "0033_flags_youtab_chat_enabled"
    assert mod.down_revision == "0032_youtab_chat_layer1_tables"


def test_migration_0033_adds_exactly_youtab_chat_enabled() -> None:
    mod = _import_migration(_MIGRATION_0033, "_mig_0033_flag")
    new = set(mod._NEW_KNOWN_FLAG_NAMES)
    old = set(mod._OLD_KNOWN_FLAG_NAMES)
    # New set is strict superset of old (data-safety property).
    assert old.issubset(new)
    # Exactly one new element added: youtab_chat_enabled.
    assert (new - old) == {"youtab_chat_enabled"}
    # And it's not in the old set.
    assert "youtab_chat_enabled" not in old


def test_migration_0033_mirrors_runtime_registry() -> None:
    """Adding youtab_chat_enabled to KNOWN_FLAG_NAMES is the three-way
    lockstep enforced by tests/cognitive/test_flags_registry.py. We
    additionally check the same equality here so the 7.U.1 contract
    is covered alongside the migration-shape tests.
    """
    from app.cognitive.flags_registry import KNOWN_FLAG_NAMES

    mod = _import_migration(_MIGRATION_0033, "_mig_0033_registry")
    # 0033 is a historical schema record, not a mirror that should be edited
    # whenever a later flag lands.  Its set must remain a subset of the current
    # registry; the latest flag migration owns current equality.
    assert set(mod._NEW_KNOWN_FLAG_NAMES).issubset(KNOWN_FLAG_NAMES)
    assert set(KNOWN_FLAG_NAMES) - set(mod._NEW_KNOWN_FLAG_NAMES) == {"youtab_chat_ep0_enabled"}
    assert "youtab_chat_enabled" in KNOWN_FLAG_NAMES


def test_migration_0033_has_upgrade_and_downgrade() -> None:
    mod = _import_migration(_MIGRATION_0033, "_mig_0033_funcs")
    assert callable(mod.upgrade)
    assert callable(mod.downgrade)


# ---------------------------------------------------------------------------
# Cross-migration sanity.
# ---------------------------------------------------------------------------


def test_revision_ids_fit_alembic_version_column() -> None:
    """Phase 6.7.x lesson (commit 8a6dab1 -- hotfix 6.7.2.x): alembic
    revision IDs must fit in the alembic_version.version_num VARCHAR(32)
    column. Both 0032 and 0033 are well under the 32-char limit.
    """
    mod_0032 = _import_migration(_MIGRATION_0032, "_mig_0032_revid")
    mod_0033 = _import_migration(_MIGRATION_0033, "_mig_0033_revid")
    assert len(mod_0032.revision) <= 32, mod_0032.revision
    assert len(mod_0033.revision) <= 32, mod_0033.revision
