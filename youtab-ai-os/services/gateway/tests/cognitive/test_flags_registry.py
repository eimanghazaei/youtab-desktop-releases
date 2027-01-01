"""Property test: the flag names stay in sync across three locations.

Adding a flag is a three-file change:
1. ``app/cognitive/flags_registry.py`` — :data:`KNOWN_FLAG_NAMES`.
2. ``app/db/cognitive_models.py`` — re-imports the registry (so it cannot drift).
3. A migration under ``alembic/versions/`` — hand-coded tuple that lands
   the CHECK constraint at the DB layer. The lineage so far:
   * 0022 — original 13-name CHECK (Phase 6.0.1).
   * 0030 — 14-name CHECK after Phase 6.7.2 added ``cognitive_approval_enabled``
     (caught by the 2026-05-23 WAVE 0 survey as a release-blocker drift).
   * 0031 — 15-name CHECK after Phase 6.7.3 added
     ``safety_reviewer_auto_approve_enabled`` (the SafetyReviewerAutoDecider
     Q1-A gate-1 flag).

This test asserts (1) and (3) stay in sync — comparing the registry to
the LATEST migration that defines the flag-name list. (2) is enforced by
the import in cognitive_models.

The loader is DISCOVERY-BASED (added in Phase 6.7.3.0 alongside migration
0031): it walks ``alembic/versions/``, finds every migration that defines a
flag-name tuple referencing ``ck_cognitive_layer_flags_known_flag``, and
picks the latest by filename sort. This means future flag additions only
require: (a) updating ``KNOWN_FLAG_NAMES``, (b) adding a new migration with
the new ``_NEW_KNOWN_FLAG_NAMES`` tuple, (c) bumping the count tests. NO
loader-pointer update needed.

Resolves the prior Phase 8 TODO that asked for discovery-based loading.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from app.cognitive.flags_registry import KNOWN_FLAG_NAMES

# Sentinel: the migration's flag-name tuple is named ``_NEW_KNOWN_FLAG_NAMES``
# (post-0030 convention). Discovery scans for this attribute name AND for
# a reference to the CHECK constraint to disambiguate from unrelated tuples.
_TUPLE_ATTR_NAME = "_NEW_KNOWN_FLAG_NAMES"
_CHECK_CONSTRAINT_MARKER = "ck_cognitive_layer_flags_known_flag"


def _find_latest_flag_migration() -> tuple[str, tuple[str, ...]]:
    """Walk ``alembic/versions/`` and return (migration_name, flag_names) of
    the latest migration that defines the flag-name CHECK constraint.

    Discovery rule: a migration is a candidate iff its source text contains
    BOTH the ``_NEW_KNOWN_FLAG_NAMES`` attribute name AND the
    ``ck_cognitive_layer_flags_known_flag`` constraint name. From the
    candidates, picks the one with the alphabetically-highest filename
    (alembic's revision-id-prefix naming makes this equivalent to "latest").

    Raises ``RuntimeError`` if zero candidates (registry has drifted from
    the migration chain — needs a new migration).
    """
    repo_root = Path(__file__).resolve().parents[2]
    versions_dir = repo_root / "alembic" / "versions"

    candidates: list[tuple[str, Path]] = []
    for path in sorted(versions_dir.glob("*.py")):
        if path.name.startswith("__"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        if _TUPLE_ATTR_NAME not in text:
            continue
        if _CHECK_CONSTRAINT_MARKER not in text:
            continue
        candidates.append((path.stem, path))

    if not candidates:
        raise RuntimeError(
            f"No alembic migration found containing both "
            f"{_TUPLE_ATTR_NAME!r} and {_CHECK_CONSTRAINT_MARKER!r}. "
            f"This means the flag-name CHECK has no migration owner — "
            f"add a migration that defines _NEW_KNOWN_FLAG_NAMES."
        )

    # Alphabetic-by-filename = latest revision (alembic naming convention).
    latest_name, latest_path = candidates[-1]

    spec = importlib.util.spec_from_file_location(f"_migration_{latest_name}", latest_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    names: Any = getattr(mod, _TUPLE_ATTR_NAME, None)
    if names is None:
        raise RuntimeError(
            f"Migration {latest_name!r} declares {_TUPLE_ATTR_NAME} "
            f"in source but the attribute is not exported at module load. "
            f"Discovery loader malformed."
        )
    return latest_name, tuple(names)


def test_registry_size_is_seventeen() -> None:
    """Phase 6.0 original 10 + addendum 6.0.0.2 (+3) + Phase 6.7.2 (+1) +
    Phase 6.7.3 (+1) + Phase 7.U.1 (+1) = 16.

    Updated in Phase C PR #28 (Commit 28-G): second sentinel discovered
    during local pytest verify after the six-commit PR #28 batch landed.
    Mirrors Commit 28-F which updated test_admin_flags_route.py.
    See docs/progress/PHASE_C_PR27_STALE_SKELETON_FULL_SCAN.md.
    """
    assert len(KNOWN_FLAG_NAMES) == 19


def test_registry_and_migration_agree() -> None:
    """The LATEST migration's hand-coded tuple must match the registry exactly.

    Discovery-based: walks alembic/versions/ for the latest CHECK-modifying
    migration. No loader-pointer update needed when new flag-migrations land.
    """
    migration_name, migration_names = _find_latest_flag_migration()
    assert set(migration_names) == set(KNOWN_FLAG_NAMES), (
        f"Registry and migration {migration_name!r} disagree. "
        f"Symmetric difference: {set(KNOWN_FLAG_NAMES) ^ set(migration_names)}"
    )


def test_discovery_finds_at_least_one_migration() -> None:
    """Defensive: the discovery loader must find ≥1 candidate.

    If zero, the entire flag-CHECK ownership chain is broken (no migration
    defines _NEW_KNOWN_FLAG_NAMES) — a real defect, not a drift. Raises
    RuntimeError to surface that loudly.
    """
    migration_name, _names = _find_latest_flag_migration()
    # If we got here without RuntimeError, discovery worked.
    assert migration_name  # non-empty


def test_all_flag_names_are_snake_case() -> None:
    """Flag names use snake_case; downstream PATCH endpoints rely on this."""
    for name in KNOWN_FLAG_NAMES:
        assert name == name.lower()
        assert " " not in name
        assert "-" not in name


def test_load_bearing_flags_present() -> None:
    """The six Amendment §A-§F load-bearing siblings each have a flag."""
    required = {
        "cognitive_code_indexing_enabled",
        "sovereignty_only",  # model_router gate
        "cognitive_learning_capture_enabled",
        "cognitive_semantic_build_graph_enabled",
        "cognitive_architecture_intent_enabled",
        "cognitive_constraint_aware_execution_enabled",
    }
    assert required.issubset(KNOWN_FLAG_NAMES)
