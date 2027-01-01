"""Ops-tooling guard -- every dry_run_*.sh MUST source _dry_run_helpers.sh
and call the fail-loud schema-load primitives.

Provenance: defect uncovered 2026-05-24 running migration 0031 dry-run on
VPS. The harness silently swallowed psql errors (no ON_ERROR_STOP=1) and
let a partial schema-load cascade into a misleading UndefinedTable. Root-
cause fixed via shared helper. This test prevents the defect-class from
recurring: any new dry_run_*.sh that forgets to source the helper or call
the fail-loud schema-load primitive fails CI.

See ``docs/progress/PHASE_06_7_GUARDS_AND_DEFECTS.md`` §7 for the full
defect record. See ``docs/ops/PRE_PUSH_CHECKLIST.md`` for the operator-
side gate that mirrors this mechanical guard.

Scripts grandfathered out of the discipline (Phase 8 backlog cleanup task,
optional cosmetic -- these scripts already shipped their migrations to
production, no longer run, retrofitting has no production benefit):
* 0021-0029: shipped before the discipline existed.

The guard already protects all FUTURE scripts via the non-grandfathered
parametrization below. The grandfather list shrinks whenever someone does
the optional Phase 8 cleanup, or never (it's harmless either way since
those scripts don't run).
"""

from __future__ import annotations

from pathlib import Path

import pytest


_REPO_ROOT = Path(__file__).resolve().parents[4]
_OPS_DIR = _REPO_ROOT / "scripts" / "ops"
_HELPER = "_dry_run_helpers.sh"

# Scripts that PRE-DATE the helper discipline. Phase 8 backlog cleanup task
# (optional, cosmetic) may retrofit them, or they may stay as-is forever --
# they don't run anymore and their migrations already shipped. DO NOT add
# new scripts to this list. The discipline is: every new dry_run_*.sh MUST
# source the helper; this list shrinks over time, never grows.
_GRANDFATHERED: frozenset[str] = frozenset(
    {
        "dry_run_0021_on_vps.sh",
        "dry_run_0022_on_vps.sh",
        "dry_run_0023_on_vps.sh",
        "dry_run_0024_on_vps.sh",
        "dry_run_0025_on_vps.sh",
        "dry_run_0026_on_vps.sh",
        "dry_run_0027_on_vps.sh",
        "dry_run_0028_on_vps.sh",
        "dry_run_0029_on_vps.sh",
    }
)


def _dry_run_scripts() -> list[Path]:
    return sorted(_OPS_DIR.glob("dry_run_*.sh"))


def test_helper_file_exists() -> None:
    """The shared helper itself must be present (the guard is meaningless
    without the helper it enforces)."""
    helper_path = _OPS_DIR / _HELPER
    assert helper_path.is_file(), (
        f"Shared dry-run helper missing at {helper_path}. "
        f"This is the foundation of the fail-loud dry-run discipline; "
        f"its absence indicates a partial revert."
    )


def test_helper_defines_required_functions() -> None:
    """The two primitives every dry-run script depends on must be defined
    in the helper. If either is renamed or removed, downstream scripts
    break with a runtime error -- catch it here instead.
    """
    text = (_OPS_DIR / _HELPER).read_text(encoding="utf-8")
    assert "load_production_schema_or_die()" in text, (
        "Helper missing load_production_schema_or_die -- every dry_run_*.sh "
        "calls this for fail-loud schema loading."
    )
    assert "assert_table_exists()" in text, (
        "Helper missing assert_table_exists -- every dry_run_*.sh calls "
        "this for post-load defense-in-depth."
    )
    assert "ON_ERROR_STOP=1" in text, (
        "Helper missing ON_ERROR_STOP=1 in its psql invocation -- without "
        "this, psql swallows individual SQL errors and the whole purpose "
        "of the helper is defeated. This is the original defect."
    )


@pytest.mark.parametrize(
    "script_path",
    [p for p in _dry_run_scripts() if p.name not in _GRANDFATHERED],
    ids=lambda p: p.name,
)
def test_dry_run_script_sources_helper(script_path: Path) -> None:
    """Every non-grandfathered dry_run_*.sh MUST source _dry_run_helpers.sh.

    Catches the failure mode where a future contributor copy-pastes an
    older dry-run script as a template and forgets to source the helper.
    The script would then have the original silent-load defect
    re-introduced.
    """
    text = script_path.read_text(encoding="utf-8")
    assert _HELPER in text, (
        f"{script_path.name} does NOT source {_HELPER}. "
        f"Every new dry_run_*.sh MUST source the shared helper and call "
        f"load_production_schema_or_die + assert_table_exists at the "
        f"schema-load step. See docs/progress/PHASE_06_7_GUARDS_AND_DEFECTS.md "
        f"section 7 for the defect record and required pattern."
    )


@pytest.mark.parametrize(
    "script_path",
    [p for p in _dry_run_scripts() if p.name not in _GRANDFATHERED],
    ids=lambda p: p.name,
)
def test_dry_run_script_calls_fail_loud_load(script_path: Path) -> None:
    """Every non-grandfathered dry_run_*.sh MUST CALL load_production_schema_or_die.

    Sourcing the helper isn't enough -- the script must actually invoke
    the fail-loud primitive (and NOT the old bare ``cat ... | psql``
    pattern).
    """
    text = script_path.read_text(encoding="utf-8")
    assert "load_production_schema_or_die" in text, (
        f"{script_path.name} sources the helper but does NOT call "
        f"load_production_schema_or_die. The bare 'cat ... | psql' pattern "
        f"swallows errors silently and re-introduces the original defect. "
        f"Use the helper primitive."
    )


@pytest.mark.parametrize(
    "script_path",
    [p for p in _dry_run_scripts() if p.name not in _GRANDFATHERED],
    ids=lambda p: p.name,
)
def test_dry_run_script_no_bare_psql_schema_load(script_path: Path) -> None:
    """Defense in depth: non-grandfathered scripts MUST NOT bypass the helper
    by piping SCHEMA_DUMP through psql without ON_ERROR_STOP=1.

    Caveat: this is a string-match test, not a full bash parse. A script
    that uses psql for an unrelated purpose (e.g. seeding test rows,
    querying mid-run) is fine -- only the specific schema-load pattern is
    forbidden. The check passes if the script EITHER uses
    load_production_schema_or_die (helper-based) OR explicitly passes
    ON_ERROR_STOP=1 (manual fail-loud).
    """
    text = script_path.read_text(encoding="utf-8")
    if "${SCHEMA_DUMP}" not in text and "$SCHEMA_DUMP" not in text:
        # Script doesn't reference SCHEMA_DUMP at all -- nothing to check.
        return
    has_helper_call = "load_production_schema_or_die" in text
    has_on_error_stop = "ON_ERROR_STOP=1" in text
    assert has_helper_call or has_on_error_stop, (
        f"{script_path.name} references SCHEMA_DUMP and invokes psql "
        f"but does NOT use load_production_schema_or_die helper AND "
        f"does NOT pass ON_ERROR_STOP=1. This re-introduces the silent-"
        f"load defect. Use the helper."
    )
