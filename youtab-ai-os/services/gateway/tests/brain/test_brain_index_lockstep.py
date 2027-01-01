"""ORM index names and migration index names must be identical.

Two code paths build this schema. Production runs the migration; the schema
bootstrap and the test fixtures run ``create_all`` from the ORM. If the two
disagree about an index *name*, both databases look correct and behave
identically — until a downgrade runs, at which point ``DROP INDEX
ix_brain_trace_run`` meets an index that ``create_all`` named
``ix_brain_trace_event_brain_run_id`` and the rollback dies half-applied.

That is not hypothetical: it is what CI's "expand, backfill, downgrade, and
re-upgrade" job hit on this migration's first run, because the columns
carried ``index=True`` while the migration named its indexes explicitly. This
guard fails at unit-test speed instead.
"""

from __future__ import annotations

import pathlib
import re

from app.db.brain_models import (
    TERMINAL_STEP_PREDICATE,
    BrainRun,
    BrainTraceEventRow,
)
from app.db.migration_graph import (
    migration_path_for_slug,
    revision_id_for_slug,
    script_directory,
    unique_head,
    verify_revision_is_reachable,
)

#: Located by slug, never by numeric prefix. A rebase that renumbers the
#: migration must not require an edit in this file.
_MIGRATION_SLUG = "simorgh_brain_runtime"
_GATEWAY_ROOT = pathlib.Path(__file__).resolve().parents[2]
_MIGRATION = migration_path_for_slug(_GATEWAY_ROOT, _MIGRATION_SLUG)
_SIMORGH_REVISION = revision_id_for_slug(_GATEWAY_ROOT, _MIGRATION_SLUG)


def _orm_index_names(model) -> set[str]:
    return {index.name for index in model.__table__.indexes}


def _migration_index_names(direction: str) -> set[str]:
    """Index names created (or dropped) by the migration.

    Parsed rather than executed: running the migration needs a live Alembic
    context and a database, and the thing under test is the name, not the DDL.
    """

    source = _MIGRATION.read_text(encoding="utf-8")
    body = source.split(f"def {direction}()", 1)[1]
    if direction == "upgrade":
        body = body.split("def downgrade()", 1)[0]
    pattern = (
        r'op\.create_index\(\s*"([a-z_]+)"'
        if direction == "upgrade"
        else r'op\.drop_index\(\s*"([a-z_]+)"'
    )
    return set(re.findall(pattern, body))


def test_brain_run_orm_indexes_match_the_migration():
    created = _migration_index_names("upgrade")
    assert _orm_index_names(BrainRun) <= created
    assert _orm_index_names(BrainRun) == {
        name for name in created if name.startswith("ix_brain_run_")
    }


def test_brain_trace_orm_indexes_match_the_migration():
    created = _migration_index_names("upgrade")
    assert _orm_index_names(BrainTraceEventRow) == {
        name for name in created if "brain_trace" in name
    }


def test_the_one_terminal_event_index_exists_on_both_sides():
    """The database-level guarantee that a run has one terminal event.

    Application guards close the common case; this index is what holds when a
    second process, a retry or a future caller gets it wrong.
    """

    assert "ux_brain_trace_one_terminal" in _orm_index_names(BrainTraceEventRow)
    assert "ux_brain_trace_one_terminal" in _migration_index_names("upgrade")


def test_the_partial_index_predicate_is_identical_on_both_sides():
    """A predicate that differs between ORM and migration is drift.

    `alembic check` compares the rendered DDL, so a whitespace or quoting
    difference here fails the gate rather than being harmless.
    """

    index = next(
        i for i in BrainTraceEventRow.__table__.indexes if i.name == "ux_brain_trace_one_terminal"
    )
    for dialect in ("postgresql_where", "sqlite_where"):
        assert str(index.dialect_options[dialect.split("_")[0]]["where"]) == (
            TERMINAL_STEP_PREDICATE
        )

    source = _MIGRATION.read_text(encoding="utf-8")
    assert f'_TERMINAL_STEP_PREDICATE: str = "{TERMINAL_STEP_PREDICATE}"' in source
    assert "postgresql_where=sa.text(_TERMINAL_STEP_PREDICATE)" in source
    assert "sqlite_where=sa.text(_TERMINAL_STEP_PREDICATE)" in source


def test_every_created_index_is_dropped_on_downgrade():
    """A rollback that leaves an index behind blocks the next re-upgrade."""

    assert _migration_index_names("upgrade") == _migration_index_names("downgrade")


def test_the_outcome_check_constraint_exists_on_both_sides():
    """The same lockstep, for constraints.

    ``alembic check`` autogenerates against a live database. A CHECK the
    migration creates but the ORM does not declare shows up as a pending
    ``remove_constraint`` operation and fails the drift gate — which is exactly
    what CI reported before this was added.
    """

    orm_checks = {c.name for c in BrainRun.__table__.constraints if c.name is not None}
    assert "ck_brain_run_outcome" in orm_checks

    source = _MIGRATION.read_text(encoding="utf-8")
    assert 'name="ck_brain_run_outcome"' in source


def test_the_check_constraint_text_matches_the_migration():
    """Same predicate on both sides, or the drift gate sees a modification."""

    check = next(c for c in BrainRun.__table__.constraints if c.name == "ck_brain_run_outcome")
    rendered = str(check.sqltext)
    for outcome in ("completed", "degraded", "failed", "refused"):
        assert f"'{outcome}'" in rendered
    assert "outcome IS NULL" in rendered


def test_no_brain_column_declares_an_implicit_index():
    """``index=True`` is what produced the mismatch; it must not come back.

    SQLAlchemy derives ``ix_<table>_<column>`` from it, which will never match
    a hand-named migration index. Declaring indexes in ``__table_args__`` keeps
    one list of names for both build paths.
    """

    for model in (BrainRun, BrainTraceEventRow):
        for column in model.__table__.columns:
            assert column.index in (None, False), (
                f"{model.__tablename__}.{column.name} uses index=True; declare "
                "it in __table_args__ with the migration's name instead"
            )


def test_the_migration_graph_has_exactly_one_head():
    """Two heads make `alembic upgrade head` ambiguous and CI fails outright.

    Repo-wide in effect, but it lives here because this migration caused it:
    CP-01 numbered itself 0055 off 0054, and while it was in review PR #236
    merged its own 0055 off the same parent. Both files were valid on their own
    and every unit test passed; the only symptom was
    `Multiple heads are present; please specify a single target revision` from
    the PostgreSQL job, after a full CI cycle.

    `tests/ops/test_migration_ancestry.py` does not catch this — it passed with
    both heads present — so the next branch that lands a migration alongside
    another would pay the same cycle.
    """

    assert unique_head(script_directory(_GATEWAY_ROOT))


def test_this_migration_is_reachable_from_the_single_head():
    """Ours is integrated into the graph — not necessarily the newest in it.

    The earlier version of this test asserted that our revision *was* the
    head. That is true only until somebody else lands a migration, at which
    point a correct `0057` turns the Brain suite red inside a merge-gating
    job for a reason that has nothing to do with the Brain. Reachability is
    the property that actually matters and it keeps holding afterwards.

    The revision id is read from the migration module, so renumbering during a
    rebase needs no edit here.
    """

    verify_revision_is_reachable(script_directory(_GATEWAY_ROOT), _SIMORGH_REVISION)


def test_no_test_hardcodes_the_simorgh_revision_id():
    """The revision id has exactly one source: the migration module.

    Without this, the literal creeps back into a test during the next rebase
    and reintroduces the coupling the two tests above just removed.
    """

    # Scans for the *real* revision id. Synthetic ids inside the guard's own
    # temp-graph fixtures are not coupling — they describe throwaway graphs
    # that exist to prove the guard rejects a fork.
    offenders = [
        path.name
        for path in sorted(pathlib.Path(__file__).resolve().parent.glob("*.py"))
        if _SIMORGH_REVISION in path.read_text(encoding="utf-8")
    ]

    assert not offenders, (
        f"these tests hardcode the Simorgh revision id ({_SIMORGH_REVISION}) "
        f"instead of deriving it via revision_id_for_slug(): {offenders}"
    )
