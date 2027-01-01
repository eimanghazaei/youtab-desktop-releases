"""Three-way lockstep: enum ↔ ORM constant ↔ migration CHECK.

The same discipline ``cognitive_loop_models`` already uses. Without it, adding
a fifth ``BrainOutcome`` compiles, passes every unit test, and then fails at
runtime against a CHECK constraint that nobody remembered to widen — in
production, on the first turn that hits the new state.

The migration is read as text rather than imported: importing it would pull in
Alembic's op context, and the constraint is what has to match, not the module.
"""

from __future__ import annotations

import pathlib
import re

from app.brain.contracts import BrainOutcome
from app.db.brain_models import BRAIN_OUTCOMES
from app.db.migration_graph import (
    migration_path_for_slug,
    revision_id_for_slug,
    script_directory,
)

_GATEWAY_ROOT = pathlib.Path(__file__).resolve().parents[2]
_MIGRATION_SLUG = "simorgh_brain_runtime"
_MIGRATION = migration_path_for_slug(_GATEWAY_ROOT, _MIGRATION_SLUG)


def _migration_outcomes() -> tuple[str, ...]:
    source = _MIGRATION.read_text(encoding="utf-8")
    match = re.search(r"_OUTCOMES:\s*tuple\[str, \.\.\.\]\s*=\s*\(([^)]*)\)", source)
    assert match, "the migration no longer declares _OUTCOMES — update this guard"
    return tuple(re.findall(r'"([a-z_]+)"', match.group(1)))


def test_enum_and_orm_constant_agree():
    assert {o.value for o in BrainOutcome} == set(BRAIN_OUTCOMES)


def test_orm_constant_and_migration_check_agree():
    assert set(BRAIN_OUTCOMES) == set(_migration_outcomes())


def test_all_three_agree():
    """The assertion that actually protects the deployment."""

    assert {o.value for o in BrainOutcome} == set(BRAIN_OUTCOMES) == set(_migration_outcomes())


def test_the_migration_allows_an_in_flight_turn_to_have_no_outcome():
    """An open run has ``outcome IS NULL``; the CHECK must permit it.

    Without the NULL branch, opening a run before inference — the thing that
    makes an interrupted turn discoverable — would violate the constraint on
    insert.
    """

    source = _MIGRATION.read_text(encoding="utf-8")
    assert "outcome IS NULL OR outcome IN" in source


def test_the_migration_declares_the_expected_revision_chain():
    """Pinned to the revision id, not to a hard-coded parent.

    The parent was `0054_agent_call_billing_exempt` until PR #236 landed its own
    0055 off the same commit and produced two alembic heads. Asserting a
    specific parent here would mean this test has to be edited every time
    something merges ahead of the branch — and would say nothing about the
    property that actually matters, which is that the migration chains onto
    whatever the current head is. `test_brain_index_lockstep.py` asserts the
    graph has exactly one head; this asserts ours is a link in it.
    """

    # Read from the module rather than matched against a literal, so the id
    # has one source and a rebase that renumbers the file needs no edit here.
    revision_id = revision_id_for_slug(_GATEWAY_ROOT, _MIGRATION_SLUG)

    script = script_directory(_GATEWAY_ROOT)
    revision = script.get_revision(revision_id)
    assert revision.down_revision, "the migration must chain onto a parent"
    assert (
        script.get_revision(revision.down_revision) is not None
    ), "the declared parent must exist in the graph"


def test_the_migration_has_a_real_downgrade():
    """Rollback is a requirement, not a formality.

    A downgrade that drops nothing would leave a redeploy of the previous
    revision facing tables it does not know about.
    """

    source = _MIGRATION.read_text(encoding="utf-8")
    downgrade = source.split("def downgrade()", 1)[1]
    assert 'op.drop_table("brain_run")' in downgrade
    assert 'op.drop_table("brain_trace_event")' in downgrade
