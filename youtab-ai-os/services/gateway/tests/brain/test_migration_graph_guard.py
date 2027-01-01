"""Proof that the migration-graph guard rejects the graphs it claims to reject.

A guard asserted only against the current repository is a snapshot, not a
control: it passes today because the graph happens to be clean, and nothing
demonstrates it would fail if the graph forked. That is the same gap the
evidence validator's ``--self-test`` was built to close, so it is closed the
same way — by constructing the broken input on purpose.

Every case below calls :mod:`app.db.migration_graph`, the same module
``tests/brain/test_brain_index_lockstep.py`` runs inside the merge-gating
suite. A test-only reimplementation would prove only that the copy works.
"""

from __future__ import annotations

import pathlib

import pytest
from app.db.migration_graph import (
    MigrationGraphError,
    load_revision_id,
    revision_id_for_slug,
    script_directory,
    unique_head,
    verify_revision_is_reachable,
)

_REVISION_TEMPLATE = '''"""synthetic revision for guard tests"""

revision = {revision!r}
down_revision = {down_revision!r}


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
'''


def _build_graph(root: pathlib.Path, revisions: list[tuple[str, str | None]]) -> pathlib.Path:
    """Write a throwaway Alembic tree and return the gateway-style root.

    ``revisions`` is a list of ``(revision_id, down_revision)`` pairs, so a
    caller can express a clean chain, a fork, or an orphan directly.
    """

    versions = root / "alembic" / "versions"
    versions.mkdir(parents=True)
    (root / "alembic.ini").write_text(
        "[alembic]\nscript_location = " + str(root / "alembic") + "\n",
        encoding="utf-8",
    )
    for revision, down_revision in revisions:
        (versions / f"{revision}.py").write_text(
            _REVISION_TEMPLATE.format(revision=revision, down_revision=down_revision),
            encoding="utf-8",
        )
    return root


def test_a_clean_chain_passes(tmp_path):
    """One head, each revision chained onto the last."""

    root = _build_graph(
        tmp_path / "clean",
        [("0001_base", None), ("0002_simorgh_brain_runtime", "0001_base")],
    )
    script = script_directory(root)

    assert unique_head(script) == "0002_simorgh_brain_runtime"
    verify_revision_is_reachable(script, "0002_simorgh_brain_runtime")


def test_a_forked_graph_is_rejected(tmp_path):
    """Two siblings off one parent — the exact failure that cost CI a cycle.

    This is the case the previous snapshot assertion could never demonstrate.
    """

    root = _build_graph(
        tmp_path / "forked",
        [
            ("0001_base", None),
            ("0002_simorgh_brain_runtime", "0001_base"),
            ("0002_someone_elses_migration", "0001_base"),
        ],
    )
    script = script_directory(root)

    with pytest.raises(MigrationGraphError) as excinfo:
        unique_head(script)
    assert "2 heads" in str(excinfo.value)

    # And the reachability check refuses too, rather than quietly picking one
    # of the two heads to compare against.
    with pytest.raises(MigrationGraphError):
        verify_revision_is_reachable(script, "0002_simorgh_brain_runtime")


def test_a_later_legitimate_revision_still_passes(tmp_path):
    """Somebody lands 0057 on top of ours. That must stay green.

    This is the regression the rewrite exists for: under the old assertion
    this graph failed, inside a merge-gating job, for a reason unrelated to
    the Brain.
    """

    root = _build_graph(
        tmp_path / "extended",
        [
            ("0001_base", None),
            ("0002_simorgh_brain_runtime", "0001_base"),
            ("0003_someone_elses_later_migration", "0002_simorgh_brain_runtime"),
        ],
    )
    script = script_directory(root)

    assert unique_head(script) == "0003_someone_elses_later_migration"
    verify_revision_is_reachable(script, "0002_simorgh_brain_runtime")


def test_an_unchained_revision_is_rejected(tmp_path):
    """A revision declaring no parent branches from the root."""

    root = _build_graph(
        tmp_path / "unchained",
        [("0001_base", None), ("0002_other", "0001_base")],
    )
    script = script_directory(root)

    with pytest.raises(MigrationGraphError) as excinfo:
        verify_revision_is_reachable(script, "0001_base")
    assert "down_revision" in str(excinfo.value)


def test_an_unknown_revision_is_rejected(tmp_path):
    root = _build_graph(tmp_path / "unknown", [("0001_base", None)])

    with pytest.raises(MigrationGraphError) as excinfo:
        verify_revision_is_reachable(script_directory(root), "0099_not_here")
    assert "not present" in str(excinfo.value)


def test_the_revision_id_is_read_from_the_module_not_the_filename(tmp_path):
    """Renumbering the file must not change what the guard checks."""

    root = _build_graph(
        tmp_path / "slug",
        [("0001_base", None), ("0002_simorgh_brain_runtime", "0001_base")],
    )

    derived = revision_id_for_slug(root, "simorgh_brain_runtime")
    assert derived == "0002_simorgh_brain_runtime"
    assert derived == load_revision_id(
        root / "alembic" / "versions" / "0002_simorgh_brain_runtime.py"
    )


def test_a_genuinely_ambiguous_slug_is_rejected(tmp_path):
    """The same slug under two prefixes: the guard cannot know which is ours."""

    root = _build_graph(
        tmp_path / "ambiguous",
        [
            ("0001_base", None),
            ("0002_simorgh_brain_runtime", "0001_base"),
            ("0003_simorgh_brain_runtime", "0002_simorgh_brain_runtime"),
        ],
    )

    with pytest.raises(MigrationGraphError) as excinfo:
        revision_id_for_slug(root, "simorgh_brain_runtime")
    assert "exactly one migration" in str(excinfo.value)


def test_a_migration_whose_name_merely_ends_with_the_slug_is_not_a_match(tmp_path):
    """`0061_backfill_simorgh_brain_runtime.py` is a different migration.

    The first cut globbed `*{slug}.py`, which is a *suffix* match — so a
    perfectly reasonable follow-up migration would have collided with ours and
    made the lookup ambiguous. Because the lookup runs at module scope in the
    lockstep tests, that would have collapsed a whole file at collection time,
    in a merge-gating job, for a migration that was entirely correct.
    """

    root = _build_graph(
        tmp_path / "suffix",
        [
            ("0001_base", None),
            ("0002_simorgh_brain_runtime", "0001_base"),
            ("0061_backfill_simorgh_brain_runtime", "0002_simorgh_brain_runtime"),
        ],
    )

    assert revision_id_for_slug(root, "simorgh_brain_runtime") == "0002_simorgh_brain_runtime"
    assert (
        revision_id_for_slug(root, "backfill_simorgh_brain_runtime")
        == "0061_backfill_simorgh_brain_runtime"
    )


def test_the_lookup_does_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    """`script_location` is relative in alembic.ini; the guard must not be.

    Resolving it against the process CWD made the guard pass from
    `services/gateway` and raise a raw `CommandError` from the repository root
    — so the same repository was either valid or unreadable depending on where
    the interpreter started.
    """

    gateway_root = pathlib.Path(__file__).resolve().parents[2]

    monkeypatch.chdir(tmp_path)
    head_from_elsewhere = unique_head(script_directory(gateway_root))

    monkeypatch.chdir(gateway_root)
    assert unique_head(script_directory(gateway_root)) == head_from_elsewhere


def test_the_real_repository_graph_has_exactly_one_head():
    """The invariant, applied to the graph that actually ships."""

    gateway_root = pathlib.Path(__file__).resolve().parents[2]
    script = script_directory(gateway_root)

    head = unique_head(script)
    verify_revision_is_reachable(
        script, revision_id_for_slug(gateway_root, "simorgh_brain_runtime")
    )
    assert head
