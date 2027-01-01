"""No migration may hand ownerless or tenant-seeded data to the platform unproven.

The Owner's ruling, after ``0066_last_rows_to_platform`` reclassified three
shared-tenant ``agent_definitions`` rows to ``_platform`` with an unconditional
``UPDATE``:

    No future migration may reclassify ownerless or tenant-seeded data as
    ``_platform``-owned unless it proves **provenance**, **absence of
    references**, **reproducibility**, **no conflicting destination key**, and
    **semantic equality where a counterpart exists**. Differing same-key rows
    must stop the migration; no overwrite, arbitrary winner, or silent deletion.

This is a **source-level gate over every file in ``alembic/versions/``**, in the
same style as ``test_revision_ids_fit_the_column.py``: it reads the migrations as
text rather than running them, because the obligation is on migrations that do not
exist yet. It lives here, and not in ``tests/ops/``, for a specific reason — the
workflow that runs ``tests/ops`` is path-filtered to ``tests/ops/**`` and a
handful of deploy scripts, so a pull request that added only a migration would
never execute it. This directory runs in the Backend tests job on every pull
request. A gate that does not run is the *"present, correct, never executed"*
failure this repository has already hit twice.

How a migration satisfies the gate
----------------------------------
Declare, at module level::

    PLATFORM_RECLASSIFICATION_PROOF = {
        "provenance": "where these rows came from, and how that was established",
        "references": "what could name them, and the query that found none",
        "reproducibility": "what can recreate them, or why none is needed",
        "destination_key": "the unique key, and why no destination row collides",
        "semantic_equality": "how a counterpart is compared, column by column",
    }

and write the reclassification so that it:

* **narrows** beyond "everything in the source tenant" — a bare
  ``WHERE tenant_id = '_public'`` is the whole defect and is rejected;
* **refuses** — the migration must contain a ``raise``, so there is a path that
  stops rather than guessing;
* **does not** use ``ON CONFLICT``, which is how a destination collision becomes
  an arbitrary winner or a silent no-op.

Detection is deliberately conservative in the fail-closed direction: a migration
that both knows the platform tenant's value and assigns it to a tenant column is
in scope, and the remedy for a false positive is to declare the proof.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

VERSIONS = Path(__file__).resolve().parents[2] / "alembic/versions"

#: The tenant this gate protects, and the columns that can carry it.
PLATFORM_TENANT = "_platform"
TENANT_COLUMNS = ("tenant_id", "org_id")

#: The five proof obligations, verbatim from the ruling.
REQUIRED_PROOFS = frozenset(
    {"provenance", "references", "reproducibility", "destination_key", "semantic_equality"}
)

#: A proof is prose, not a placeholder. Short enough not to be a style rule,
#: long enough that "n/a", "ok" and "" cannot satisfy an obligation.
MIN_PROOF_CHARS = 40

#: The declaration a migration in scope must carry.
PROOF_CONSTANT = "PLATFORM_RECLASSIFICATION_PROOF"


@dataclass(frozen=True)
class OwnerException:
    """One Owner-ruled exception, with the evidence that justified it.

    A frozen dataclass with required fields rather than a bare list of
    filenames: adding an entry means writing down provenance and why the
    prohibitions were not breached, which cannot be done invisibly in review.
    """

    revision: str
    ruled_on: str
    #: What was actually observed, and where. Not a rationale — an observation.
    evidence: str
    #: Why "no overwrite, no arbitrary winner, no silent deletion" held anyway.
    prohibitions_not_breached: str
    #: Why the exception was not reversed, given that it could have been.
    why_not_reversed: str


#: **Exactly one entry, and it is closed.** Anything new must be argued for on
#: its own evidence, in a diff, and every test below treats a second entry as a
#: failure until somebody deliberately updates the expected set.
OWNER_EXCEPTIONS: tuple[OwnerException, ...] = (
    OwnerException(
        revision="0066_last_rows_to_platform",
        ruled_on="2026-08-17",
        evidence=(
            "The deploy logged '0066: agent_definitions — moved 3 of 3'. That UPDATE ran "
            "under UNIQUE (tenant_id, name, version); had '_platform' already held "
            "coding/planner/research at those versions it would have raised a unique "
            "violation and aborted the migration. It did not, so no counterpart existed."
        ),
        prohibitions_not_breached=(
            "No counterpart existed, so no arbitrary winner was picked, nothing was "
            "overwritten and nothing was silently deleted. The three prohibitions were "
            "not breached in substance, only the proof obligation was skipped."
        ),
        why_not_reversed=(
            "Reversal was possible, not impossible: #336 recorded created_at = "
            "2026-07-20 17:40:14.732711 to the microsecond, and the absence of a "
            "counterpart makes every '_platform' row with those names a moved one. The "
            "Owner chose not to reverse because ensure_seeded_for_tenant recreates these "
            "rows from SEED_AGENTS anyway, so a migration to delete them would buy nothing."
        ),
    ),
)

GRANDFATHERED = frozenset(entry.revision for entry in OWNER_EXCEPTIONS)


# --------------------------------------------------------------------- parsing


def migration_files() -> list[Path]:
    return sorted(p for p in VERSIONS.glob("*.py") if not p.name.startswith("__"))


def _string_constants(tree: ast.AST) -> list[str]:
    """Every string literal in the file, with implicit concatenation folded.

    ``ast`` already joins adjacent literals into one ``Constant``, which is how
    the repository writes multi-line SQL, so a statement split over four lines
    arrives here as one string. f-strings are flattened with their expressions
    replaced by a marker, so ``SET tenant_id = {dest}`` is still visible as an
    assignment even though the value is not a literal.
    """
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.append(node.value)
        elif isinstance(node, ast.JoinedStr):
            parts: list[str] = []
            for value in node.values:
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    parts.append(value.value)
                else:
                    parts.append("{expr}")
            found.append("".join(parts))
    return found


def platform_valued_names(tree: ast.AST) -> set[str]:
    """Names that carry ``"_platform"``: constants, dict keys and keywords.

    Resolves the indirection the repository actually uses —
    ``PLATFORM = "_platform"`` and ``{"platform": PLATFORM}`` — so a bound
    parameter is recognised as the platform tenant even though the SQL string
    only says ``:platform``.
    """
    literal_names: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and node.value.value == PLATFORM_TENANT
        ):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    literal_names.add(target.id)

    def _is_platform(value: ast.AST) -> bool:
        if isinstance(value, ast.Constant):
            return value.value == PLATFORM_TENANT
        return isinstance(value, ast.Name) and value.id in literal_names

    bound: set[str] = set(literal_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=False):
                if (
                    isinstance(key, ast.Constant)
                    and isinstance(key.value, str)
                    and _is_platform(value)
                ):
                    bound.add(key.value)
        elif isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg and _is_platform(keyword.value):
                    bound.add(keyword.arg)
    return bound


_SET_RE = re.compile(
    r"""SET \s+ (?:[\w"]+\.)? "?(?P<column>tenant_id|org_id)"? \s* = \s*
        (?P<value> : \w+ | '[^']*' | \{expr\} | [A-Za-z_]\w* )""",
    re.IGNORECASE | re.VERBOSE,
)
_INSERT_RE = re.compile(r"INSERT\s+INTO\s+\"?(?P<table>\w+)\"?\s*\(([^)]*)\)", re.IGNORECASE)


def _resolves_to_platform(value: str, names: set[str], *, knows_platform: bool) -> bool:
    """Does this SQL right-hand side end up as the platform tenant?

    Handles the three forms the repository uses — a quoted literal, a bound
    ``:parameter``, and a bare constant name — plus the one it cannot read.
    """
    value = value.strip()
    if value.startswith("'") and value.endswith("'"):
        return value[1:-1] == PLATFORM_TENANT
    if value.startswith(":"):
        return value[1:] in names
    if value == "{expr}":
        # A value this gate cannot see. In scope whenever the file knows the
        # platform tenant's value at all: an unreadable destination in a file
        # that mentions '_platform' is exactly where an unproven reclassification
        # would hide. In a file that never mentions it, there is nothing to hide.
        return knows_platform
    return value in names


@dataclass(frozen=True)
class Reclassification:
    """One statement that gives a tenant column the platform tenant's value."""

    revision: str
    statement: str
    column: str


def reclassifying_statements(source: str, revision: str) -> list[Reclassification]:
    """Statements in one migration that assign ``_platform`` to a tenant column.

    There is deliberately no "does this file mention ``_platform``" shortcut in
    front of the scan: the literal form puts the value *inside* the SQL string,
    where no bound name exists, and an early return on "no names" is exactly how
    ``SET tenant_id = '_platform'`` would walk straight through the gate.
    """
    tree = ast.parse(source)
    names = platform_valued_names(tree)
    knows_platform = PLATFORM_TENANT in source
    found: list[Reclassification] = []
    for statement in _string_constants(tree):
        for match in _SET_RE.finditer(statement):
            if _resolves_to_platform(match.group("value"), names, knows_platform=knows_platform):
                found.append(
                    Reclassification(revision, " ".join(statement.split()), match.group("column"))
                )
        insert = _INSERT_RE.search(statement)
        # An INSERT naming a tenant column, whose values carry the platform
        # tenant: the row is being created platform-owned rather than moved.
        if (
            insert
            and any(col.strip().strip('"') in TENANT_COLUMNS for col in insert.group(2).split(","))
            and any(
                _resolves_to_platform(token, names, knows_platform=knows_platform)
                for token in re.findall(r":\w+|'[^']*'", statement.split(")", 1)[-1])
            )
        ):
            found.append(Reclassification(revision, " ".join(statement.split()), "INSERT"))
    return found


# ------------------------------------------------------- the five obligations


def declared_proof(source: str) -> dict[str, str] | None:
    """The migration's ``PLATFORM_RECLASSIFICATION_PROOF``, read from the AST."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == PROOF_CONSTANT for t in node.targets
        ):
            if not isinstance(node.value, ast.Dict):
                return {}
            proof: dict[str, str] = {}
            for key, value in zip(node.value.keys, node.value.values, strict=False):
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    if isinstance(value, ast.Constant) and isinstance(value.value, str):
                        proof[key.value] = value.value
                    else:
                        proof[key.value] = ""
            return proof
    return None


def _where_clause(statement: str) -> str:
    parts = re.split(r"\bWHERE\b", statement, maxsplit=1, flags=re.IGNORECASE)
    return parts[1] if len(parts) == 2 else ""


_BARE_TENANT_PREDICATE = re.compile(
    r"^\s*(?:[\w\"]+\.)?\"?(?:tenant_id|org_id)\"?\s*=\s*(?::\w+|'[^']*')\s*$",
    re.IGNORECASE,
)


def narrows_beyond_the_source_tenant(statement: str) -> bool:
    """Is the reclassification conditioned on more than "in the source tenant"?

    ``WHERE tenant_id = '_public'`` is the whole of 0066's defect: it claims
    every row in the shared tenant without asking anything about any of them.
    A statement with no ``WHERE`` at all is worse and also fails.
    """
    where = _where_clause(statement)
    if not where.strip():
        return False
    conjuncts = [c for c in re.split(r"\bAND\b", where, flags=re.IGNORECASE) if c.strip()]
    if len(conjuncts) > 1:
        return True
    return not _BARE_TENANT_PREDICATE.match(conjuncts[0])


def refuses_somewhere(source: str) -> bool:
    """Does the migration contain a path that stops rather than guessing?"""
    return any(isinstance(node, ast.Raise) for node in ast.walk(ast.parse(source)))


def uses_on_conflict(statement: str) -> bool:
    """``ON CONFLICT`` on a reclassification is an arbitrary winner by another name."""
    return bool(re.search(r"\bON\s+CONFLICT\b", statement, re.IGNORECASE))


def violations(path: Path) -> list[str]:
    """Every reason this migration fails the gate. Empty means it passes."""
    revision = path.stem
    source = path.read_text(encoding="utf-8")
    statements = reclassifying_statements(source, revision)
    if not statements:
        return []
    if revision in GRANDFATHERED:
        return []

    problems: list[str] = []
    proof = declared_proof(source)
    if proof is None:
        problems.append(
            f"{revision} reclassifies data to {PLATFORM_TENANT!r} and declares no "
            f"{PROOF_CONSTANT}"
        )
    else:
        missing = REQUIRED_PROOFS - set(proof)
        if missing:
            problems.append(f"{revision}: {PROOF_CONSTANT} is missing {sorted(missing)}")
        extra = set(proof) - REQUIRED_PROOFS
        if extra:
            problems.append(
                f"{revision}: {PROOF_CONSTANT} declares {sorted(extra)}, which is not one "
                "of the five obligations — rename it or drop it, so the five stay legible"
            )
        thin = sorted(
            key for key in REQUIRED_PROOFS & set(proof) if len(proof[key].strip()) < MIN_PROOF_CHARS
        )
        if thin:
            problems.append(
                f"{revision}: {PROOF_CONSTANT} entries {thin} are too short to be a proof "
                f"(under {MIN_PROOF_CHARS} characters)"
            )

    if not refuses_somewhere(source):
        problems.append(
            f"{revision} reclassifies data to {PLATFORM_TENANT!r} and contains no raise: "
            "there is no state it refuses, so differing same-key rows cannot stop it"
        )
    for item in statements:
        if not narrows_beyond_the_source_tenant(item.statement):
            problems.append(
                f"{revision} claims every row in the source tenant without asking "
                f"anything about them: {item.statement!r}"
            )
        if uses_on_conflict(item.statement):
            problems.append(
                f"{revision} resolves a destination collision with ON CONFLICT, which is "
                f"an arbitrary winner or a silent no-op: {item.statement!r}"
            )
    return problems


# ------------------------------------------------------------------- the gate


def test_no_migration_reclassifies_to_the_platform_tenant_unproven():
    """The gate itself, over every migration in the tree."""
    files = migration_files()
    assert files, "no migrations were found; the gate is looking in the wrong place"

    problems = [problem for path in files for problem in violations(path)]
    assert not problems, (
        "these migrations hand data to the platform tenant without proving they may:\n  "
        + "\n  ".join(problems)
        + f"\n\nDeclare {PROOF_CONSTANT} with all of {sorted(REQUIRED_PROOFS)}, narrow the "
        "statement beyond the source tenant, and keep a raise for the states you refuse. "
        "Differing same-key rows must stop the migration: no overwrite, no arbitrary "
        "winner, no silent deletion."
    )


def test_the_gate_would_have_caught_0066_had_it_not_been_ruled_on():
    """The proof that the gate has teeth, against 0066's **real source**.

    A gate whose only in-scope subject is on its own allowlist proves nothing —
    that is precisely the "present, correct, never executed" failure this
    repository has hit twice. So 0066 is re-checked here with the allowlist taken
    out of the picture, and every obligation it skipped must be reported.
    """
    path = VERSIONS / "0066_last_rows_to_platform.py"
    assert path.exists(), "0066 is gone; this proof no longer has a subject"
    source = path.read_text(encoding="utf-8")

    statements = reclassifying_statements(source, path.stem)
    assert statements, "the detector no longer sees 0066 reclassifying anything"
    assert {s.column for s in statements} == {"tenant_id", "org_id"}, (
        "0066 assigns the platform tenant to both tenant_id and org_id; the detector "
        f"found {sorted({s.column for s in statements})}"
    )

    # The agent_definitions statement is the one the Owner ruled on. It claims
    # every row in the shared tenant and asks nothing about any of them.
    unnarrowed = [
        s.statement for s in statements if not narrows_beyond_the_source_tenant(s.statement)
    ]
    assert any("agent_definitions" in s for s in unnarrowed), (
        "the gate no longer objects to 0066's unconditional agent_definitions UPDATE, "
        f"which is the statement the ruling is about. Unnarrowed: {unnarrowed}"
    )
    # And its two siblings are narrowed, so the rule is not simply "reject everything".
    narrowed = [s.statement for s in statements if narrows_beyond_the_source_tenant(s.statement)]
    assert any("auth_audit_log" in s for s in narrowed), narrowed
    assert any("voice_call_events" in s for s in narrowed), narrowed

    assert declared_proof(source) is None, "0066 now declares a proof; update this test"
    assert not refuses_somewhere(source), "0066 now refuses something; update this test"


def test_the_grandfather_list_holds_exactly_the_one_ruled_exception():
    """A second entry must be impossible to add unnoticed."""
    assert len(OWNER_EXCEPTIONS) == 1, (
        "the Owner ruled one one-time exception. A second entry is a second ruling and "
        f"needs its own evidence and its own review: {[e.revision for e in OWNER_EXCEPTIONS]}"
    )
    assert {"0066_last_rows_to_platform"} == GRANDFATHERED, GRANDFATHERED


def test_every_grandfathered_entry_carries_real_evidence():
    """An allowlist without evidence is a list of filenames, which is what this
    gate exists to prevent."""
    for entry in OWNER_EXCEPTIONS:
        assert (VERSIONS / f"{entry.revision}.py").exists(), (
            f"{entry.revision} is grandfathered but does not exist; remove the entry "
            "rather than leaving permission for a migration that is gone"
        )
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", entry.ruled_on), entry.ruled_on
        for field in ("evidence", "prohibitions_not_breached", "why_not_reversed"):
            text = getattr(entry, field)
            assert (
                len(text.strip()) >= MIN_PROOF_CHARS
            ), f"{entry.revision}.{field} is too short to be evidence: {text!r}"
        # The evidence must cite what was observed, not merely assert safety.
        assert "moved 3 of 3" in entry.evidence, (
            "the evidence no longer cites the deploy line that proves no counterpart "
            "existed, which is the whole reason the exception is defensible"
        )


def test_the_grandfathered_migration_is_still_the_shape_the_evidence_describes():
    """The exception was granted for a specific statement, not for a filename.

    If 0066 were ever edited, the evidence on record would be describing a
    migration that no longer exists, and the exception would be permission for
    something nobody ruled on.
    """
    source = (VERSIONS / "0066_last_rows_to_platform.py").read_text(encoding="utf-8")
    statements = [" ".join(s.statement.split()) for s in reclassifying_statements(source, "0066")]
    assert len(statements) == 3, f"0066 no longer has exactly three reclassifications: {statements}"
    assert any(
        s == "UPDATE agent_definitions SET tenant_id = :platform WHERE tenant_id = :shared"
        for s in statements
    ), f"0066's ruled-on statement has changed: {statements}"


def test_the_five_obligations_are_the_five_the_owner_named():
    """The set is the ruling. Dropping one silently narrows the gate."""
    assert {
        "provenance",
        "references",
        "reproducibility",
        "destination_key",
        "semantic_equality",
    } == REQUIRED_PROOFS, REQUIRED_PROOFS


# --------------------------------- the detector and each obligation, driven at
#                                   their own conditions on synthetic sources


def _write_migration(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "0999_synthetic.py"
    path.write_text(body, encoding="utf-8")
    return path


PROOF_BLOCK = (
    "PLATFORM_RECLASSIFICATION_PROOF = {\n"
    + "".join(
        f'    "{key}": "{key} is established by a query recorded in the pull request body",\n'
        for key in sorted(REQUIRED_PROOFS)
    )
    + "}\n"
)

COMPLIANT = (
    'PLATFORM = "_platform"\n'
    'SHARED = "_public"\n' + PROOF_BLOCK + "def upgrade():\n"
    '    if bad:\n        raise RuntimeError("differing same-key rows")\n'
    '    bind.execute(sa.text("UPDATE t SET tenant_id = :platform WHERE tenant_id = :shared "\n'
    '                         "AND owner_user_id IS NULL"), {"platform": PLATFORM})\n'
)


def test_a_compliant_migration_passes(tmp_path):
    """The positive control. Without it every rule below could reject everything."""
    assert violations(_write_migration(tmp_path, COMPLIANT)) == []


def test_a_migration_that_does_not_mention_the_platform_tenant_is_out_of_scope(tmp_path):
    body = (
        'SHARED = "_public"\n'
        "def upgrade():\n"
        '    bind.execute(sa.text("UPDATE t SET tenant_id = :shared"), {})\n'
    )
    assert reclassifying_statements(body, "0999") == []
    assert violations(_write_migration(tmp_path, body)) == []


def test_a_literal_platform_value_is_detected(tmp_path):
    body = "def upgrade():\n    bind.execute(sa.text(\"UPDATE t SET tenant_id = '_platform'\"))\n"
    assert reclassifying_statements(body, "0999"), "a literal assignment slipped past the detector"


def test_a_bound_parameter_resolving_to_the_platform_value_is_detected(tmp_path):
    """The indirection the repository actually uses, and 0066's exact shape."""
    body = (
        'PLATFORM = "_platform"\n'
        "def upgrade():\n"
        '    bind.execute(sa.text("UPDATE t SET org_id = :platform WHERE org_id = :shared"),\n'
        '                 {"platform": PLATFORM, "shared": "_public"})\n'
    )
    found = reclassifying_statements(body, "0999")
    assert found and found[0].column == "org_id", found


def test_an_fstring_destination_is_treated_as_in_scope(tmp_path):
    """A value the gate cannot read is where an unproven move would hide."""
    body = (
        'PLATFORM = "_platform"\n'
        "def upgrade():\n"
        '    bind.execute(sa.text(f"UPDATE t SET tenant_id = {dest}"))\n'
    )
    assert reclassifying_statements(body, "0999"), "an unreadable destination was let through"


def test_a_missing_proof_is_reported(tmp_path):
    body = COMPLIANT.replace(PROOF_BLOCK, "")
    problems = violations(_write_migration(tmp_path, body))
    assert any("declares no PLATFORM_RECLASSIFICATION_PROOF" in p for p in problems), problems


@pytest.mark.parametrize("dropped", sorted(REQUIRED_PROOFS))
def test_each_missing_obligation_is_reported_by_name(tmp_path, dropped):
    """All five, one at a time. A gate that only checked one key would pass a
    single test written against that key."""
    body = COMPLIANT.replace(
        f'    "{dropped}": "{dropped} is established by a query recorded in the pull request body",\n',
        "",
    )
    problems = violations(_write_migration(tmp_path, body))
    assert any(dropped in p and "missing" in p for p in problems), (dropped, problems)


def test_a_placeholder_proof_is_not_a_proof(tmp_path):
    body = COMPLIANT.replace(
        '    "provenance": "provenance is established by a query recorded in the pull request body",\n',
        '    "provenance": "n/a",\n',
    )
    problems = violations(_write_migration(tmp_path, body))
    assert any("too short to be a proof" in p for p in problems), problems


def test_a_proof_that_is_not_prose_is_not_a_proof(tmp_path):
    """An obligation must be readable in the diff, not fetched from elsewhere.

    ``"provenance": SOME_CONSTANT`` and ``"provenance": 42`` both leave a
    reviewer with nothing to read at the point of the declaration, so neither
    satisfies an obligation. Mutation testing caught this: treating a non-string
    value as substantive prose kept every other test green.
    """
    for value in ("_SOMEWHERE_ELSE", "42", "None", "[]"):
        body = COMPLIANT.replace(
            '"provenance is established by a query recorded in the pull request body"', value
        )
        problems = violations(_write_migration(tmp_path, body))
        assert any("too short to be a proof" in p for p in problems), (value, problems)


def test_an_unrecognised_obligation_name_is_reported(tmp_path):
    """A typo'd key would otherwise satisfy nothing while looking complete."""
    body = COMPLIANT.replace('    "provenance":', '    "provenence":')
    problems = violations(_write_migration(tmp_path, body))
    assert any("provenance" in p and "missing" in p for p in problems), problems
    assert any("provenence" in p for p in problems), problems


def test_a_migration_with_no_refusal_is_reported(tmp_path):
    """0066's shape: nothing anywhere that stops."""
    body = COMPLIANT.replace(
        '    if bad:\n        raise RuntimeError("differing same-key rows")\n', ""
    )
    problems = violations(_write_migration(tmp_path, body))
    assert any("contains no raise" in p for p in problems), problems


def test_an_unnarrowed_statement_is_reported(tmp_path):
    """The exact defect the ruling is about."""
    body = COMPLIANT.replace(' "\n                         "AND owner_user_id IS NULL', "")
    problems = violations(_write_migration(tmp_path, body))
    assert any("without asking anything about them" in p for p in problems), problems


def test_a_statement_with_no_where_clause_at_all_is_reported(tmp_path):
    body = (
        'PLATFORM = "_platform"\n' + PROOF_BLOCK + "def upgrade():\n"
        '    raise RuntimeError("x")\n'
        '    bind.execute(sa.text("UPDATE t SET tenant_id = :platform"), {"platform": PLATFORM})\n'
    )
    problems = violations(_write_migration(tmp_path, body))
    assert any("without asking anything about them" in p for p in problems), problems


def test_on_conflict_is_reported(tmp_path):
    """A destination collision resolved by the database is still an arbitrary winner."""
    body = COMPLIANT.replace(
        '"AND owner_user_id IS NULL"',
        '"AND owner_user_id IS NULL ON CONFLICT (tenant_id) DO NOTHING"',
    )
    problems = violations(_write_migration(tmp_path, body))
    assert any("ON CONFLICT" in p for p in problems), problems


def test_an_insert_that_creates_a_platform_owned_row_is_in_scope(tmp_path):
    body = (
        'PLATFORM = "_platform"\n'
        "def upgrade():\n"
        '    bind.execute(sa.text("INSERT INTO t (tenant_id, name) VALUES (:platform, :n)"),\n'
        '                 {"platform": PLATFORM, "n": "x"})\n'
    )
    assert reclassifying_statements(body, "0999"), "an INSERT creating a platform row was missed"


def test_grandfathering_is_by_revision_and_only_suppresses_that_file(tmp_path):
    """The allowlist must not become a global switch.

    A synthetic migration with 0066's exact defect still fails, so the exception
    is scoped to the file the Owner ruled on rather than to the rule.
    """
    body = COMPLIANT.replace(' "\n                         "AND owner_user_id IS NULL', "")
    path = tmp_path / "0066_last_rows_to_platform_copy.py"
    path.write_text(body, encoding="utf-8")
    assert violations(path), "the defect passes under a different filename"
