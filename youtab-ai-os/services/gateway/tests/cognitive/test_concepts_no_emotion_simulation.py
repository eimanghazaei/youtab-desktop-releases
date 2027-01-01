"""Phase 6.3.3 — anti-emotion-simulation guard (design doc section 8 + ADR 0011 decision #5).

Asserts that no IDENTIFIER (class name, function name, variable
name, parameter name, attribute name) under
``app/cognitive/concepts/`` contains any forbidden anthropomorphic
substring.

**Why AST-scan instead of naive substring grep:** the Phase 6.0.2
locked docstrings legitimately use the forbidden words in
**negating context** (e.g. "Captures pattern, NOT emotion" /
"do not simulate emotion or anthropomorphic state" /
"never raised by happy-path code"). Those negations are the
guard documentation itself — banning them would be sterile + would
weaken the doctrinal record.

The doctrinal invariant is: **no identifier in the concept
substrate is named after an emotional state**. Class names like
``EmotionalState``, field names like ``mood``, function names like
``is_happy`` would violate. Docstring negations do not.

Forbidden vocab as identifier substrings: ``emotion`` / ``mood`` /
``feeling`` / ``happy`` / ``sad`` / ``angry`` / ``personality``.
``feels`` is exempt because it appears only inside docstring quoted
contexts ("the agent 'feels' anything") which the AST identifier
scan does not visit.

If a future change must introduce one of these identifier patterns
(e.g. for an external emotion-aware connector), this test SHALL be
updated to document the exemption with an ADR cross-reference.
Default policy is: zero matches.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


_FORBIDDEN_VOCAB: tuple[str, ...] = (
    "emotion",
    "mood",
    "feeling",
    "happy",
    "sad",
    "angry",
    "personality",
)


def _concepts_source_root() -> Path:
    here = Path(__file__).resolve()
    services_gateway = here.parents[2]
    return services_gateway / "app" / "cognitive" / "concepts"


def _iter_source_files(root: Path):
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        yield path


def _identifiers_in_file(path: Path) -> list[tuple[str, int]]:
    """AST-walk + collect every identifier with its line number.

    Identifiers tracked:
    * ``ast.ClassDef.name``
    * ``ast.FunctionDef.name`` + ``ast.AsyncFunctionDef.name``
    * ``ast.arg.arg`` (parameter names)
    * ``ast.Name`` (variable references)
    * ``ast.Attribute.attr`` (attribute names)
    * ``ast.alias.name`` + ``ast.alias.asname`` (import names)
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    identifiers: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            identifiers.append((node.name, node.lineno))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            identifiers.append((node.name, node.lineno))
        elif isinstance(node, ast.arg):
            identifiers.append((node.arg, node.lineno))
        elif isinstance(node, ast.Name):
            identifiers.append((node.id, node.lineno))
        elif isinstance(node, ast.Attribute):
            identifiers.append((node.attr, node.lineno))
        elif isinstance(node, ast.alias):
            identifiers.append((node.name, getattr(node, "lineno", 0)))
            if node.asname:
                identifiers.append((node.asname, getattr(node, "lineno", 0)))
    return identifiers


@pytest.mark.parametrize("forbidden", _FORBIDDEN_VOCAB)
def test_no_forbidden_anthropomorphic_identifier(forbidden: str) -> None:
    """No identifier in ``app/cognitive/concepts/`` source files
    contains the forbidden substring (case-insensitive).

    Docstrings + comments are NOT scanned — those legitimately
    document the anti-pattern guard via negating language.
    """
    offenders: list[tuple[str, int, str]] = []
    for source_file in _iter_source_files(_concepts_source_root()):
        for identifier, lineno in _identifiers_in_file(source_file):
            if forbidden.lower() in identifier.lower():
                offenders.append(
                    (
                        str(source_file.relative_to(source_file.parents[3])),
                        lineno,
                        identifier,
                    )
                )
    if offenders:
        msg = (
            f"Forbidden anthropomorphic substring {forbidden!r} found in "
            f"identifier names under app/cognitive/concepts/. "
            f"Anti-emotion-simulation guard (Phase 6.0.2 lock + design "
            f"doc section 8 + ADR 0011 decision #5).\n"
            f"Offending identifiers:\n"
        )
        for filepath, lineno, identifier in offenders:
            msg += f"  {filepath}:{lineno}: {identifier}\n"
        pytest.fail(msg)


def test_concepts_substrate_files_actually_exist() -> None:
    """Sanity: grep test only meaningful if it walks files. If the
    substrate moves, this catches the move."""
    files = list(_iter_source_files(_concepts_source_root()))
    assert (
        len(files) >= 4
    ), f"expected >=4 source files under cognitive/concepts/, found {len(files)}"
    filenames = {f.name for f in files}
    expected = {"models.py", "protocols.py", "errors.py", "__init__.py"}
    assert expected.issubset(filenames), f"expected substrate files missing: {expected - filenames}"


def test_known_substrate_classes_pass_the_guard() -> None:
    """Sanity-check that the legitimate substrate identifiers
    (Goal, IntentSignal, StressSignal, TrustScore,
    DecisionPattern, GoalStatus, GoalProvenance) all pass — i.e.
    the guard is calibrated to allow the substrate's own model
    classes."""
    files = list(_iter_source_files(_concepts_source_root()))
    all_identifiers = set()
    for f in files:
        for identifier, _ in _identifiers_in_file(f):
            all_identifiers.add(identifier)
    expected_legitimate = {
        "Goal",
        "IntentSignal",
        "StressSignal",
        "TrustScore",
        "DecisionPattern",
        "GoalStatus",
        "GoalProvenance",
    }
    assert expected_legitimate.issubset(all_identifiers), (
        f"expected substrate identifiers missing: " f"{expected_legitimate - all_identifiers}"
    )
