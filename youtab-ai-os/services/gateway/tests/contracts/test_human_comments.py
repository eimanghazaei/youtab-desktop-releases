"""Mechanical floor for the binding human-comment standard in new code.

The test cannot judge prose quality.  It prevents the common regressions we can
measure reliably: missing module context and undocumented public contracts or
functions.  Review still owns whether a comment explains purpose, boundary,
safety, rollback, or non-obvious reasoning instead of restating syntax.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

WORKTREE_ROOT = Path(__file__).parents[4]
CONTRACT_ROOT = Path(__file__).parents[2] / "app" / "contracts"
TEST_ROOT = Path(__file__).parent
SMOKE_PATHS = (
    WORKTREE_ROOT / "scripts" / "validation" / "p1_s4_contract_smoke.py",
    WORKTREE_ROOT / "scripts" / "validation" / "p1_s5_evidence_smoke.py",
)

# Audit the complete Python delivery, not only the public contract package.
# This makes the user's human-comment rule measurable for production contracts,
# their executable tests, and both deterministic evidence-producing Smokes.
AUDITED_PYTHON_PATHS = tuple(
    sorted(CONTRACT_ROOT.glob("*.py")) + sorted(TEST_ROOT.glob("*.py")) + list(SMOKE_PATHS)
)


@pytest.mark.parametrize("path", AUDITED_PYTHON_PATHS)
def test_every_created_python_file_and_public_symbol_has_human_context(
    path: Path,
) -> None:
    """Require human-readable context on every new public Python surface."""

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    module_doc = ast.get_docstring(tree)
    assert module_doc is not None and len(module_doc.split()) >= 12, path

    missing: list[str] = []
    for node in tree.body:
        is_public_class = isinstance(node, ast.ClassDef) and not node.name.startswith("_")
        is_public_function = isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and not node.name.startswith("_")
        if (is_public_class or is_public_function) and not ast.get_docstring(node):
            missing.append(node.name)
    assert missing == [], f"{path}: missing public docstrings: {missing}"


def test_comment_standard_covers_every_created_python_file() -> None:
    """Pin all sixteen Python files so no delivery file can evade the audit."""

    observed = {str(path.relative_to(WORKTREE_ROOT)) for path in AUDITED_PYTHON_PATHS}
    assert observed == {
        "scripts/validation/p1_s4_contract_smoke.py",
        "scripts/validation/p1_s5_evidence_smoke.py",
        "services/gateway/app/contracts/__init__.py",
        "services/gateway/app/contracts/conformance.py",
        "services/gateway/app/contracts/events.py",
        "services/gateway/app/contracts/evidence.py",
        "services/gateway/app/contracts/lifecycle.py",
        "services/gateway/app/contracts/model_gateway.py",
        "services/gateway/app/contracts/routing.py",
        "services/gateway/app/contracts/versioning.py",
        "services/gateway/tests/contracts/test_events.py",
        "services/gateway/tests/contracts/test_evidence_governance.py",
        "services/gateway/tests/contracts/test_human_comments.py",
        "services/gateway/tests/contracts/test_lifecycle.py",
        "services/gateway/tests/contracts/test_model_gateway_boundary.py",
        "services/gateway/tests/contracts/test_p1_s5_human_comments.py",
        "services/gateway/tests/contracts/test_routing.py",
        "services/gateway/tests/contracts/test_versioning.py",
    }
