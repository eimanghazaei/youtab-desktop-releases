"""Enforce the measurable human-context floor across the complete governed WP-G-01 Python surface."""

from __future__ import annotations

import ast
import tokenize
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
GOVERNED_FILES = (
    REPOSITORY_ROOT / "services/gateway/app/contracts/conformance.py",
    REPOSITORY_ROOT / "services/gateway/app/contracts/evidence.py",
    REPOSITORY_ROOT / "services/gateway/app/contracts/model_gateway.py",
    REPOSITORY_ROOT / "scripts/validation/p1_s5_evidence_smoke.py",
)


def _public_definitions(tree: ast.Module) -> list[ast.AST]:
    """Return top-level public functions and classes that require human context."""

    return [
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    ]


def test_wp_g01_modules_and_public_symbols_have_human_context() -> None:
    """Require module/public docstrings plus comments near non-obvious mechanics."""

    for path in GOVERNED_FILES:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=path.as_posix())
        assert ast.get_docstring(tree), f"missing module context: {path}"
        undocumented = [
            node.name for node in _public_definitions(tree) if not ast.get_docstring(node)
        ]
        assert not undocumented, f"undocumented public symbols in {path}: {undocumented}"
        comments = [
            token
            for token in tokenize.generate_tokens(iter(source.splitlines(keepends=True)).__next__)
            if token.type == tokenize.COMMENT
        ]
        assert comments, f"missing human review comments: {path}"
