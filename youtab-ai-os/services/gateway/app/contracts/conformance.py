"""Deterministic repository auditor for the P1-S5 Model Gateway boundary.

The auditor parses Python syntax instead of grepping comments or strings.  It
reports current violations as BLOCKED evidence and never edits routes, imports,
or provider code.  A passing harness therefore cannot hide a non-conforming
repository state.
"""

from __future__ import annotations

import ast
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .evidence import VerdictStatus, sha256_json

# These roots name physical vendor clients.  Internal Youtab abstractions are
# deliberately absent so the audit does not reject provider-neutral contracts.
PROVIDER_SDK_MODULES = (
    "anthropic",
    "cohere",
    "google.generativeai",
    "google.genai",
    "groq",
    "mistralai",
    "openai",
    "replicate",
    "together",
)
# Provider imports are legal only behind an explicit replaceable adapter seam.
ALLOWED_ADAPTER_ROOTS = (
    "services/gateway/app/providers",
    "services/gateway/app/provider_orchestrator",
    "services/gateway/app/youtab_chat/executors",
    "services/gateway/app/core/providers",
)
ROUTE_METHODS = {"delete", "get", "options", "patch", "post", "put"}
#: Function names whose call IS direct AI execution, regardless of receiver.
#: ``governed_chat`` is the shared reserve->provider->settle helper the legacy
#: /v1/chat and /v1/inference surfaces route through; it still executes the
#: provider directly (bypassing the model gateway), so it must stay visible to
#: the ingress audit rather than hiding the bypass behind a helper.
DIRECT_EXECUTION_NAMES = {"fake_token_stream", "governed_chat", "run_agent_async"}
DIRECT_EXECUTION_ATTRIBUTES = {
    "ainvoke",
    "chat",
    "complete",
    "completion",
    "execute",
    "generate",
    "invoke",
    "stream",
}
EXECUTION_OBJECT_HINTS = (
    "client",
    "engine",
    "executor",
    "model",
    "provider",
    "runtime",
)


class BoundaryFinding(BaseModel):
    """One stable, source-anchored architecture audit finding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    finding_type: str = Field(pattern=r"^[a-z0-9_]{3,64}$")
    path: str = Field(min_length=3, max_length=512)
    line: int = Field(ge=1)
    symbol: str = Field(min_length=1, max_length=256)
    route: str | None = Field(default=None, max_length=256)
    reason: str = Field(min_length=8, max_length=512)


class RepositoryBoundaryAudit(BaseModel):
    """Complete deterministic result for the two P1-S5 named audits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider_sdk_imports: tuple[BoundaryFinding, ...]
    direct_execution_ingresses: tuple[BoundaryFinding, ...]
    syntax_failures: tuple[BoundaryFinding, ...]
    scanned_python_files: int = Field(ge=1)

    @property
    def provider_import_status(self) -> VerdictStatus:
        """Return PASS only when every consumer import parsed and remained neutral."""

        if self.provider_sdk_imports or self.syntax_failures:
            return VerdictStatus.BLOCKED
        return VerdictStatus.PASS

    @property
    def sole_ingress_status(self) -> VerdictStatus:
        """Return BLOCKED while any direct non-Gateway ingress remains."""

        if self.direct_execution_ingresses or self.syntax_failures:
            return VerdictStatus.BLOCKED
        return VerdictStatus.PASS

    @property
    def audit_sha256(self) -> str:
        """Digest source findings and scan cardinality for repeat comparison."""

        return sha256_json(self.model_dump(mode="json"))


def _is_provider_sdk(module: str) -> bool:
    """Match a package or submodule against the governed SDK roots."""

    return any(module == item or module.startswith(f"{item}.") for item in PROVIDER_SDK_MODULES)


def _is_allowed_adapter_path(path: str) -> bool:
    """Keep provider imports confined to explicit replaceable adapter roots."""

    return any(path == root or path.startswith(f"{root}/") for root in ALLOWED_ADAPTER_ROOTS)


def _call_symbol(call: ast.Call) -> str:
    """Render a call target without evaluating source code."""

    parts: list[str] = []
    node: ast.expr = call.func
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts)) or "<dynamic>"


def _router_prefixes(tree: ast.Module) -> dict[str, str]:
    """Collect statically declared FastAPI/APIRouter prefixes in one module."""

    prefixes: dict[str, str] = {}
    for statement in tree.body:
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            continue
        value = statement.value
        if not isinstance(value, ast.Call):
            continue
        function_name = _call_symbol(value)
        if not function_name.endswith("APIRouter"):
            continue
        prefix = ""
        for keyword in value.keywords:
            if (
                keyword.arg == "prefix"
                and isinstance(keyword.value, ast.Constant)
                and isinstance(keyword.value.value, str)
            ):
                prefix = keyword.value.value
        targets = statement.targets if isinstance(statement, ast.Assign) else (statement.target,)
        for target in targets:
            if isinstance(target, ast.Name):
                prefixes[target.id] = prefix
    return prefixes


def _route_for_function(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    prefixes: dict[str, str],
) -> str | None:
    """Resolve a literal route decorator, including an APIRouter prefix."""

    for decorator in function.decorator_list:
        if not isinstance(decorator, ast.Call) or not isinstance(decorator.func, ast.Attribute):
            continue
        if decorator.func.attr not in ROUTE_METHODS or not decorator.args:
            continue
        route_value = decorator.args[0]
        if not isinstance(route_value, ast.Constant) or not isinstance(route_value.value, str):
            continue
        owner = decorator.func.value
        owner_name = owner.id if isinstance(owner, ast.Name) else ""
        return f"{prefixes.get(owner_name, '')}{route_value.value}"
    return None


def _is_direct_execution_call(call: ast.Call) -> bool:
    """Classify known execution calls while avoiding generic database calls."""

    symbol = _call_symbol(call)
    leaf = symbol.rsplit(".", maxsplit=1)[-1]
    if leaf in DIRECT_EXECUTION_NAMES:
        return True
    if leaf not in DIRECT_EXECUTION_ATTRIBUTES:
        return False
    if leaf in {"chat", "completion", "complete", "generate", "invoke", "ainvoke"}:
        return True
    lowered = symbol.lower()
    return any(hint in lowered for hint in EXECUTION_OBJECT_HINTS)


def _read_tree(path: Path, relative: str) -> tuple[ast.Module | None, BoundaryFinding | None]:
    """Parse one file and convert unreadable/syntax-invalid code into evidence."""

    try:
        source = path.read_text(encoding="utf-8")
        return ast.parse(source, filename=relative), None
    except (OSError, UnicodeError, SyntaxError) as exc:
        line = max(1, int(getattr(exc, "lineno", 1) or 1))
        return None, BoundaryFinding(
            finding_type="syntax_failure",
            path=relative,
            line=line,
            symbol=type(exc).__name__,
            reason="source could not be parsed, so architecture conformance fails closed",
        )


def audit_repository(repository_root: Path) -> RepositoryBoundaryAudit:
    """Audit real gateway Python sources without importing or executing them."""

    root = repository_root.resolve()
    app_root = root / "services" / "gateway" / "app"
    if not app_root.is_dir():
        raise ValueError(f"gateway application root not found: {app_root}")
    provider_imports: list[BoundaryFinding] = []
    ingress_findings: list[BoundaryFinding] = []
    syntax_failures: list[BoundaryFinding] = []
    paths = sorted(app_root.rglob("*.py"))
    if not paths:
        raise ValueError("gateway application contains no Python files")
    for path in paths:
        relative = path.relative_to(root).as_posix()
        tree, failure = _read_tree(path, relative)
        if failure is not None:
            syntax_failures.append(failure)
            continue
        if tree is None:
            raise RuntimeError("parser returned neither syntax tree nor failure evidence")
        for node in ast.walk(tree):
            modules: tuple[str, ...] = ()
            if isinstance(node, ast.Import):
                modules = tuple(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = (node.module,)
            for module in modules:
                if _is_provider_sdk(module) and not _is_allowed_adapter_path(relative):
                    provider_imports.append(
                        BoundaryFinding(
                            finding_type="provider_sdk_import",
                            path=relative,
                            line=int(getattr(node, "lineno", 1)),
                            symbol=module,
                            reason="AI consumer imports a provider SDK outside an adapter boundary",
                        )
                    )
        prefixes = _router_prefixes(tree)
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            route = _route_for_function(node, prefixes)
            if route is None or route.startswith("/v1/model-gateway"):
                continue
            for child in ast.walk(node):
                if isinstance(child, ast.Call) and _is_direct_execution_call(child):
                    ingress_findings.append(
                        BoundaryFinding(
                            finding_type="direct_execution_ingress",
                            path=relative,
                            line=child.lineno,
                            symbol=_call_symbol(child),
                            route=route,
                            reason="exposed route reaches execution without the Model Gateway boundary",
                        )
                    )

    def sort_key(item: BoundaryFinding) -> tuple[str, int, str, str]:
        """Keep artifacts byte-identical across filesystems and reruns."""

        return (item.path, item.line, item.symbol, item.route or "")

    return RepositoryBoundaryAudit(
        provider_sdk_imports=tuple(sorted(provider_imports, key=sort_key)),
        direct_execution_ingresses=tuple(sorted(ingress_findings, key=sort_key)),
        syntax_failures=tuple(sorted(syntax_failures, key=sort_key)),
        scanned_python_files=len(paths),
    )


__all__ = [
    "ALLOWED_ADAPTER_ROOTS",
    "PROVIDER_SDK_MODULES",
    "BoundaryFinding",
    "RepositoryBoundaryAudit",
    "audit_repository",
]
