"""Provider-boundary proofs for the emergency communication authority."""

from __future__ import annotations

import ast
import sys
import threading
from collections import Counter
from collections.abc import Collection
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from app.security import communication_provider_mutations as mutations
from app.security import effect_kill_switch as gate
from app.security.effect_kill_switch import (
    EffectKillSwitchRefused,
    bind_communication_effect_session,
    communication_effect_permit,
    require_communication_effect_enabled,
)
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


def _db(mode: str = "disarmed") -> MagicMock:
    db = MagicMock()
    db.get_bind.return_value.dialect.name = "postgresql"
    query = db.query.return_value.filter.return_value.with_for_update.return_value.populate_existing.return_value
    if mode == "error":
        query.one_or_none.side_effect = RuntimeError("database unavailable")
    elif mode == "missing":
        query.one_or_none.return_value = None
    else:
        query.one_or_none.return_value = SimpleNamespace(armed=mode == "armed", version=23)
    return db


def _scan_dynamic_and_raw_communication_transports(
    root: Path,
) -> dict[str, list[tuple[str, str]]]:
    """Inventory syntax that could construct a provider transport indirectly."""
    findings: dict[str, list[tuple[str, str]]] = {
        "dynamic_imports": [],
        "dynamic_code": [],
        "dynamic_provider_imports": [],
        "http_calls": [],
        "raw_smtp": [],
        "low_level_network": [],
        "socket_imports": [],
    }
    provider_modules = {"africastalking", "smtplib", "twilio"}
    http_modules = {"aiohttp", "httpx", "requests"}
    http_methods = {"delete", "patch", "post", "put", "request", "send", "stream"}
    dynamic_code_symbols = {"compile", "eval", "exec"}
    raw_smtp_attributes = {"SMTP", "SMTP_SSL", "sendmail", "send_message"}
    low_level_symbols = {
        ("asyncio", "open_connection"),
        ("http.client", "HTTPConnection"),
        ("http.client", "HTTPSConnection"),
        ("socket", "create_connection"),
        ("socket", "socket"),
        ("urllib.request", "urlopen"),
    }

    def constant_string(
        node: ast.AST,
        aliases: dict[str, str] | None = None,
    ) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name) and aliases is not None:
            return aliases.get(node.id)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = constant_string(node.left, aliases)
            right = constant_string(node.right, aliases)
            if left is not None and right is not None:
                return left + right
        return None

    def qualified_name(
        expression: ast.AST,
        module_aliases: dict[str, str],
    ) -> str | None:
        if isinstance(expression, ast.Name):
            return module_aliases.get(expression.id, expression.id)
        if isinstance(expression, ast.Attribute):
            base = qualified_name(expression.value, module_aliases)
            return f"{base}.{expression.attr}" if base else None
        return None

    def enclosing_scope(
        node: ast.AST,
        scopes: list[ast.FunctionDef | ast.AsyncFunctionDef],
    ) -> str:
        candidates = [
            scope
            for scope in scopes
            if scope.lineno
            <= getattr(node, "lineno", 0)
            <= getattr(scope, "end_lineno", scope.lineno)
        ]
        if not candidates:
            return "<module>"
        return min(
            candidates,
            key=lambda scope: getattr(scope, "end_lineno", scope.lineno) - scope.lineno,
        ).name

    def assigned_names(targets: list[ast.expr]) -> list[str]:
        names: list[str] = []
        pending = list(targets)
        while pending:
            target = pending.pop()
            if isinstance(target, ast.Name):
                names.append(target.id)
            elif isinstance(target, ast.Tuple | ast.List):
                pending.extend(target.elts)
        return names

    def assignment_pairs(
        target: ast.expr,
        value: ast.expr,
    ) -> list[tuple[str, ast.expr]]:
        if isinstance(target, ast.Name):
            return [(target.id, value)]
        if isinstance(target, ast.Tuple | ast.List) and isinstance(value, ast.Tuple | ast.List):
            pairs: list[tuple[str, ast.expr]] = []
            for child_target, child_value in zip(target.elts, value.elts, strict=False):
                pairs.extend(assignment_pairs(child_target, child_value))
            return pairs
        return []

    for path in root.rglob("*.py"):
        relative = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parents = {
            id(child): parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)
        }
        scopes = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        ]

        module_aliases: dict[str, str] = {}
        symbol_aliases: dict[str, tuple[str, str]] = {}
        string_aliases: dict[str, str] = {}
        import_module_aliases = {"__import__"}
        dynamic_code_aliases = set(dynamic_code_symbols)
        http_callable_aliases: set[str] = set()
        dynamic_code_containers: set[str] = set()
        http_callable_containers: set[str] = set()
        recorded_dynamic_containers: set[str] = set()
        recorded_http_containers: set[str] = set()
        imports_http = False

        if relative == "db/model_registry.py":
            for node in tree.body:
                if not isinstance(node, ast.Assign | ast.AnnAssign):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if not any(
                    isinstance(target, ast.Name) and target.id == "MODEL_MODULES"
                    for target in targets
                ):
                    continue
                value = node.value
                elements = value.elts if isinstance(value, ast.Tuple | ast.List) else [value]
                for element in elements:
                    if not (
                        isinstance(element, ast.Constant)
                        and isinstance(element.value, str)
                        and element.value.startswith("app.")
                    ):
                        findings["dynamic_provider_imports"].append(
                            (relative, ast.unparse(element))
                        )

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name.split(".")[0]
                    module_aliases[local] = alias.name if alias.asname else local
                    imports_http = imports_http or alias.name.split(".")[0] in http_modules
                    if alias.name == "socket":
                        findings["socket_imports"].append((relative, ast.unparse(node)))
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports_http = imports_http or node.module.split(".")[0] in http_modules
                for alias in node.names:
                    local = alias.asname or alias.name
                    symbol_aliases[local] = (node.module, alias.name)
                    if node.module == "importlib" and alias.name == "import_module":
                        import_module_aliases.add(local)
                    if node.module == "builtins" and alias.name in dynamic_code_symbols:
                        dynamic_code_aliases.add(local)
                    if node.module.split(".")[0] in http_modules and alias.name in http_methods:
                        http_callable_aliases.add(local)
                    if node.module == "socket":
                        findings["socket_imports"].append((relative, ast.unparse(node)))

        # Resolve simple aliases to import functions and transport constructors.
        # Four bounded passes catch short helper/alias chains without allowing
        # adversarial or reassigned names to make the inventory loop forever.
        for _ in range(4):
            for node in ast.walk(tree):
                if not isinstance(node, ast.Assign | ast.AnnAssign):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                value = node.value
                names = assigned_names(targets)
                if not names or value is None:
                    continue
                value_nodes = list(ast.walk(value))
                stores_dynamic_callable = any(
                    (isinstance(element, ast.Name) and element.id in dynamic_code_aliases)
                    or (
                        isinstance(element, ast.Attribute)
                        and element.attr in dynamic_code_symbols
                        and qualified_name(element.value, module_aliases) == "builtins"
                    )
                    for element in value_nodes
                )
                stores_http_callable = imports_http and any(
                    (isinstance(element, ast.Name) and element.id in http_callable_aliases)
                    or (isinstance(element, ast.Attribute) and element.attr in http_methods)
                    for element in value_nodes
                )
                if isinstance(value, ast.Tuple | ast.List) and stores_dynamic_callable:
                    dynamic_code_containers.update(names)
                    rendered_assignment = ast.unparse(node)
                    if rendered_assignment not in recorded_dynamic_containers:
                        findings["dynamic_code"].append((relative, rendered_assignment))
                        recorded_dynamic_containers.add(rendered_assignment)
                if isinstance(value, ast.Tuple | ast.List) and stores_http_callable:
                    http_callable_containers.update(names)
                    rendered_assignment = ast.unparse(node)
                    if rendered_assignment not in recorded_http_containers:
                        findings["http_calls"].append(
                            (
                                relative,
                                f"{enclosing_scope(node, scopes)}: {rendered_assignment}",
                            )
                        )
                        recorded_http_containers.add(rendered_assignment)
                if isinstance(value, ast.Name) and value.id in dynamic_code_containers:
                    dynamic_code_containers.update(names)
                    dynamic_code_aliases.update(names)
                if isinstance(value, ast.Name) and value.id in http_callable_containers:
                    http_callable_containers.update(names)
                    http_callable_aliases.update(names)
                for target in targets:
                    for target_name, element in assignment_pairs(target, value):
                        if isinstance(element, ast.Name):
                            if element.id in dynamic_code_aliases:
                                dynamic_code_aliases.add(target_name)
                            if element.id in http_callable_aliases:
                                http_callable_aliases.add(target_name)
                        if isinstance(element, ast.Attribute):
                            if (
                                element.attr in dynamic_code_symbols
                                and qualified_name(element.value, module_aliases) == "builtins"
                            ):
                                dynamic_code_aliases.add(target_name)
                            if imports_http and element.attr in http_methods:
                                http_callable_aliases.add(target_name)
                folded_string = constant_string(value, string_aliases)
                if folded_string is not None:
                    string_aliases.update(dict.fromkeys(names, folded_string))
                if isinstance(value, ast.Name) and value.id in import_module_aliases:
                    for name in names:
                        if name not in import_module_aliases:
                            import_module_aliases.add(name)
                if isinstance(value, ast.Name) and value.id in dynamic_code_aliases:
                    dynamic_code_aliases.update(names)
                if (
                    isinstance(value, ast.Attribute)
                    and value.attr in dynamic_code_symbols
                    and qualified_name(value.value, module_aliases) == "builtins"
                ):
                    dynamic_code_aliases.update(names)
                if imports_http and isinstance(value, ast.Attribute) and value.attr in http_methods:
                    http_callable_aliases.update(names)
                if isinstance(value, ast.Name) and value.id in http_callable_aliases:
                    http_callable_aliases.update(names)
                elif isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
                    module = module_aliases.get(value.value.id)
                    if value.attr == "__import__":
                        import_module_aliases.update(names)
                    if module == "importlib" and value.attr == "import_module":
                        for name in names:
                            if name not in import_module_aliases:
                                import_module_aliases.add(name)
                    if module is not None:
                        for name in names:
                            imported = (module, value.attr)
                            if symbol_aliases.get(name) != imported:
                                symbol_aliases[name] = imported
                elif isinstance(value, ast.Name) and value.id in symbol_aliases:
                    for name in names:
                        imported = symbol_aliases[value.id]
                        if symbol_aliases.get(name) != imported:
                            symbol_aliases[name] = imported

        for node in ast.walk(tree):
            parent = parents.get(id(node))
            is_direct_callee = isinstance(parent, ast.Call) and parent.func is node
            if not is_direct_callee and (
                (isinstance(node, ast.Name) and node.id in dynamic_code_aliases)
                or (
                    isinstance(node, ast.Attribute)
                    and node.attr in dynamic_code_symbols
                    and qualified_name(node.value, module_aliases) == "builtins"
                )
            ):
                findings["dynamic_code"].append((relative, ast.unparse(node)))
            if (
                not is_direct_callee
                and imports_http
                and (
                    (isinstance(node, ast.Name) and node.id in http_callable_aliases)
                    or (isinstance(node, ast.Attribute) and node.attr in http_methods)
                )
            ):
                findings["http_calls"].append(
                    (
                        relative,
                        f"{enclosing_scope(node, scopes)}: callable-reference {ast.unparse(node)}",
                    )
                )
            if isinstance(node, ast.Call):
                rendered = ast.unparse(node)
                if (isinstance(node.func, ast.Name) and node.func.id in dynamic_code_aliases) or (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in dynamic_code_symbols
                    and qualified_name(node.func.value, module_aliases) == "builtins"
                ):
                    findings["dynamic_code"].append((relative, rendered))
                dynamic = (
                    isinstance(node.func, ast.Name) and node.func.id in import_module_aliases
                ) or (
                    isinstance(node.func, ast.Attribute)
                    and (
                        node.func.attr == "__import__"
                        or (
                            node.func.attr == "import_module"
                            and isinstance(node.func.value, ast.Name)
                            and module_aliases.get(node.func.value.id) == "importlib"
                        )
                    )
                )
                if dynamic:
                    findings["dynamic_imports"].append((relative, rendered))
                    for argument in node.args:
                        imported_module = constant_string(argument, string_aliases)
                        if imported_module and imported_module.split(".")[0] in provider_modules:
                            findings["dynamic_provider_imports"].append((relative, rendered))

                if isinstance(node.func, ast.Name):
                    imported = symbol_aliases.get(node.func.id)
                    if imported and imported[0] == "smtplib" and imported[1] in raw_smtp_attributes:
                        findings["raw_smtp"].append((relative, rendered))
                    if imported in low_level_symbols:
                        findings["low_level_network"].append((relative, rendered))
                    if node.func.id in http_callable_aliases or (
                        imported
                        and imported[0].split(".")[0] in http_modules
                        and imported[1] in http_methods
                    ):
                        findings["http_calls"].append(
                            (relative, f"{enclosing_scope(node, scopes)}: {rendered}")
                        )
                elif isinstance(node.func, ast.Attribute):
                    qualified = qualified_name(node.func, module_aliases)
                    if qualified in {f"{module}.{symbol}" for module, symbol in low_level_symbols}:
                        findings["low_level_network"].append((relative, rendered))
                    if imports_http and node.func.attr in http_methods:
                        findings["http_calls"].append(
                            (relative, f"{enclosing_scope(node, scopes)}: {rendered}")
                        )

            if isinstance(node, ast.Attribute) and node.attr in raw_smtp_attributes:
                findings["raw_smtp"].append((relative, ast.unparse(node)))
            if isinstance(node, ast.Attribute) and node.attr in {"send", "sendall"}:
                findings["low_level_network"].append((relative, ast.unparse(node)))
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
            ):
                reflected = constant_string(node.args[1], string_aliases)
                target = ast.unparse(node.args[0])
                if reflected in {"__import__", "import_module"}:
                    findings["dynamic_imports"].append((relative, ast.unparse(node)))
                if reflected in dynamic_code_symbols:
                    findings["dynamic_code"].append((relative, ast.unparse(node)))
                if reflected in raw_smtp_attributes:
                    findings["raw_smtp"].append((relative, ast.unparse(node)))
                if reflected in {symbol for _, symbol in low_level_symbols}:
                    findings["low_level_network"].append((relative, ast.unparse(node)))
                if imports_http and reflected in http_methods:
                    findings["http_calls"].append(
                        (
                            relative,
                            f"{enclosing_scope(node, scopes)}: {ast.unparse(node)}",
                        )
                    )
                if reflected is None and "sys.modules[" in target:
                    findings["dynamic_imports"].append((relative, ast.unparse(node)))
                    findings["raw_smtp"].append((relative, ast.unparse(node)))
                    findings["low_level_network"].append((relative, ast.unparse(node)))
                if reflected is None and target in {"builtins", "__builtins__"}:
                    findings["dynamic_code"].append((relative, ast.unparse(node)))
            if isinstance(node, ast.Subscript):
                reflected = constant_string(node.slice, string_aliases)
                if reflected in {"__import__", "import_module"}:
                    findings["dynamic_imports"].append((relative, ast.unparse(node)))
                if reflected in dynamic_code_symbols:
                    findings["dynamic_code"].append((relative, ast.unparse(node)))
                if reflected in raw_smtp_attributes:
                    findings["raw_smtp"].append((relative, ast.unparse(node)))
                if reflected in {symbol for _, symbol in low_level_symbols}:
                    findings["low_level_network"].append((relative, ast.unparse(node)))
                if qualified_name(node.value, module_aliases) == "sys.modules":
                    findings["dynamic_imports"].append((relative, ast.unparse(node)))
                    if reflected and reflected.split(".")[0] in provider_modules:
                        findings["dynamic_provider_imports"].append((relative, ast.unparse(node)))
                if reflected is None and qualified_name(node.value, module_aliases) in {
                    "builtins",
                    "__builtins__",
                }:
                    findings["dynamic_code"].append((relative, ast.unparse(node)))

    return findings


def _assert_exact_transport_inventory(
    findings: dict[str, list[tuple[str, str]]],
    expected: dict[str, Collection[tuple[str, str]]],
) -> None:
    assert {name: Counter(items) for name, items in findings.items()} == {
        name: Counter(items) for name, items in expected.items()
    }


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("armed", "kill_switch_active"),
        ("missing", "kill_switch_state_missing"),
        ("error", "kill_switch_state_unavailable"),
    ],
)
def test_authority_refuses_armed_missing_and_database_error(mode: str, reason: str) -> None:
    with pytest.raises(EffectKillSwitchRefused, match=reason):
        require_communication_effect_enabled(_db(mode))


def test_authority_requests_a_shared_lock_and_binds_version() -> None:
    db = _db()
    assert require_communication_effect_enabled(db).version == 23
    locked = db.query.return_value.filter.return_value.with_for_update
    locked.assert_called_once_with(read=True)
    locked.return_value.populate_existing.assert_called_once_with()


def test_non_locking_database_is_refused() -> None:
    db = _db()
    db.get_bind.return_value.dialect.name = "sqlite"
    with pytest.raises(EffectKillSwitchRefused, match="kill_switch_locking_unavailable"):
        require_communication_effect_enabled(db)
    db.query.assert_not_called()


def test_bound_session_is_restored_after_nested_lifecycle() -> None:
    outer = _db()
    inner = _db()
    with bind_communication_effect_session(outer):
        with communication_effect_permit() as snapshot:
            assert snapshot.version == 23
        with bind_communication_effect_session(inner), communication_effect_permit():
            pass
        with communication_effect_permit():
            pass
    assert outer.query.call_count == 2
    assert inner.query.call_count == 1


def test_fallback_capacity_refuses_before_opening_a_database_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capacity = MagicMock()
    capacity.acquire.return_value = False
    monkeypatch.setattr(gate, "_fallback_capacity", capacity)
    with (
        pytest.raises(
            EffectKillSwitchRefused,
            match="communication_authority_capacity_exhausted",
        ),
        communication_effect_permit(),
    ):
        pass
    capacity.acquire.assert_called_once_with(timeout=gate._FALLBACK_WAIT_SECONDS)
    capacity.release.assert_not_called()


@pytest.mark.parametrize("failing_cleanup", ["rollback", "close", "rollback_and_close"])
def test_fallback_capacity_is_released_when_database_cleanup_raises(
    failing_cleanup: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.db import database

    capacity = MagicMock()
    capacity.acquire.return_value = True
    owned = _db()
    if failing_cleanup in {"rollback", "rollback_and_close"}:
        owned.rollback.side_effect = RuntimeError("rollback")
    if failing_cleanup in {"close", "rollback_and_close"}:
        owned.close.side_effect = RuntimeError("close")
    monkeypatch.setattr(gate, "_fallback_capacity", capacity)
    monkeypatch.setattr(database, "SessionLocal", MagicMock(return_value=owned))

    expected = "close" if "close" in failing_cleanup else "rollback"
    with pytest.raises(RuntimeError, match=expected), communication_effect_permit():
        pass

    owned.close.assert_called_once_with()
    capacity.release.assert_called_once_with()


class _TrackedSharedLock:
    """Small deterministic model of PostgreSQL shared/exclusive row locking."""

    def __init__(self) -> None:
        self.shared = threading.Event()
        self.release = threading.Event()
        self.exclusive = threading.Event()


def test_provider_lifecycle_finishes_before_arm_can_take_exclusive_lock() -> None:
    lock = _TrackedSharedLock()
    db = _db()

    def one_or_none():
        lock.shared.set()
        return SimpleNamespace(armed=False, version=23)

    (
        db.query.return_value.filter.return_value.with_for_update.return_value.populate_existing.return_value.one_or_none
    ).side_effect = one_or_none
    db.rollback.side_effect = lock.release.set

    provider_entered = threading.Event()
    provider_finish = threading.Event()

    def provider() -> None:
        with communication_effect_permit(db):
            provider_entered.set()
            provider_finish.wait(timeout=2)
        # A caller-owned session releases its transaction immediately after its
        # service finishes the provider handoff.
        db.rollback()

    def armer() -> None:
        lock.shared.wait(timeout=2)
        lock.release.wait(timeout=2)
        lock.exclusive.set()

    provider_thread = threading.Thread(target=provider)
    armer_thread = threading.Thread(target=armer)
    provider_thread.start()
    armer_thread.start()
    assert provider_entered.wait(timeout=2)
    assert not lock.exclusive.is_set()
    provider_finish.set()
    provider_thread.join(timeout=2)
    armer_thread.join(timeout=2)
    assert lock.exclusive.is_set()


@contextmanager
def _unexpected_provider_call(counter: list[str], name: str):
    counter.append(name)
    yield MagicMock()


@pytest.mark.parametrize("mode", ["armed", "missing", "error"])
def test_both_smtp_boundaries_make_zero_network_calls_when_refused(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.email import service as legacy_email
    from app.email_verify import sender

    calls: list[str] = []
    monkeypatch.delenv("MAIL_FAKE_DELIVERY", raising=False)
    monkeypatch.setenv("MAIL_HOST", "smtp.invalid")
    monkeypatch.setattr(
        mutations,
        "_smtp_client",
        lambda *args, **kwargs: _unexpected_provider_call(calls, "relay"),
    )
    with pytest.raises(EffectKillSwitchRefused):
        sender.send(
            to_address="person@example.com",
            subject="subject",
            text_body="body",
            db=_db(mode),
        )

    monkeypatch.setenv("SMTP_HOST", "smtp.invalid")
    monkeypatch.setenv("SMTP_PASSWORD", "configured")
    monkeypatch.setattr(legacy_email, "create_log", lambda *args, **kwargs: "log-1")
    monkeypatch.setattr(legacy_email, "update_log", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        mutations,
        "_smtp_client",
        lambda *args, **kwargs: _unexpected_provider_call(calls, "legacy"),
    )
    with pytest.raises(EffectKillSwitchRefused):
        legacy_email.send_email(
            to="person@example.com",
            subject="subject",
            html_body="body",
            db=_db(mode),
        )
    assert calls == []


def test_accepted_legacy_smtp_is_not_reported_failed_when_log_commit_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.email import service as legacy_email

    accepted: list[str] = []

    @contextmanager
    def smtp_connection(*_args, **_kwargs):
        smtp = MagicMock()
        smtp.send_message.side_effect = lambda _message: accepted.append("accepted") or {}
        yield smtp

    db = _db()
    db.commit.side_effect = RuntimeError("log commit failed")
    monkeypatch.setenv("SMTP_HOST", "smtp.invalid")
    monkeypatch.setenv("SMTP_PASSWORD", "configured")
    monkeypatch.setenv("SMTP_TLS", "false")
    monkeypatch.setattr(legacy_email, "create_log", lambda *args, **kwargs: "log-1")
    monkeypatch.setattr(legacy_email, "update_log", lambda *args, **kwargs: None)
    monkeypatch.setattr(mutations, "_smtp_client", smtp_connection)

    result = legacy_email.send_email(
        to="person@example.com",
        subject="subject",
        html_body="body",
        db=db,
    )

    assert result == {"sent": True, "log_id": "log-1", "log_persisted": False}
    assert accepted == ["accepted"]
    db.rollback.assert_called_once_with()


def test_accepted_legacy_smtp_is_not_retryable_when_transport_cleanup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.email import service as legacy_email

    accepted: list[str] = []

    class CleanupFailureSmtp:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            raise RuntimeError("smtp cleanup failed")

        def login(self, *_args):
            pass

        def send_message(self, _message):
            accepted.append("accepted")
            return {}

    db = _db()
    monkeypatch.setenv("SMTP_HOST", "smtp.invalid")
    monkeypatch.setenv("SMTP_PASSWORD", "configured")
    monkeypatch.setenv("SMTP_TLS", "false")
    monkeypatch.setattr(legacy_email, "create_log", lambda *args, **kwargs: "log-1")
    monkeypatch.setattr(legacy_email, "update_log", lambda *args, **kwargs: None)
    monkeypatch.setattr(mutations, "_smtp_client", CleanupFailureSmtp)

    result = legacy_email.send_email(
        to="person@example.com",
        subject="subject",
        html_body="body",
        db=db,
    )

    assert result["sent"] is True
    assert result["log_persisted"] is True
    assert accepted == ["accepted"]


def test_accepted_fallback_smtp_survives_authority_cleanup_failure_and_releases_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.db import database
    from app.email import service as legacy_email

    capacity = MagicMock()
    capacity.acquire.return_value = True
    owned = _db()
    owned.rollback.side_effect = RuntimeError("authority cleanup failed")
    accepted: list[str] = []

    @contextmanager
    def smtp_connection(*_args, **_kwargs):
        smtp = MagicMock()
        smtp.send_message.side_effect = lambda _message: accepted.append("accepted") or {}
        yield smtp

    monkeypatch.setattr(gate, "_fallback_capacity", capacity)
    monkeypatch.setattr(database, "SessionLocal", MagicMock(return_value=owned))
    monkeypatch.setenv("SMTP_HOST", "smtp.invalid")
    monkeypatch.setenv("SMTP_PASSWORD", "configured")
    monkeypatch.setenv("SMTP_TLS", "false")
    monkeypatch.setattr(legacy_email, "create_log", lambda *args, **kwargs: "log-1")
    monkeypatch.setattr(legacy_email, "update_log", lambda *args, **kwargs: None)
    monkeypatch.setattr(mutations, "_smtp_client", smtp_connection)

    result = legacy_email.send_email(
        to="person@example.com",
        subject="subject",
        html_body="body",
    )

    assert result["sent"] is True
    assert result["cleanup_error"] == "RuntimeError"
    assert accepted == ["accepted"]
    capacity.release.assert_called_once_with()


def test_smtp_data_final_response_loss_is_indeterminate_after_payload_handoff() -> None:
    with communication_effect_permit(_db()) as authority:
        smtp = object.__new__(mutations._IndeterminateAwareSMTP)
        smtp._communication_effect_authority = authority
        smtp.putcmd = MagicMock()
        smtp.send = MagicMock()
        smtp.getreply = MagicMock(
            side_effect=[
                (354, b"send data"),
                mutations.smtplib.SMTPServerDisconnected("final response lost"),
            ]
        )

        with pytest.raises(
            mutations.CommunicationProviderIndeterminateError,
            match="smtp_final_ack_indeterminate",
        ):
            smtp.data(b"Subject: proof\r\n\r\nbody")

    smtp.send.assert_called_once()
    assert smtp.send.call_args.args[0].endswith(b"\r\n.\r\n")


def test_private_smtp_transport_requires_live_authority_before_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network_constructor = MagicMock(return_value=None)
    monkeypatch.setattr(mutations.smtplib.SMTP, "__init__", network_constructor)
    connection = {
        "host": "smtp.invalid",
        "port": 587,
        "timeout": 1.0,
    }

    with pytest.raises(TypeError):
        mutations._IndeterminateAwareSMTP(**connection)
    with pytest.raises(EffectKillSwitchRefused, match="authority_missing"):
        mutations._IndeterminateAwareSMTP(object(), **connection)

    with communication_effect_permit(_db()) as expired_authority:
        pass
    with pytest.raises(EffectKillSwitchRefused, match="authority_inactive"):
        mutations._IndeterminateAwareSMTP(expired_authority, **connection)
    network_constructor.assert_not_called()

    with communication_effect_permit(_db()) as authority:
        smtp = mutations._IndeterminateAwareSMTP(authority, **connection)
    network_constructor.assert_called_once_with(
        host="smtp.invalid",
        port=587,
        timeout=1.0,
    )

    smtp.putcmd = MagicMock()
    with pytest.raises(EffectKillSwitchRefused, match="authority_inactive"):
        smtp.data(b"Subject: proof\r\n\r\nbody")
    smtp.putcmd.assert_not_called()


def test_sender_preserves_smtp_final_ack_indeterminate_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.email_verify import sender

    class FinalAckLost:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def ehlo(self):
            return None

        def send_message(self, _message):
            raise mutations.CommunicationProviderIndeterminateError(
                "smtp",
                "smtp_final_ack_indeterminate",
                "final acknowledgement lost",
            )

    monkeypatch.delenv("MAIL_FAKE_DELIVERY", raising=False)
    monkeypatch.setattr(mutations, "_smtp_client", lambda *_args: FinalAckLost())
    with pytest.raises(sender.SmtpRelayIndeterminateError):
        sender.send(
            to_address="person@example.com",
            subject="subject",
            text_body="body",
            db=_db(),
        )


def test_legacy_smtp_pre_acceptance_failure_remains_delivery_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.email import service as legacy_email
    from fastapi import HTTPException

    db = _db()
    monkeypatch.setenv("SMTP_HOST", "smtp.invalid")
    monkeypatch.setenv("SMTP_PASSWORD", "configured")
    monkeypatch.setenv("SMTP_TLS", "false")
    monkeypatch.setattr(legacy_email, "create_log", lambda *args, **kwargs: "log-1")
    monkeypatch.setattr(legacy_email, "update_log", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        mutations,
        "_smtp_client",
        MagicMock(side_effect=OSError("connect failed")),
    )

    with pytest.raises(HTTPException, match="email_delivery_failed"):
        legacy_email.send_email(
            to="person@example.com",
            subject="subject",
            html_body="body",
            db=db,
        )


@pytest.mark.parametrize("mode", ["armed", "missing", "error"])
def test_twilio_call_boundary_makes_zero_provider_calls_when_refused(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.voice import twilio_client

    creates: list[dict] = []

    monkeypatch.setattr(
        mutations,
        "_twilio_client",
        MagicMock(side_effect=AssertionError("client construction is forbidden")),
    )
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "sid")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "token")
    with pytest.raises(EffectKillSwitchRefused):
        twilio_client.place_outbound_call(
            from_number="+31200000000",
            to_number="+31600000000",
            twiml_url="https://api.example/twiml",
            status_callback_url="https://api.example/status",
            db=_db(mode),
        )
    assert creates == []


@pytest.mark.parametrize("mode", ["armed", "missing", "error"])
def test_sms_provider_boundaries_make_zero_provider_calls_when_refused(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.voice.verification.channels import sms_at, sms_twilio

    twilio_creates: list[dict] = []
    twilio = sms_twilio.SmsTwilioChannel()
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "sid")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "token")
    monkeypatch.setenv("TWILIO_VERIFY_SERVICE_SID", "verify-service")
    monkeypatch.setattr(
        mutations,
        "_twilio_client",
        MagicMock(side_effect=AssertionError("client construction is forbidden")),
    )

    at_sends: list[dict] = []
    at = sms_at.AfricasTalkingSmsChannel()
    monkeypatch.setattr(at, "is_configured", lambda: True)
    monkeypatch.setattr(at, "supports_recipient", lambda recipient: True)
    monkeypatch.setattr(sms_at, "_generate_or_fetch_otp_for", lambda recipient: "123456")

    with bind_communication_effect_session(_db(mode)), pytest.raises(EffectKillSwitchRefused):
        twilio.start(recipient="+31600000000")
    with bind_communication_effect_session(_db(mode)), pytest.raises(EffectKillSwitchRefused):
        twilio.check(recipient="+31600000000", code="123456")
    with bind_communication_effect_session(_db(mode)), pytest.raises(EffectKillSwitchRefused):
        at.start(recipient="+31600000000")
    assert twilio_creates == []
    assert at_sends == []


def test_fake_email_sink_remains_available_without_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.email_verify import sender

    monkeypatch.setenv("MAIL_FAKE_DELIVERY", "true")
    monkeypatch.setattr(
        sender,
        "communication_effect_permit",
        MagicMock(side_effect=AssertionError("fake sink must not read authority")),
    )
    result = sender.send(
        to_address="person@example.com",
        subject="subject",
        text_body="body",
    )
    assert result.provider == "smtp_relay_fake"
    assert result.accepted is True


@pytest.mark.parametrize("ack_lost_after_commit", [False, True])
def test_mfa_notification_acceptance_commit_failure_is_reconciled_without_resend(
    ack_lost_after_commit: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.admin.safety_controls import mfa_recovery as recovery
    from app.db.mfa_recovery_models import (
        MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN,
        MFA_NOTIFICATION_PENDING,
        MFA_NOTIFICATION_SENT,
        MfaRecoveryNotificationOutbox,
        MfaRecoveryRequest,
    )

    db_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    MfaRecoveryRequest.__table__.create(db_engine)
    MfaRecoveryNotificationOutbox.__table__.create(db_engine)
    TestSession = sessionmaker(bind=db_engine)
    setup = TestSession()
    outbox_id = "outbox-commit-unknown" if not ack_lost_after_commit else "outbox-ack-lost"
    recovery_request_id = f"recovery-{outbox_id}"
    setup.add(
        MfaRecoveryNotificationOutbox(
            id=outbox_id,
            recovery_request_id=recovery_request_id,
            org_id="org-test",
            target_user_id="user-test",
            idempotency_key=outbox_id,
            recipient="person@example.com",
            subject="MFA reset",
            text_body="reset body",
            message_id=f"<{outbox_id}@youtab.io>",
            status=MFA_NOTIFICATION_PENDING,
        )
    )
    setup.commit()
    setup.close()

    sends: list[str] = []
    monkeypatch.setattr(
        recovery,
        "smtp_send",
        lambda **kwargs: (
            sends.append(kwargs["message_id"]) or SimpleNamespace(message_id=kwargs["message_id"])
        ),
    )

    class FailingAcknowledgementSession:
        def __init__(self) -> None:
            self.inner = TestSession()
            self.commits = 0

        def __getattr__(self, name: str):
            return getattr(self.inner, name)

        def commit(self) -> None:
            self.commits += 1
            if self.commits == 2:
                if ack_lost_after_commit:
                    self.inner.commit()
                raise RuntimeError("delivery acknowledgement unavailable")
            self.inner.commit()

    first = True

    def session_factory():
        nonlocal first
        if first:
            first = False
            return FailingAcknowledgementSession()
        return TestSession()

    if ack_lost_after_commit:
        assert (
            recovery.deliver_mfa_recovery_notification(outbox_id, session_factory=session_factory)
            == MFA_NOTIFICATION_SENT
        )
    else:
        with pytest.raises(recovery.RecoveryNotificationIndeterminate):
            recovery.deliver_mfa_recovery_notification(outbox_id, session_factory=session_factory)
        proof = TestSession()
        assert proof.get(MfaRecoveryNotificationOutbox, outbox_id).status == (
            MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN
        )
        proof.close()

    assert (
        recovery.retry_mfa_recovery_notification(
            recovery_request_id,
            session_factory=TestSession,
        )
        == MFA_NOTIFICATION_SENT
    )
    assert sends == [f"<{outbox_id}@youtab.io>"]
    proof = TestSession()
    assert proof.get(MfaRecoveryNotificationOutbox, outbox_id).status == MFA_NOTIFICATION_SENT
    proof.close()
    db_engine.dispose()


def test_stale_sending_notification_never_becomes_sent_or_retries_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.admin.safety_controls import mfa_recovery as recovery
    from app.db.mfa_recovery_models import (
        MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN,
        MFA_NOTIFICATION_SENDING,
        MfaRecoveryNotificationOutbox,
        MfaRecoveryRequest,
    )

    db_engine = create_engine("sqlite://", poolclass=StaticPool)
    MfaRecoveryRequest.__table__.create(db_engine)
    MfaRecoveryNotificationOutbox.__table__.create(db_engine)
    TestSession = sessionmaker(bind=db_engine)
    setup = TestSession()
    setup.add(
        MfaRecoveryNotificationOutbox(
            id="outbox-stale-sending",
            recovery_request_id="recovery-stale-sending",
            org_id="org-test",
            target_user_id="user-test",
            idempotency_key="stale-sending",
            recipient="person@example.com",
            subject="MFA reset",
            text_body="reset body",
            message_id="<stale-sending@youtab.io>",
            status=MFA_NOTIFICATION_SENDING,
            attempt_count=1,
        )
    )
    setup.commit()
    setup.close()
    send = MagicMock(side_effect=AssertionError("indeterminate delivery must not resend"))
    monkeypatch.setattr(recovery, "smtp_send", send)

    for _attempt in range(2):
        with pytest.raises(recovery.RecoveryNotificationIndeterminate):
            recovery.deliver_mfa_recovery_notification(
                "outbox-stale-sending",
                session_factory=TestSession,
            )

    proof = TestSession()
    assert proof.get(MfaRecoveryNotificationOutbox, "outbox-stale-sending").status == (
        MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN
    )
    proof.close()
    send.assert_not_called()
    db_engine.dispose()


def test_mfa_smtp_final_ack_loss_and_retry_make_one_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.admin.safety_controls import mfa_recovery as recovery
    from app.db.mfa_recovery_models import (
        MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN,
        MFA_NOTIFICATION_PENDING,
        MfaRecoveryNotificationOutbox,
        MfaRecoveryRequest,
    )
    from app.email_verify.sender import SmtpRelayIndeterminateError

    db_engine = create_engine("sqlite://", poolclass=StaticPool)
    MfaRecoveryRequest.__table__.create(db_engine)
    MfaRecoveryNotificationOutbox.__table__.create(db_engine)
    TestSession = sessionmaker(bind=db_engine)
    setup = TestSession()
    setup.add(
        MfaRecoveryNotificationOutbox(
            id="outbox-final-ack-lost",
            org_id="org-test",
            target_user_id="user-test",
            idempotency_key="final-ack-lost",
            recipient="person@example.com",
            subject="MFA reset",
            text_body="reset body",
            message_id="<final-ack-lost@youtab.io>",
            status=MFA_NOTIFICATION_PENDING,
        )
    )
    setup.commit()
    setup.close()
    handoffs: list[str] = []

    def final_ack_lost(**kwargs):
        handoffs.append(kwargs["message_id"])
        raise SmtpRelayIndeterminateError(
            "smtp_final_ack_indeterminate",
            "SMTP DATA outcome is unknown",
        )

    monkeypatch.setattr(recovery, "smtp_send", final_ack_lost)
    with pytest.raises(recovery.RecoveryNotificationIndeterminate):
        recovery.deliver_mfa_recovery_notification(
            "outbox-final-ack-lost",
            session_factory=TestSession,
        )
    with pytest.raises(recovery.RecoveryNotificationIndeterminate):
        recovery.deliver_mfa_recovery_notification(
            "outbox-final-ack-lost",
            session_factory=TestSession,
        )

    proof = TestSession()
    row = proof.get(MfaRecoveryNotificationOutbox, "outbox-final-ack-lost")
    assert row.status == MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN
    assert row.provider_message_id is None
    assert row.accepted_at is None
    assert row.attempt_count == 1
    proof.close()
    assert handoffs == ["<final-ack-lost@youtab.io>"]
    db_engine.dispose()


def test_mfa_crash_before_recording_final_ack_loss_still_never_resends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.admin.safety_controls import mfa_recovery as recovery
    from app.db.mfa_recovery_models import (
        MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN,
        MFA_NOTIFICATION_PENDING,
        MfaRecoveryNotificationOutbox,
        MfaRecoveryRequest,
    )
    from app.email_verify.sender import SmtpRelayIndeterminateError

    db_engine = create_engine("sqlite://", poolclass=StaticPool)
    MfaRecoveryRequest.__table__.create(db_engine)
    MfaRecoveryNotificationOutbox.__table__.create(db_engine)
    TestSession = sessionmaker(bind=db_engine)
    setup = TestSession()
    setup.add(
        MfaRecoveryNotificationOutbox(
            id="outbox-final-ack-crash",
            org_id="org-test",
            target_user_id="user-test",
            idempotency_key="final-ack-crash",
            recipient="person@example.com",
            subject="MFA reset",
            text_body="reset body",
            message_id="<final-ack-crash@youtab.io>",
            status=MFA_NOTIFICATION_PENDING,
        )
    )
    setup.commit()
    setup.close()
    handoffs: list[str] = []

    def final_ack_lost(**kwargs):
        handoffs.append(kwargs["message_id"])
        raise SmtpRelayIndeterminateError(
            "smtp_final_ack_indeterminate",
            "SMTP DATA outcome is unknown",
        )

    monkeypatch.setattr(recovery, "smtp_send", final_ack_lost)
    monkeypatch.setattr(
        recovery,
        "_mark_notification_provider_outcome_unknown",
        MagicMock(side_effect=SystemExit("simulated process crash")),
    )
    with pytest.raises(SystemExit, match="simulated process crash"):
        recovery.deliver_mfa_recovery_notification(
            "outbox-final-ack-crash",
            session_factory=TestSession,
        )

    with pytest.raises(recovery.RecoveryNotificationIndeterminate):
        recovery.deliver_mfa_recovery_notification(
            "outbox-final-ack-crash",
            session_factory=TestSession,
        )

    proof = TestSession()
    row = proof.get(MfaRecoveryNotificationOutbox, "outbox-final-ack-crash")
    assert row.status == MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN
    assert row.provider_message_id is None
    assert row.accepted_at is None
    assert row.attempt_count == 1
    proof.close()
    assert handoffs == ["<final-ack-crash@youtab.io>"]
    db_engine.dispose()


def test_legacy_voice_provider_does_not_turn_authority_denial_into_simulation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.voice import providers, twilio_client

    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "sid")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "token")
    monkeypatch.setattr(
        twilio_client,
        "place_outbound_call",
        MagicMock(side_effect=EffectKillSwitchRefused("kill_switch_active")),
    )
    simulated = MagicMock(side_effect=AssertionError("must not simulate denial"))
    monkeypatch.setattr(providers.SimulatedProvider, "call", simulated)

    with pytest.raises(EffectKillSwitchRefused, match="kill_switch_active"):
        providers.TwilioProvider().call(
            from_number="+31200000000",
            to_number="+31600000000",
            display_name="Youtab",
            message="hello",
            voice_id="voice",
        )
    simulated.assert_not_called()


def _invoke_registered_mutation(name: str, authority: object, calls: list[str]) -> None:
    mutation = mutations.COMMUNICATION_PROVIDER_MUTATIONS[name]
    if name == "smtp.send_message":
        mutation(
            authority,
            object(),
            "relay",
        )
    elif name in {"twilio.calls.create", "twilio.verify.start"}:
        mutation(
            authority,
            create_args={"to": "+31600000000"},
        )
    elif name == "twilio.verify.check":
        mutation(
            authority,
            recipient="+31600000000",
            code="123456",
        )
    elif name == "africas_talking.sms.send":
        mutation(
            authority,
            message="code",
            recipients=["+31600000000"],
            sender_id=None,
            timeout=10,
        )
    else:  # pragma: no cover - registry growth must update this proof
        raise AssertionError(f"unproved communication mutation: {name}")


def test_every_registered_mutation_makes_zero_network_calls_without_live_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    smtp_constructor = MagicMock(side_effect=AssertionError("SMTP construction forbidden"))
    twilio_constructor = MagicMock(side_effect=AssertionError("Twilio construction forbidden"))
    at_initialize = MagicMock(side_effect=AssertionError("AT initialization forbidden"))
    monkeypatch.setattr(mutations, "_smtp_client", smtp_constructor)
    monkeypatch.setattr(mutations, "_twilio_client", twilio_constructor)
    monkeypatch.setitem(
        sys.modules,
        "africastalking",
        SimpleNamespace(initialize=at_initialize, SMS=MagicMock()),
    )
    with communication_effect_permit(_db()) as authority:
        live_authority = authority

    for name, mutation in mutations.COMMUNICATION_PROVIDER_MUTATIONS.items():
        assert not hasattr(mutation, "__wrapped__")
        with pytest.raises(EffectKillSwitchRefused, match="authority"):
            _invoke_registered_mutation(name, object(), calls)
        with pytest.raises(EffectKillSwitchRefused, match="authority"):
            _invoke_registered_mutation(name, live_authority, calls)

    assert calls == []
    smtp_constructor.assert_not_called()
    twilio_constructor.assert_not_called()
    at_initialize.assert_not_called()


def test_transport_boundary_returns_no_raw_twilio_resource(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = SimpleNamespace(
        sid="CA-test",
        status="queued",
        direction="outbound-api",
        from_formatted="+31200000000",
        to_formatted="+31600000000",
        uri="/Calls/CA-test.json",
        dangerous_client=object(),
    )
    client = SimpleNamespace(calls=SimpleNamespace(create=lambda **_kwargs: raw))
    monkeypatch.setattr(mutations, "_twilio_client", lambda _authority: client)

    with communication_effect_permit(_db()) as authority:
        result = mutations.twilio_create_call(
            authority,
            create_args={"to": "+31600000000"},
        )

    assert isinstance(result, mutations.TwilioCallResult)
    assert result.sid == "CA-test"
    assert not hasattr(result, "dangerous_client")
    assert not hasattr(result, "__dict__")


def test_private_twilio_constructor_requires_live_authority_before_sdk_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    imported = MagicMock(side_effect=AssertionError("SDK import/construction forbidden"))
    monkeypatch.setitem(sys.modules, "twilio.rest", SimpleNamespace(Client=imported))
    with pytest.raises(EffectKillSwitchRefused, match="authority"):
        mutations._twilio_client(object())
    imported.assert_not_called()


def test_twilio_recording_read_refuses_non_provider_destination_before_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http_constructor = MagicMock(side_effect=AssertionError("HTTP must stay zero"))
    monkeypatch.setitem(sys.modules, "httpx", SimpleNamespace(Client=http_constructor))
    with pytest.raises(mutations.CommunicationProviderError) as exc_info:
        mutations.twilio_fetch_recording_bytes("https://attacker.example/recording")
    assert exc_info.value.code == "recording_destination_refused"
    http_constructor.assert_not_called()


def test_known_communication_provider_primitives_have_one_closed_registry() -> None:
    """SDKs, construction and provider destinations have one boundary."""
    app_root = Path(__file__).resolve().parents[2] / "app"
    central = "security/communication_provider_mutations.py"
    _assert_exact_transport_inventory(
        _scan_dynamic_and_raw_communication_transports(app_root),
        {
            "dynamic_imports": {
                ("db/model_registry.py", "importlib.import_module(name)"),
                # CP-02: cognition admin eagerly imports the fixed internal set
                # of limit-owning modules (_LIMIT_OWNING_MODULES) so their
                # cognitive-ceiling limits register — a controlled import over a
                # constant module list, the same benign pattern as the model
                # registry above; no external / caller-controlled name.
                ("admin/cognition_service.py", "importlib.import_module(name)"),
            },
            "dynamic_code": set(),
            "dynamic_provider_imports": set(),
            "http_calls": {
                (
                    "core/router.py",
                    "chat: client.post(f'{self._base_url}/api/generate', json={'model': self._model, 'prompt': message, 'stream': False})",
                ),
                (
                    central,
                    "africas_talking_send: sdk.send(message=message, recipients=recipients, sender_id=sender_id, timeout=timeout)",
                ),
                (central, "data: self.send(payload)"),
                (
                    "auth/oauth_service.py",
                    "_exchange_code_for_id_token: client.post(GOOGLE_TOKEN_URL, data=payload, headers={'Accept': 'application/json'})",
                ),
                (
                    "providers/ollama_provider.py",
                    "chat: client.post(OLLAMA_URL, json={'model': OLLAMA_MODEL, 'prompt': message, 'stream': False})",
                ),
                ("admin/engine_service.py", "chat_via_engine: client.send(request)"),
                (
                    "agent_call_wallet/mollie_client.py",
                    "create_payment: client.post(f'{MOLLIE_API_BASE}/payments', json=body, headers=_mutation_headers(idempotency_key))",
                ),
                (
                    "agent_call_wallet/mollie_client.py",
                    "create_customer: client.post(f'{MOLLIE_API_BASE}/customers', json=body, headers=_mutation_headers(idempotency_key))",
                ),
                (
                    "voice/streaming/elevenlabs_tts.py",
                    "synthesise: client.stream('POST', url, headers=headers, json=body)",
                ),
                (
                    "youtab_chat/executors/openai_compat.py",
                    "stream: client.stream('POST', self._chat_path(), json=payload)",
                ),
                (
                    "youtab_chat/executors/openai_compat.py",
                    "execute: client.post(self._chat_path(), json=payload)",
                ),
                # AR-PROD-01: the AgentRuntimeConnector's signed, service-authed
                # boundary to the Youtab Agent Runtime engine. Internal
                # orchestration (not an external comms provider), so it is
                # correctly outside the communication kill-switch registry — but
                # it IS a known raw transport and must be accounted for here.
                (
                    "agents/runtime_connector.py",
                    "_request: self._client.request(method, url, headers=headers, "
                    "params=dict(params) if params else None, "
                    "content=body_bytes if json_body is not None else None)",
                ),
                (
                    "agents/runtime_connector.py",
                    "get_artifact_content: self._client.request('GET', url, headers=headers)",
                ),
                # WP-13 verifier separation: this is the purpose-keyed,
                # signed internal authority channel, not a communication
                # provider effect. Keeping it in the closed raw-transport
                # inventory makes any future destination or call shape change
                # explicit instead of silently widening network authority.
                (
                    "learning_authority/internal_transport.py",
                    "call_internal_authority: httpx.post(base_url + path, "
                    "content=payload, headers={'content-type': 'application/json', "
                    "'x-youtab-authority-audience': audience, "
                    "'x-youtab-authority-timestamp': timestamp, "
                    "'x-youtab-authority-signature': signature}, timeout=10.0)",
                ),
                # MinerU OCR uses a configured internal service. Keep its raw
                # transport calls in the closed inventory as their shape changes.
                (
                    "files/mineru_client.py",
                    "extract_markdown: client.post(f'{base}/v1/parse/jobs', "
                    "json=payload, timeout=_remaining_timeout(deadline))",
                ),
                (
                    "files/mineru_client.py",
                    "_read_capped: client.stream('GET', url, timeout=_remaining_timeout(deadline))",
                ),
                # Brave web search: external HTTP to a FIXED endpoint constant (not
                # a request-supplied URL), key in a header, streamed with a bounded
                # read. Kept in the closed inventory so any change to its shape or
                # destination is explicit.
                (
                    "websearch/brave_client.py",
                    "brave_search: client.stream('GET', _ENDPOINT, params=params, "
                    "headers=headers, timeout=timeout_seconds)",
                ),
            },
            "raw_smtp": {
                (central, "smtplib.SMTP"),
                (central, "smtp.send_message"),
            },
            "low_level_network": [
                ("admin/engine_service.py", "client.send"),
                ("auth/password_reset_service.py", "sender.send"),
                ("auth/register_service.py", "sender.send"),
                ("auth/step_up_service.py", "email_sender.send"),
                ("email_verify/service.py", "sender.send"),
                (central, "sdk.send"),
                (central, "self.send"),
                (
                    "superadmin/insights_routes.py",
                    "asyncio.open_connection(parsed.hostname, parsed.port or 6379, "
                    "ssl=parsed.scheme == 'rediss')",
                ),
                ("voice/streaming/deepgram_stt.py", "ws.send"),
                ("voice/streaming/deepgram_stt.py", "ws.send"),
                ("voice/streaming/realtime_relay.py", "openai_ws.send"),
                ("voice/streaming/realtime_relay.py", "openai_ws.send"),
                ("voice/streaming/realtime_relay.py", "openai_ws.send"),
            ],
            "socket_imports": {
                ("security/outbound_url.py", "import socket"),
                # CP-02: durable multi-worker leases derive a worker identity from
                # socket.gethostname()/pid/uuid (not a network connection) — the
                # same read-only host-identity use the outbound-URL guard above
                # already relies on.
                ("agents/leases.py", "import socket"),
            },
        },
    )
    expected_registry = {
        "africas_talking.sms.send",
        "smtp.send_message",
        "twilio.calls.create",
        "twilio.verify.check",
        "twilio.verify.start",
    }
    assert set(mutations.COMMUNICATION_PROVIDER_MUTATIONS) == expected_registry
    assert set(mutations.COMMUNICATION_PROVIDER_READS) == {
        "africas_talking.profile.configured",
        "smtp.profile.configured",
        "twilio.profile.configured",
        "twilio.recordings.fetch",
    }

    raw_suffixes = {
        ".calls.create",
        ".send_message",
        ".verification_checks.create",
        ".verifications.create",
        "sdk.send",
    }
    raw_references: list[tuple[str, str]] = []
    dynamic_bypasses: list[tuple[str, str]] = []
    provider_imports: list[tuple[str, str]] = []
    http_transport_modules: set[str] = set()
    central_reflection_bypasses: list[str] = []
    outbound_config_bypasses: list[tuple[str, str]] = []
    boundary_imports: dict[str, set[str]] = {}
    boundary_import_aliases: list[tuple[str, str, str]] = []
    boundary_module_imports: list[tuple[str, str]] = []
    private_smtp_constructor_calls: list[tuple[str, int]] = []
    provider_roots = {"smtplib", "twilio", "africastalking"}
    http_roots = {"httpx", "requests", "aiohttp"}
    outbound_config_names = {
        "AT_API_KEY",
        "AT_USERNAME",
        "MAIL_HOST",
        "SMTP_HOST",
        "SMTP_PASSWORD",
        "SMTP_PORT",
        "SMTP_TIMEOUT",
        "SMTP_TLS",
        "SMTP_USERNAME",
        "TWILIO_ACCOUNT_SID",
        "TWILIO_AUTH_TOKEN",
        "TWILIO_VERIFY_SERVICE_SID",
    }

    for path in app_root.rglob("*.py"):
        relative = path.relative_to(app_root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = {alias.name.split(".")[0] for alias in node.names}
                for root in roots & provider_roots:
                    provider_imports.append((relative, root))
                if roots & http_roots:
                    http_transport_modules.add(relative)
                for alias in node.names:
                    if alias.name == "app.security.communication_provider_mutations":
                        boundary_module_imports.append((relative, alias.asname or ""))
            if isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in provider_roots:
                    provider_imports.append((relative, root))
                if root in http_roots:
                    http_transport_modules.add(relative)
                if node.module == "app.security.communication_provider_mutations":
                    boundary_imports.setdefault(relative, set()).update(
                        alias.name for alias in node.names
                    )
                    boundary_import_aliases.extend(
                        (relative, alias.name, alias.asname)
                        for alias in node.names
                        if alias.asname is not None
                    )
                if any(alias.name == "communication_provider_mutations" for alias in node.names):
                    boundary_module_imports.append((relative, node.module))
            if isinstance(node, ast.Attribute):
                referenced = ast.unparse(node)
                if any(referenced.endswith(suffix) for suffix in raw_suffixes):
                    raw_references.append((relative, referenced))
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "_IndeterminateAwareSMTP"
            ):
                private_smtp_constructor_calls.append((relative, node.lineno))
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in {"create", "send", "send_message"}
            ):
                dynamic_bypasses.append((relative, ast.unparse(node)))
            if (
                relative == central
                and isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"getattr", "vars"}
            ):
                central_reflection_bypasses.append(ast.unparse(node))
            if (
                relative != central
                and isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "os"
                and node.func.attr == "getenv"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in outbound_config_names
            ):
                outbound_config_bypasses.append((relative, str(node.args[0].value)))

    assert set(raw_references) == {
        (central, "sdk.send"),
        (central, "smtp.send_message"),
        (central, "client.calls.create"),
        (central, "service.verification_checks.create"),
        (central, "service.verifications.create"),
    }
    assert len(raw_references) == 5
    assert dynamic_bypasses == []
    assert central_reflection_bypasses == []
    assert boundary_module_imports == []
    assert boundary_import_aliases == []
    assert not any(
        imported.startswith("_")
        for imported_names in boundary_imports.values()
        for imported in imported_names
    )
    # These two reads authenticate inbound Twilio webhook/media traffic; they
    # do not construct a client or open an outbound destination. The auth-token
    # read belongs to the shared request-auth boundary used by both transports.
    # Ongoing media remains explicitly outside the mutation switch's revocation
    # scope.
    assert set(outbound_config_bypasses) == {
        ("voice/streaming/bridge.py", "TWILIO_ACCOUNT_SID"),
        ("voice/request_auth.py", "TWILIO_AUTH_TOKEN"),
    }
    assert set(provider_imports) == {
        (central, "africastalking"),
        (central, "smtplib"),
        (central, "twilio"),
        # RequestValidator authenticates inbound provider traffic; it cannot
        # construct an outbound provider client or perform an effect.
        ("voice/request_auth.py", "twilio"),
    }
    # Exact transport inventory catches variable-URL raw clients; a future
    # communication adapter cannot hide its destination behind an alias.
    assert http_transport_modules == {
        "admin/engine_service.py",
        "agent_call_wallet/mollie_client.py",
        "agents/runtime_connector.py",  # AR-PROD-01 signed engine boundary
        "auth/oauth_service.py",
        "core/router.py",
        "files/mineru_client.py",  # configured internal OCR service
        "learning_authority/internal_transport.py",  # signed internal authority boundary
        "providers/ollama_provider.py",
        central,
        "voice/streaming/elevenlabs_tts.py",
        "websearch/brave_client.py",  # external Brave web search (fixed endpoint)
        "youtab_chat/executors/ollama.py",
        "youtab_chat/executors/openai_compat.py",
        "youtab_chat/runtime_availability.py",
    }

    adapter_calls = {
        "email/service.py": {"smtp_profile_is_configured", "smtp_send_message"},
        "email_verify/sender.py": {"smtp_send_message"},
        "voice/providers.py": {"twilio_profile_is_configured"},
        "voice/twilio_client.py": {
            "twilio_create_call",
            "twilio_fetch_recording_bytes",
        },
        "voice/verification/channels/email_smtp.py": {"smtp_profile_is_configured"},
        "voice/verification/channels/sms_at.py": {
            "africas_talking_profile_is_configured",
            "africas_talking_send",
        },
        "voice/verification/channels/sms_twilio.py": {
            "twilio_check_verification",
            "twilio_profile_is_configured",
            "twilio_start_verification",
        },
    }
    assert set(boundary_imports) == set(adapter_calls)
    auxiliary_imports = {
        "email/service.py": {"CommunicationProviderIndeterminateError"},
        "email_verify/sender.py": {
            "CommunicationProviderError",
            "CommunicationProviderIndeterminateError",
        },
        "voice/twilio_client.py": {"CommunicationProviderError"},
        "voice/verification/channels/sms_twilio.py": {"CommunicationProviderError"},
    }
    for relative, required_calls in adapter_calls.items():
        tree = ast.parse((app_root / relative).read_text(encoding="utf-8"))
        calls = {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
        assert required_calls <= calls
        # Callers may import only their registered inert primitives. Private
        # constructors/modules would re-open alias/getattr/vars bypasses.
        assert boundary_imports[relative] == required_calls | auxiliary_imports.get(relative, set())

    central_tree = ast.parse((app_root / central).read_text(encoding="utf-8"))
    smtp_factory = next(
        node
        for node in central_tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == "_smtp_client"
    )
    assert private_smtp_constructor_calls == [
        (central, call.lineno)
        for call in ast.walk(smtp_factory)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "_IndeterminateAwareSMTP"
    ]
    assert len(private_smtp_constructor_calls) == 1


@pytest.mark.parametrize(
    ("source", "violations"),
    [
        (
            "relay = __import__('smtplib').SMTP('smtp.invalid'); "
            "relay.sendmail('a@example.com', ['b@example.com'], 'body')\n",
            {"dynamic_imports", "dynamic_provider_imports", "raw_smtp"},
        ),
        (
            "import importlib as loader\n"
            "relay = loader.import_module('smtplib').SMTP_SSL('smtp.invalid')\n",
            {"dynamic_imports", "dynamic_provider_imports", "raw_smtp"},
        ),
        (
            "module = __import__('twilio.rest', fromlist=['Client'])\n"
            "module.Client('sid', 'token')\n",
            {"dynamic_imports", "dynamic_provider_imports"},
        ),
        (
            "sdk = __import__('africastalking')\n",
            {"dynamic_imports", "dynamic_provider_imports"},
        ),
        (
            "loader = __import__\nrelay_module = loader('smtplib')\n",
            {"dynamic_imports", "dynamic_provider_imports"},
        ),
        (
            "from importlib import import_module as load\nsecond = load\nsecond('twilio.rest')\n",
            {"dynamic_imports", "dynamic_provider_imports"},
        ),
        (
            "from smtplib import SMTP_SSL as Relay\n"
            "Relay('smtp.invalid').sendmail('a@example.com', ['b@example.com'], 'body')\n",
            {"raw_smtp"},
        ),
        (
            "from socket import create_connection as dial\n"
            "dial(('smtp.invalid', 25)).sendall(b'DATA\\r\\n')\n",
            {"socket_imports", "low_level_network"},
        ),
        (
            "import socket as wire\ndial = wire.create_connection\ndial(('smtp.invalid', 25))\n",
            {"socket_imports", "low_level_network"},
        ),
        (
            "def hidden_transport(sock):\n    sock.sendall(b'MAIL FROM:<a@example.com>\\r\\n')\n",
            {"low_level_network"},
        ),
        (
            "from http.client import HTTPSConnection as Dial\nDial('smtp.invalid')\n",
            {"low_level_network"},
        ),
        (
            "import smtplib\nrelay = getattr(smtplib, 'SMTP_SSL')\nrelay('smtp.invalid')\n",
            {"raw_smtp"},
        ),
        (
            "import socket\ndial = vars(socket)['create_connection']\ndial(('smtp.invalid', 25))\n",
            {"socket_imports", "low_level_network"},
        ),
        (
            "import urllib.request\nurllib.request.urlopen('http://smtp.invalid')\n",
            {"low_level_network"},
        ),
        (
            "import http.client\nhttp.client.HTTPSConnection('smtp.invalid')\n",
            {"low_level_network"},
        ),
        (
            "import sys\nmodule_name = 'smtp' + 'lib'\nctor_name = 'SM' + 'TP'\n"
            "getattr(sys.modules[module_name], ctor_name)('smtp.invalid')\n",
            {"dynamic_imports", "dynamic_provider_imports", "raw_smtp"},
        ),
        (
            "eval(\"__import__('smtplib').SMTP('smtp.invalid').sendmail('a', ['b'], 'x')\")\n",
            {"dynamic_code"},
        ),
        (
            "import builtins\nrunner = getattr(builtins, 'ex' + 'ec')\nrunner('pass')\n",
            {"dynamic_code"},
        ),
        (
            "import builtins\nname = ''.join(['ev', 'al'])\ngetattr(builtins, name)('1 + 1')\n",
            {"dynamic_code"},
        ),
        (
            "from builtins import eval as runner\nrunner('1 + 1')\n",
            {"dynamic_code"},
        ),
        (
            "first, second = eval, exec\nfirst('1 + 1')\n",
            {"dynamic_code"},
        ),
        (
            "import builtins\n(runner,) = (builtins.eval,)\nrunner('1 + 1')\n",
            {"dynamic_code"},
        ),
        (
            "import builtins\nops = (builtins.eval,)\n(runner,) = ops\nrunner('1 + 1')\n",
            {"dynamic_code"},
        ),
        (
            "import builtins\nops = {'run': builtins.eval}\nops['run']('1 + 1')\n",
            {"dynamic_code"},
        ),
        (
            "def invoke(fn):\n    return fn('1 + 1')\ninvoke(eval)\n",
            {"dynamic_code"},
        ),
        (
            "import httpx\nclient = httpx.Client()\n"
            "client.post('https://api.twilio.com/2010-04-01/Accounts/x/Calls.json')\n",
            {"http_calls"},
        ),
        (
            "from requests import post as mutate\n"
            "mutate('https://api.twilio.com/2010-04-01/Accounts/x/Calls.json')\n",
            {"http_calls"},
        ),
        (
            "import httpx\nclient = httpx.Client()\nmutate = client.post\n"
            "mutate('https://api.twilio.com/2010-04-01/Accounts/x/Calls.json')\n",
            {"http_calls"},
        ),
        (
            "import httpx\nclient = httpx.Client()\n((mutate,),) = ((client.post,),)\n"
            "mutate('https://api.twilio.com/2010-04-01/Accounts/x/Calls.json')\n",
            {"http_calls"},
        ),
        (
            "import httpx\nclient = httpx.Client()\nops = (client.post,)\n"
            "(mutate,) = ops\n"
            "mutate('https://api.twilio.com/2010-04-01/Accounts/x/Calls.json')\n",
            {"http_calls"},
        ),
        (
            "import httpx\nclient = httpx.Client()\nops = {'send': client.post}\n"
            "ops['send']('https://api.twilio.com/Calls.json')\n",
            {"http_calls"},
        ),
        (
            "import httpx\nclient = httpx.Client()\n"
            "def invoke(fn):\n    return fn('https://api.twilio.com/Calls.json')\n"
            "invoke(client.post)\n",
            {"http_calls"},
        ),
        (
            "import httpx\nclient = httpx.Client()\n"
            "getattr(client, 'post')('https://api.twilio.com/2010-04-01/Accounts/x/Calls.json')\n",
            {"http_calls"},
        ),
    ],
)
def test_transport_inventory_adversarial_fixtures_fail_closed(
    tmp_path: Path,
    source: str,
    violations: set[str],
) -> None:
    fixture = tmp_path / "new_alias_or_helper.py"
    fixture.write_text(source, encoding="utf-8")
    findings = _scan_dynamic_and_raw_communication_transports(tmp_path)
    assert all(findings[name] for name in violations)

    empty_inventory = {name: set() for name in findings}
    with pytest.raises(AssertionError):
        _assert_exact_transport_inventory(findings, empty_inventory)


def test_dynamic_model_manifest_cannot_smuggle_provider_import(tmp_path: Path) -> None:
    model_registry = tmp_path / "db" / "model_registry.py"
    model_registry.parent.mkdir()
    model_registry.write_text(
        "import importlib\nMODEL_MODULES = ('app.db.models', 'smtplib')\n"
        "def load():\n    for name in MODEL_MODULES:\n        importlib.import_module(name)\n",
        encoding="utf-8",
    )
    findings = _scan_dynamic_and_raw_communication_transports(tmp_path)
    assert findings["dynamic_provider_imports"] == [("db/model_registry.py", "'smtplib'")]
    with pytest.raises(AssertionError):
        _assert_exact_transport_inventory(
            findings,
            {name: set() for name in findings},
        )


def test_exact_transport_inventory_preserves_duplicate_call_count() -> None:
    finding = ("security/communication_provider_mutations.py", "self.send(payload)")
    findings = {
        "dynamic_imports": [],
        "dynamic_provider_imports": [],
        "raw_smtp": [],
        "low_level_network": [finding, finding],
        "socket_imports": [],
    }
    expected = {name: set() for name in findings}
    expected["low_level_network"] = {finding}

    with pytest.raises(AssertionError):
        _assert_exact_transport_inventory(findings, expected)
