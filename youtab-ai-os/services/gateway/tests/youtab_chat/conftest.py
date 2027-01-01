"""Shared fixtures for the ``tests/youtab_chat/`` suite.

Self-imposed discipline (operator-verified 2026-06-10 — see "concern
audit" before GO):

* **No autouse fixtures.** Every fixture is opt-in by name.
* **No top-level side effects.** Importing this conftest is a pure
  declaration of fixture providers; no monkeypatch, no registry
  mutation, no env var change happens at module load.
* **All fixture names start with ``ct_``.** Verified non-colliding
  against the 74 pre-existing Cap-1/2/3 tests (grep, zero matches).

Fixtures provided:

* :func:`ct_test_user_dict` — the locked-shape user dict per
  ``app/auth/dependencies.py:64-71``.
* :func:`ct_test_client` — :class:`TestClient` over ``app.main.app``
  with ``get_current_user`` overridden to return the test user dict.
* :func:`ct_flag_on` — context-manager-style fixture that forces
  ``is_flag_enabled(...) -> True``.
* :func:`ct_flag_off` — counterpart forcing ``False``.
* :func:`ct_mock_executor` — a :class:`MockOllamaExecutor` instance
  installable via :func:`ct_mock_executor_resolver`.
* :func:`ct_mock_executor_resolver` — wires :func:`ct_mock_executor`
  via FastAPI ``app.dependency_overrides[get_executor_resolver]``.
* :func:`ct_canonical_routing_decision` + :func:`ct_mock_selector` —
  install a stub model selector returning a fixed
  :class:`RoutingDecision` for ``(ollama, qwen2.5-coder:14b)``.

OWASP coverage (test-time discipline):

* **A01**: ``ct_test_user_dict`` carries a unique ``ct_tenant_*`` id so
  no test accidentally targets a real tenant.
* **A05**: each fixture cleans up its override on teardown (LIFO
  ``app.dependency_overrides`` pop).
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from app.cognitive.model_router.models import (
    ModelFamily,
    ModelIdentity,
    RoutingDecision,
    SovereigntyClass,
)

# ---------------------------------------------------------------------------
# Authenticated-user dict (post-a2e9673 locked shape).
# ---------------------------------------------------------------------------


@pytest.fixture
def ct_test_user_dict() -> dict:
    """Return the locked-shape user dict for the test tenant."""
    return {
        "user_id": "ct_user_layer1",
        "username": "ct_user_layer1",
        "role": "tenant_admin",
        "tenant_id": "ct_tenant_layer1",
        "must_change_password": False,
        "mfa_enabled": False,
    }


# ---------------------------------------------------------------------------
# TestClient with auth override.
# ---------------------------------------------------------------------------


@pytest.fixture
def ct_test_client(ct_test_user_dict: dict) -> Iterator:
    """Return a :class:`TestClient` with ``get_current_user`` overridden.

    The override is applied for the lifetime of the fixture and removed
    via the standard FastAPI ``app.dependency_overrides`` LIFO pop.
    """
    from app.auth.dependencies import get_current_user
    from app.main import app
    from app.office.enums import WorkspaceCapability, WorkspaceKind
    from app.office.scope import WorkspaceScope
    from app.youtab_chat.deps import get_history_loader
    from app.youtab_chat.endpoint import get_chat_memory_workspace
    from fastapi.testclient import TestClient

    async def _owned_empty_history(thread_id: str, tenant_id: str, actor_user_id: str) -> list:
        """Provide endpoint-unit tests an explicitly authenticated empty history."""

        return []

    app.dependency_overrides[get_current_user] = lambda: ct_test_user_dict
    app.dependency_overrides[get_history_loader] = lambda: _owned_empty_history
    app.dependency_overrides[get_chat_memory_workspace] = lambda: WorkspaceScope(
        tenant_id=ct_test_user_dict["tenant_id"],
        workspace_id="workspace-ct-user",
        user_id=ct_test_user_dict["user_id"],
        membership_id="membership-ct-user",
        membership_generation=1,
        authorization_version=1,
        workspace_epoch=1,
        workspace_kind=WorkspaceKind.PRIVATE,
        capabilities=frozenset(
            {WorkspaceCapability.READ_CONTENT, WorkspaceCapability.WRITE_CONTENT}
        ),
    )
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_history_loader, None)
        app.dependency_overrides.pop(get_chat_memory_workspace, None)
        app.dependency_overrides.pop(get_current_user, None)


# ---------------------------------------------------------------------------
# Flag fixtures (opt-in monkeypatch — established cognitive-conftest pattern).
# ---------------------------------------------------------------------------


@pytest.fixture
def ct_flag_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force ``is_flag_enabled(...) -> True`` for every (tenant, flag) pair.

    Same monkeypatch target as ``tests/cognitive/conftest.py:47``. Patches
    BOTH the public module path and the import-bound name inside
    :mod:`app.youtab_chat.flag_gate` so the gate helper sees the stub.
    """

    def _stub(tenant_id: str, flag_name: str, *args, **kwargs) -> bool:
        return True

    monkeypatch.setattr("app.cognitive.feature_flags.is_flag_enabled", _stub)
    monkeypatch.setattr("app.youtab_chat.flag_gate.is_flag_enabled", _stub)


@pytest.fixture
def ct_flag_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force ``is_flag_enabled(...) -> False`` for every (tenant, flag) pair."""

    def _stub(tenant_id: str, flag_name: str, *args, **kwargs) -> bool:
        return False

    monkeypatch.setattr("app.cognitive.feature_flags.is_flag_enabled", _stub)
    monkeypatch.setattr("app.youtab_chat.flag_gate.is_flag_enabled", _stub)


# ---------------------------------------------------------------------------
# Mock executor + resolver override.
# ---------------------------------------------------------------------------


@pytest.fixture
def ct_mock_executor():
    """Return a fresh :class:`MockOllamaExecutor`."""
    from tests.youtab_chat._mocks.mock_ollama import MockOllamaExecutor

    return MockOllamaExecutor()


@pytest.fixture
def ct_mock_executor_resolver(ct_mock_executor) -> Iterator:
    """Override ``get_executor_resolver`` so the mock executor is used.

    The resolver returned by the override ignores the supplied
    ``ModelIdentity`` and yields the same mock instance — Layer-1
    Cap-2 production code never reaches this path during tests.
    """
    from app.main import app
    from app.youtab_chat.deps import get_executor_resolver

    def _resolver_factory():
        def _resolver(model_identity):
            return ct_mock_executor

        return _resolver

    app.dependency_overrides[get_executor_resolver] = _resolver_factory
    try:
        yield ct_mock_executor
    finally:
        app.dependency_overrides.pop(get_executor_resolver, None)


# ---------------------------------------------------------------------------
# Mock selector override.
# ---------------------------------------------------------------------------


def _ct_canonical_identity() -> ModelIdentity:
    """The (ollama, qwen2.5-coder:14b) identity registered at Cap 2 import."""
    return ModelIdentity(
        provider="ollama",
        family=ModelFamily.QWEN,
        variant="qwen2.5-coder:14b",
    )


@pytest.fixture
def ct_canonical_routing_decision(ct_test_user_dict: dict) -> RoutingDecision:
    """Return a stub :class:`RoutingDecision` for the local Ollama model.

    Carries the (required) ``sovereignty_class=LOCAL`` and a
    descriptive ``decision_reason``; the test name is the source of
    truth so the audit trail in router telemetry stays sensible if a
    real telemetry sink is wired into the test app.
    """
    return RoutingDecision(
        tenant_id=ct_test_user_dict["tenant_id"],
        provider="ollama",
        model_identity=_ct_canonical_identity(),
        sovereignty_class=SovereigntyClass.LOCAL,
        decision_reason="ct_stub_decision_local_ollama",
    )


@pytest.fixture
def ct_local_runtime_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the local runtime as reachable for the duration of one test.

    The availability gate probes the configured ``OLLAMA_BASE_URL`` and fails
    closed when it is unset or unreachable — which is every test host. Tests
    that dispatch through the endpoint with a MOCKED executor are not asserting
    anything about a real daemon; their premise is "an engine serves this
    turn". This fixture states that premise out loud instead of letting it
    depend on whether the machine running the suite happens to have Ollama.

    Opt-in by name, per this module's no-autouse discipline. Tests that are
    ABOUT availability deliberately do not take it, and set their own value.
    """
    monkeypatch.setattr(
        "app.youtab_chat.runtime_availability.local_runtime_available",
        lambda: True,
    )


@pytest.fixture
def ct_mock_selector(
    ct_canonical_routing_decision: RoutingDecision,
    ct_local_runtime_up: None,
) -> Iterator:
    """Override ``get_model_selector`` so a stub selector is used.

    The stub returns ``ct_canonical_routing_decision`` unconditionally;
    tests that need a non-Ollama provider construct their own stub.

    Depends on :func:`ct_local_runtime_up` because the stub decision names the
    LOCAL Ollama engine. Since the availability gate landed, a stub that routes
    to a local engine while the environment reports that engine as down is
    self-contradictory — the endpoint would (correctly) refuse the turn before
    reaching the mocked executor these tests exist to observe.
    """
    from app.main import app
    from app.youtab_chat.deps import get_model_selector

    class _StubSelector:
        def select(self, ctx):
            return ct_canonical_routing_decision

    app.dependency_overrides[get_model_selector] = lambda: _StubSelector()
    try:
        yield ct_canonical_routing_decision
    finally:
        app.dependency_overrides.pop(get_model_selector, None)


# ---------------------------------------------------------------------------
# Mock MessageRepoFactory (7.U.5 — durability layer tests).
# ---------------------------------------------------------------------------


class _CtRecordingMessageRepoFactory:
    """Test stub recording persist_user / persist_assistant calls.

    Conforms structurally to :class:`MessageRepoFactory` — async methods
    that return :class:`ChatMessageOut` shapes. No DB round-trip; tests
    inspect ``user_calls`` / ``assistant_calls`` / counters.
    """

    def __init__(self) -> None:
        self.user_calls: list[dict] = []
        self.assistant_calls: list[dict] = []
        # Test knobs (set externally to simulate failures or change behaviour).
        self.raise_on_assistant_persist: Exception | None = None

    async def persist_user_message(
        self,
        *,
        tenant_id,
        thread_id,
        content,
        file_refs=(),
        actor_user_id,
    ):
        from app.youtab_chat.schemas import ChatMessageOut

        self.user_calls.append(
            {
                "tenant_id": tenant_id,
                "thread_id": thread_id,
                "content": content,
                "file_refs": list(file_refs),
                "actor_user_id": actor_user_id,
            }
        )
        return ChatMessageOut(
            id=f"ct_persisted_user_{len(self.user_calls)}",
            thread_id=thread_id,
            sequence=len(self.user_calls) - 1,
            role="user",
            content=content,
            files=list(file_refs),
        )

    async def persist_assistant_message(
        self,
        *,
        tenant_id,
        thread_id,
        content,
        model_provider,
        model_name,
        model_sovereignty_class,
        actor_user_id,
    ):
        if self.raise_on_assistant_persist is not None:
            raise self.raise_on_assistant_persist
        from app.youtab_chat.schemas import ChatMessageOut

        self.assistant_calls.append(
            {
                "tenant_id": tenant_id,
                "thread_id": thread_id,
                "content": content,
                "model_provider": model_provider,
                "model_name": model_name,
                "model_sovereignty_class": model_sovereignty_class,
                "actor_user_id": actor_user_id,
            }
        )
        return ChatMessageOut(
            id=f"ct_persisted_assistant_{len(self.assistant_calls)}",
            thread_id=thread_id,
            sequence=len(self.assistant_calls),
            role="assistant",
            content=content,
            model_provider=model_provider,
            model_name=model_name,
            model_sovereignty_class=model_sovereignty_class,
        )


@pytest.fixture
def ct_mock_message_repo_factory() -> _CtRecordingMessageRepoFactory:
    """Return a fresh recording mock — not yet wired into the app."""
    return _CtRecordingMessageRepoFactory()


@pytest.fixture
def ct_mock_message_repo_resolver(ct_mock_message_repo_factory) -> Iterator:
    """Override ``get_message_repo_factory`` to return the recording mock.

    Yields the mock so the test can inspect ``user_calls`` /
    ``assistant_calls`` after the endpoint runs.
    """
    from app.main import app
    from app.youtab_chat.deps import get_message_repo_factory

    app.dependency_overrides[get_message_repo_factory] = lambda: ct_mock_message_repo_factory
    try:
        yield ct_mock_message_repo_factory
    finally:
        app.dependency_overrides.pop(get_message_repo_factory, None)


__all__: list[str] = []  # Fixtures are auto-discovered; no public API.
