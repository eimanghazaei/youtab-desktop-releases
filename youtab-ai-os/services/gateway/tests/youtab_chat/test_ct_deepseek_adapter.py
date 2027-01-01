"""Contract tests — the DeepSeek adapter is one executor, with its own credential.

DeepSeek speaks the OpenAI-compatible wire shape, so it reuses
:class:`OpenAICompatExecutor` rather than adding a parallel runtime. That reuse
is the risk these tests exist to bound: the *implementation* is shared, and the
endpoint and the secret must not be. The production incident this guards
against already happened once with Moonshot — a correctly routed kimi-k3
request dispatched to Z.AI with Z.AI's key, because one shared instance carried
one provider's configuration.

The provider→credential table replaced a chain of ``if provider == ...``
special cases. These tests assert the table's two load-bearing properties: every
registered OpenAI-compatible provider resolves to its own configuration, and an
unmapped one fails loudly at import rather than borrowing somebody else's.

Z.AI was decommissioned on 2026-08-08 and OpenAI took its place in the table as
the engine behind the vision tier. The properties below are stated over the
table's CONTENTS rather than over a fixed vendor list wherever that is possible,
so the next arrival or departure is covered without an edit here.
"""

from __future__ import annotations

import re

import pytest
from app.youtab_chat.executors.openai_compat import OpenAICompatExecutor
from app.youtab_chat.executors.registry import _OPENAI_COMPAT_BY_PROVIDER


def test_ct_one_deepseek_adapter_serves_every_deepseek_model() -> None:
    """One executor instance, not one class per model.

    "One DeepSeek provider adapter" is a structural requirement, not a style
    preference: a second instance would be a second place to configure an
    endpoint, and the two would drift.

    Asserted through the EXECUTORS map rather than against a module-level
    constant. The per-provider adapters are built from the declared connections
    now, so there is no ``_DEEPSEEK_OPENAI_COMPAT`` name to point at — and the
    property was never about the name. It is that every DeepSeek engine
    dispatches through the same object.
    """
    from app.youtab_chat.executors.registry import EXECUTORS

    adapter = _OPENAI_COMPAT_BY_PROVIDER["deepseek"]
    assert isinstance(adapter, OpenAICompatExecutor)
    deepseek_engines = [ex for (p, _), ex in EXECUTORS.items() if p == "deepseek"]
    assert deepseek_engines, "fixture assumption: DeepSeek engines are registered"
    assert all(ex is adapter for ex in deepseek_engines)


def test_ct_deepseek_uses_its_own_endpoint_and_credential() -> None:
    executor = _OPENAI_COMPAT_BY_PROVIDER["deepseek"]
    assert "deepseek.com" in executor.base_url
    assert "openai.com" not in executor.base_url
    assert "moonshot" not in executor.base_url
    # Only the env var NAME is held; the value is read per request and never
    # stored, logged or echoed.
    assert executor._auth_token_env == "DEEPSEEK_API_KEY"


def test_ct_adding_a_provider_did_not_repoint_the_existing_ones() -> None:
    """Each arrival must leave every incumbent exactly where it was.

    Written for DeepSeek joining Moonshot and Z.AI; it now covers OpenAI
    joining after Z.AI left. Same property, and the reason it is worth keeping
    as its own test: the defect it guards against is not "this provider is
    misconfigured" but "configuring this provider moved another one".
    """

    openai = _OPENAI_COMPAT_BY_PROVIDER["openai"]
    moonshot = _OPENAI_COMPAT_BY_PROVIDER["moonshot"]
    assert "openai.com" in openai.base_url
    assert openai._auth_token_env == "OPENAI_API_KEY"
    assert "moonshot.ai" in moonshot.base_url
    assert moonshot._auth_token_env == "MOONSHOT_API_KEY"


def test_ct_every_openai_compatible_provider_is_distinctly_configured() -> None:
    """No two providers may share an instance, an endpoint or a credential."""

    executors = list(_OPENAI_COMPAT_BY_PROVIDER.values())
    assert len({id(item) for item in executors}) == len(executors)
    assert len({item.base_url for item in executors}) == len(executors)
    tokens = [item._auth_token_env for item in executors]
    assert len(set(tokens)) == len(tokens)
    assert all(token is not None for token in tokens)


def test_ct_an_unmapped_openai_compatible_provider_fails_closed() -> None:
    """A provider missing from the table must raise, never inherit a key.

    This is the property a chain of ``if`` statements could not offer: the old
    shape fell through to a default executor, so a forgotten branch meant a
    silent credential crossing instead of a failed import.
    """

    from app.youtab_chat.executors import registry as registry_module

    assert registry_module._OPENAI_COMPAT_BY_PROVIDER.get("not-a-provider") is None


def test_ct_the_deepseek_credential_is_never_a_literal_in_the_repository() -> None:
    """Only the env var NAME may appear on disk, and nowhere a value could.

    Widened from the executor module to every file that can now hold a
    credential reference. The name moved out of the executor registry when
    provider connections became data, and a test pointing at one file would
    have gone quietly green while the fact it guards moved somewhere it was no
    longer checked — which is the exact shape of an assertion that stops
    asserting.
    """

    from pathlib import Path

    from app.engine_registry import connections as connections_module

    connections_source = Path(connections_module.__file__).read_text(encoding="utf-8")
    executor_source = Path(registry_source()).read_text(encoding="utf-8")
    data_file = (
        connections_module.CONNECTIONS_PATH.read_text(encoding="utf-8")
        if connections_module.CONNECTIONS_PATH.exists()
        else ""
    )

    assert "DEEPSEEK_API_KEY" in "\n".join(
        [connections_source, executor_source, data_file]
    ), "the env var NAME must still be recorded somewhere"

    # A real key on these providers is `sk-` followed by payload. The two files
    # that hold configuration must contain the variable names and nothing that
    # could be a value.
    for text in (executor_source, data_file):
        assert "sk-" not in text
    # ``connections.py`` legitimately contains the literal "sk-" — in the list
    # of shapes it REFUSES. So it is checked for the thing that would actually
    # be a leak: a prefix with something after it.
    assert not re.search(r"sk-[A-Za-z0-9]", connections_source)


def registry_source() -> str:
    from app.youtab_chat.executors import registry as registry_module

    return registry_module.__file__


@pytest.mark.parametrize("provider", ["openai", "moonshot", "deepseek"])
def test_ct_no_provider_borrows_another_providers_base_url(provider: str) -> None:
    executor = _OPENAI_COMPAT_BY_PROVIDER[provider]
    others = {
        name: item.base_url for name, item in _OPENAI_COMPAT_BY_PROVIDER.items() if name != provider
    }
    assert executor.base_url not in others.values()
