"""Test-suite fixtures.

Forces the deterministic hash embedding fallback so pure-unit tests don't
attempt to download the fastembed ONNX model in environments that don't
have it. Integration tests that *want* the real model can override this
fixture or set ``MEMORY_EMBEDDING_PROVIDER=fastembed`` explicitly.
"""

from __future__ import annotations

import os
import pytest


@pytest.fixture(autouse=True)
def _force_hash_embeddings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("MEMORY_EMBEDDING_DIM", "64")
    # Durable continuation signing has no application-secret fallback. Tests
    # use an explicit dedicated version exactly like local and production
    # processes must; individual configuration tests may delete/replace it.
    monkeypatch.setenv(
        "AGENT_CONTINUATION_SIGNING_KEY",
        "test-only-agent-continuation-signing-key-v1-aaaaaaaa",
    )
    monkeypatch.setenv("AGENT_CONTINUATION_SIGNING_KEY_VERSION", "1")
    monkeypatch.delenv("AGENT_CONTINUATION_VERIFY_KEYS", raising=False)
    # Reset the singletons so the new env vars take effect.
    from app.memory import config, embeddings

    config.reset_memory_config()
    embeddings.reset_embedding_provider()
    yield
    config.reset_memory_config()
    embeddings.reset_embedding_provider()


@pytest.fixture(autouse=True)
def _fresh_rate_limit_bucket():
    """Give every test its own rate-limit budget.

    ``requests_store`` is a process-global dict keyed by client host, and every
    ``TestClient`` reports the same host — so the whole suite shared one bucket
    of 60 requests per 60 seconds. Once the suite crossed that many HTTP calls
    in a minute, whichever tests happened to run last started failing with 429
    and an assertion about something else entirely.

    That made the failure order-dependent and blamed the wrong change: adding
    six endpoint tests anywhere broke three unrelated persistence tests. The
    tests that are *about* rate limiting build the state they need inside the
    test body and clear it themselves, so starting them clean changes nothing.
    """

    from app.security import rate_limit

    rate_limit.requests_store.clear()
    yield
    rate_limit.requests_store.clear()


@pytest.fixture
def memory_dir() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
