"""Autouse fixture for the cognitive test sub-suite.

Production cognitive substrate code (``DefaultCognitiveLoop.iterate``,
``PlanStepImpl.execute``, etc.) calls
``app.cognitive.feature_flags.is_flag_enabled(tenant_id, flag_name)``
lazily inside the function body. When the caller is a unit test that
has no DB context (no in-memory SQLite engine + ``Base.metadata.create_all``
+ FK-target model imports), the underlying ``all_flags_for`` opens its
own ``SessionLocal()`` against the production ``DATABASE_URL`` and fails
with ``no such table: cognitive_layer_flags`` (SQLite test backend) or
``OperationalError`` (no DATABASE_URL configured).

This conftest installs an autouse fixture that monkeypatches
``app.cognitive.feature_flags.is_flag_enabled`` to return ``True`` for
every (tenant_id, flag_name) combination. Tests that assert the flag-OFF
path use ``unittest.mock.patch`` / ``monkeypatch`` within the test body;
those overrides supersede this default for the duration of the test
(LIFO restore: this fixture's setup → test's per-test override → test's
override teardown → this fixture's teardown).

Operator-approved Option A per the 2026-06-08 session briefing reply.
Rationale: the briefing's prior "PR #32 mechanical replication" diagnosis
was empirically refuted — these tests have no ``Base.metadata.create_all``
to register eagerly-imported FK targets against. The actual fault
mechanism is the production lazy DB-session path; mocking the public
``is_flag_enabled`` API short-circuits the path entirely.

OWASP A05 (Security Misconfiguration — test environment must establish
the precondition the production code requires).
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _stub_cognitive_flag_enabled(monkeypatch: pytest.MonkeyPatch):
    """Default cognitive feature flags to ON for all unit tests in this dir.

    Override per test via ``@patch("app.cognitive.feature_flags.is_flag_enabled")``
    or ``monkeypatch.setattr(...)`` when asserting the flag-OFF dormant path.
    """

    def _stub(tenant_id: str, flag_name: str, *args, **kwargs) -> bool:
        return True

    monkeypatch.setattr("app.cognitive.feature_flags.is_flag_enabled", _stub)
    yield
