"""Production must not be able to boot in the mode that gives call time away.

`CALL_PROVIDER=simulated` switches the prepaid credit gate off. That is right
for local work — the call reaches no carrier and bills nothing, so paying for
it would be incoherent — and it is indefensible in production, where the same
setting means anyone who can reach the endpoint calls for free.

What makes it worth a boot failure rather than a warning is how little has to
go wrong. `docker-compose.production.yml` declares
`CALL_PROVIDER: ${CALL_PROVIDER:-simulated}`, so losing one line from `.env`
selects it. No attacker, no bug: a gateway giving away call time answers
`/health` with 200 and looks exactly like a working one.
"""

from __future__ import annotations

import pytest
from app.core import settings as settings_module
from app.core.settings import Settings

SAFE = {
    "JWT_SECRET": "x" * 48,
    "MEMORY_CURSOR_HMAC_KEY": "memory-cursor-" + "y" * 48,
    "DATABASE_URL": "postgresql://youtab:a-real-long-password@postgres:5432/youtab_ai",
    "LEARNING_ADOPTION_DATABASE_URL": (
        "postgresql://youtab_learning_adoption:learning-adoption-password-42"
        "@postgres:5432/youtab_ai"
    ),
    "LEARNING_EVIDENCE_VERIFY_KEYS": (
        '{"production-boot-test-v1":"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="}'
    ),
    "LEARNING_PRODUCER_SERVICE_KEY": "producer-channel-" + "p" * 40,
    "LEARNING_VERIFIER_SERVICE_KEY": "verifier-channel-" + "v" * 40,
    "LEARNING_PRODUCER_SERVICE_URL": "http://learning-producer-authority:8000",
    "LEARNING_VERIFIER_SERVICE_URL": "http://learning-verifier-authority:8000",
}


@pytest.fixture(autouse=True)
def _clean_settings():
    settings_module.reset_settings()
    yield
    settings_module.reset_settings()


def _settings(monkeypatch, **env: str) -> Settings:
    for key in (
        "LEARNING_PRODUCER_DATABASE_URL",
        "LEARNING_VERIFIER_DATABASE_URL",
        "LEARNING_AUTHORITY_SERVICE_KEY",
        "LEARNING_EVIDENCE_SIGNING_KEYS",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in {**SAFE, **env}.items():
        monkeypatch.setenv(key, value)
    return Settings()


def test_production_refuses_to_boot_on_the_simulated_provider(monkeypatch):
    settings = _settings(monkeypatch, APP_ENV="production", CALL_PROVIDER="simulated")

    with pytest.raises(RuntimeError) as raised:
        settings.assert_can_serve_calls_safely()

    message = str(raised.value)
    assert "CALL_PROVIDER" in message
    assert "free" in message, f"the reason is not stated plainly enough: {message}"


def test_production_refuses_to_boot_with_the_variable_unset(monkeypatch):
    """Unset is the realistic case: the compose default fills it with `simulated`."""
    monkeypatch.delenv("CALL_PROVIDER", raising=False)
    settings = _settings(monkeypatch, APP_ENV="production")

    with pytest.raises(RuntimeError, match="CALL_PROVIDER"):
        settings.assert_can_serve_calls_safely()


@pytest.mark.parametrize("spelling", ["SIMULATED", "Simulated", " simulated ", "sImUlAtEd"])
def test_no_spelling_of_simulated_gets_past_the_lock(monkeypatch, spelling):
    """The check compares against a normalised value, so it must be normalised.

    Written after the first attempt at this defined `call_provider` a second
    time in the dataclass instead of editing the existing field. The later
    definition won, the normalisation was silently dropped, and every test
    still passed — because they all spelled it in lower case.
    """
    settings = _settings(monkeypatch, APP_ENV="production", CALL_PROVIDER=spelling)

    with pytest.raises(RuntimeError, match="CALL_PROVIDER"):
        settings.assert_can_serve_calls_safely()


def test_the_provider_field_is_declared_exactly_once_in_the_source():
    """Read the source, because the dataclass cannot tell you this.

    `dataclasses.fields()` reports a duplicated field ONCE — the class body is
    a namespace, so the second declaration replaces the first and only the
    survivor is ever visible at runtime. A test asserting `count == 1` on the
    runtime fields therefore passes no matter what, which is how the first
    version of this guard came to be written and to prove nothing.

    The spelling tests above catch the consequence. This catches the cause, so
    the failure names it instead of leaving someone hunting for why a
    normalised value arrived un-normalised.
    """
    import inspect
    import re

    source = inspect.getsource(Settings)
    declarations = re.findall(r"^\s*call_provider\s*:", source, flags=re.MULTILINE)
    assert len(declarations) == 1, (
        f"call_provider is declared {len(declarations)} times in Settings. The last "
        "declaration wins and the others are dropped silently, along with any "
        "normalisation they carried."
    )


def test_a_migration_runner_does_not_need_a_telephony_provider(monkeypatch):
    """The test this file was missing, written after production told me.

    The check started life inside `assert_production_safe`, which every process
    loading settings triggers. `alembic/env.py` imports `get_settings`, so the
    production deploy died in RUN_MIGRATIONS on `alembic current` — a
    read-only command that failed purely by importing. Nothing had migrated,
    but nothing could deploy either, and the rule that blocked it was about
    telephony.

    Constructing settings in production with no CALL_PROVIDER is exactly what
    the migration container does.
    """
    monkeypatch.delenv("CALL_PROVIDER", raising=False)
    settings = _settings(monkeypatch, APP_ENV="production")

    settings.assert_production_safe()  # must not raise: a migration has no carrier

    # And `get_settings()` — the call `env.py` actually makes — must work too.
    settings_module.reset_settings()
    assert settings_module.get_settings().is_production is True


def test_the_serving_check_is_not_wired_back_into_settings_construction():
    """Guard the separation, because putting it back looks like tidying up."""
    import inspect

    source = inspect.getsource(Settings.assert_production_safe)
    assert "call_provider" not in source, (
        "the telephony check is back inside assert_production_safe; every "
        "process that loads settings will run it, including the migration "
        "runner, and deploys will fail in RUN_MIGRATIONS again"
    )


def test_the_gateway_asks_the_question_when_it_starts_serving():
    """Moving the check out is only safe if something still makes it."""
    import pathlib

    main = pathlib.Path(__file__).resolve().parents[2] / "app" / "main.py"
    source = main.read_text()
    assert (
        "assert_can_serve_calls_safely()" in source
    ), "nothing calls the serving check, so production would serve free calls"
    startup = source.split("async def startup_event():", 1)
    assert len(startup) == 2, "the startup hook moved; check the gate moved with it"
    assert (
        "assert_can_serve_calls_safely()" in startup[1][:900]
    ), "the check is not in the startup path, so it may run after requests are served"


def test_production_boots_on_a_real_carrier(monkeypatch):
    """The check must not be a wall that nothing gets through."""
    settings = _settings(monkeypatch, APP_ENV="production", CALL_PROVIDER="twilio")

    settings.assert_can_serve_calls_safely()  # must not raise
    settings.assert_production_safe()  # nor this


@pytest.mark.parametrize("env", ["local", "dev", "test", "staging"])
def test_everywhere_else_is_left_alone(monkeypatch, env):
    """Local work runs simulated by design and must keep doing so."""
    settings = _settings(monkeypatch, APP_ENV=env, CALL_PROVIDER="simulated")

    settings.assert_can_serve_calls_safely()  # must not raise


def test_the_refusal_names_every_problem_not_just_the_first(monkeypatch):
    """An operator fixing one line at a time through three redeploys is a bad night."""
    monkeypatch.setenv("JWT_SECRET", "change_me")
    monkeypatch.setenv("DATABASE_URL", "postgresql://youtab:change-me@postgres:5432/youtab_ai")
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("CALL_PROVIDER", "twilio")

    with pytest.raises(RuntimeError) as raised:
        Settings().assert_production_safe()

    message = str(raised.value)
    assert "JWT_SECRET" in message
    assert "DATABASE_URL" in message
