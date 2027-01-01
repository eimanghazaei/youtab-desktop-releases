"""Settings hardening tests — guard against the OWASP A02/A05 regressions
that the production-safety check is supposed to prevent.

Includes a regression test for the bug where the original placeholder-set
included ``"postgres"`` and therefore false-positively rejected every
legitimate Postgres URL.
"""

from __future__ import annotations

import pytest
from app.core import settings as settings_module

REAL_JWT = "rR8tQ-9kZx_VwLpQs2oUaH4dnG7iEcNb-Yj0Mlf1ScXhpvgKuTbqRz3eXyA0WnEm"
REAL_MEMORY_CURSOR_HMAC_KEY = "memory-cursor-v1-kL7qP2sN9xW4cR8mT6vH3jF5dB1gY0uE"
REAL_LEARNING_PRODUCER_SERVICE_KEY = "learning-producer-service-v1-Z8cQ4pL7sR2mN6tV9xK3dF5gH1jB0wEa"
REAL_LEARNING_VERIFIER_SERVICE_KEY = "learning-verifier-service-v1-N6tV9xK3dF5gH1jB0wEaZ8cQ4pL7sR2m"
REAL_PG_PASSWORD = (
    "f1b27ce4d1284c7a9b6e2a14"  # 24 hex chars — what `openssl rand -hex 12` looks like
)


def _set_real_production_secrets(monkeypatch, *, database_url: str) -> None:
    """Install a complete purpose-separated production-safe test envelope."""

    assert REAL_MEMORY_CURSOR_HMAC_KEY != REAL_JWT
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("CALL_PROVIDER", "twilio")
    monkeypatch.setenv("JWT_SECRET", REAL_JWT)
    monkeypatch.setenv("MEMORY_CURSOR_HMAC_KEY", REAL_MEMORY_CURSOR_HMAC_KEY)
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setenv(
        "LEARNING_ADOPTION_DATABASE_URL",
        f"postgresql://youtab_learning_adoption:{REAL_PG_PASSWORD}@h:5432/db",
    )
    monkeypatch.setenv(
        "LEARNING_EVIDENCE_VERIFY_KEYS",
        '{"test-v1":"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="}',
    )
    monkeypatch.setenv("LEARNING_PRODUCER_SERVICE_KEY", REAL_LEARNING_PRODUCER_SERVICE_KEY)
    monkeypatch.setenv("LEARNING_VERIFIER_SERVICE_KEY", REAL_LEARNING_VERIFIER_SERVICE_KEY)
    monkeypatch.setenv("LEARNING_PRODUCER_SERVICE_URL", "http://learning-producer-authority:8000")
    monkeypatch.setenv("LEARNING_VERIFIER_SERVICE_URL", "http://learning-verifier-authority:8000")
    for name in (
        "LEARNING_PRODUCER_DATABASE_URL",
        "LEARNING_VERIFIER_DATABASE_URL",
        "LEARNING_EVIDENCE_SIGNING_KEYS",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _reset_singleton(monkeypatch):
    # Production-safety tests must construct their authority envelope from
    # scratch.  Inheriting a developer/CI authority credential would make a
    # happy-path fixture order-dependent and could make a refusal test pass for
    # an authority it never meant to exercise.
    for name in (
        "YOUTAB_PROCESS_ROLE",
        "LEARNING_ADOPTION_DATABASE_URL",
        "LEARNING_PRODUCER_DATABASE_URL",
        "LEARNING_VERIFIER_DATABASE_URL",
        "LEARNING_AUTHORITY_SERVICE_KEY",
        "LEARNING_PRODUCER_SERVICE_KEY",
        "LEARNING_VERIFIER_SERVICE_KEY",
        "LEARNING_PRODUCER_SERVICE_URL",
        "LEARNING_VERIFIER_SERVICE_URL",
        "LEARNING_EVIDENCE_VERIFY_KEYS",
        "LEARNING_EVIDENCE_SIGNING_KEYS",
        # Authority sidecars deliberately refuse every Gateway/provider
        # credential. CI exports JWT_SECRET at job scope, so these must be
        # removed as part of the same fixture boundary instead of relying on a
        # developer shell being empty.
        "JWT_SECRET",
        "MEMORY_CURSOR_HMAC_KEY",
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "MOONSHOT_API_KEY",
        "MOLLIE_API_KEY",
        "TWILIO_AUTH_TOKEN",
        "GOOGLE_OAUTH_CLIENT_SECRET",
    ):
        monkeypatch.delenv(name, raising=False)
    settings_module.reset_settings()
    yield
    settings_module.reset_settings()


# ---------------------------------------------------------------------------
# Local / staging — the safety check stays out of the way.
# ---------------------------------------------------------------------------


def test_local_env_allows_default_secret(monkeypatch):
    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.setenv("JWT_SECRET", "fallback_secret")
    s = settings_module.get_settings()
    assert s.is_production is False
    assert s.jwt_secret == "fallback_secret"


def test_staging_env_does_not_trigger_safety_check(monkeypatch):
    monkeypatch.setenv("APP_ENV", "staging")
    monkeypatch.setenv("JWT_SECRET", "fallback_secret")
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://u:change_me_postgres_password@postgres:5432/db",
    )
    s = settings_module.get_settings()
    assert s.is_production is False


def test_production_gateway_refuses_verifier_database_authority(monkeypatch):
    _set_real_production_secrets(
        monkeypatch,
        database_url=f"postgresql://youtab:{REAL_PG_PASSWORD}@h:5432/db",
    )
    monkeypatch.setenv(
        "LEARNING_VERIFIER_DATABASE_URL",
        f"postgresql://youtab_learning_verifier:{REAL_PG_PASSWORD}@h:5432/db",
    )
    with pytest.raises(RuntimeError, match="must not possess LEARNING_VERIFIER_DATABASE_URL"):
        settings_module.get_settings()


def test_production_gateway_refuses_candidate_producer_database_authority(monkeypatch):
    _set_real_production_secrets(
        monkeypatch,
        database_url=f"postgresql://youtab:{REAL_PG_PASSWORD}@h:5432/db",
    )
    monkeypatch.setenv(
        "LEARNING_PRODUCER_DATABASE_URL",
        f"postgresql://youtab_learning_producer:{REAL_PG_PASSWORD}@h:5432/db",
    )
    with pytest.raises(RuntimeError, match="must not possess LEARNING_PRODUCER_DATABASE_URL"):
        settings_module.get_settings()


def test_production_gateway_refuses_evidence_signing_authority(monkeypatch):
    _set_real_production_secrets(
        monkeypatch,
        database_url=f"postgresql://youtab:{REAL_PG_PASSWORD}@h:5432/db",
    )
    monkeypatch.setenv(
        "LEARNING_EVIDENCE_SIGNING_KEYS",
        '{"test-v1":"private-root-material-that-never-enters-gateway"}',
    )
    with pytest.raises(RuntimeError, match="must not possess LEARNING_EVIDENCE_SIGNING_KEYS"):
        settings_module.get_settings()


def test_production_verifier_refuses_reused_database_and_signing_authority(monkeypatch):
    reused_secret = "verifier-database-and-signing-secret-0001"
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("YOUTAB_PROCESS_ROLE", "learning-verifier")
    monkeypatch.setenv(
        "LEARNING_VERIFIER_DATABASE_URL",
        f"postgresql://youtab_learning_verifier:{reused_secret}@h:5432/db",
    )
    monkeypatch.setenv(
        "LEARNING_EVIDENCE_SIGNING_KEYS",
        f'{{"test-v1":"{reused_secret}"}}',
    )
    with pytest.raises(RuntimeError, match="distinct from the verifier database credential"):
        settings_module.get_settings()


def test_production_verifier_refuses_candidate_producer_authority(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("YOUTAB_PROCESS_ROLE", "learning-verifier")
    monkeypatch.setenv(
        "LEARNING_VERIFIER_DATABASE_URL",
        f"postgresql://youtab_learning_verifier:{REAL_PG_PASSWORD}@h:5432/db",
    )
    monkeypatch.setenv(
        "LEARNING_PRODUCER_DATABASE_URL",
        f"postgresql://youtab_learning_producer:{REAL_PG_PASSWORD}@h:5432/db",
    )
    monkeypatch.setenv(
        "LEARNING_EVIDENCE_SIGNING_KEYS",
        '{"test-v1":"private-root-material-that-never-enters-gateway"}',
    )
    with pytest.raises(RuntimeError, match="must not possess producer database authority"):
        settings_module.get_settings()


def test_production_producer_refuses_verifier_or_signing_authority(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("YOUTAB_PROCESS_ROLE", "learning-producer")
    monkeypatch.setenv(
        "LEARNING_PRODUCER_DATABASE_URL",
        f"postgresql://youtab_learning_producer:{REAL_PG_PASSWORD}@h:5432/db",
    )
    monkeypatch.setenv(
        "LEARNING_VERIFIER_DATABASE_URL",
        f"postgresql://youtab_learning_verifier:{REAL_PG_PASSWORD}@h:5432/db",
    )
    monkeypatch.setenv(
        "LEARNING_EVIDENCE_VERIFY_KEYS",
        '{"test-v1":"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="}',
    )
    monkeypatch.setenv(
        "LEARNING_EVIDENCE_SIGNING_KEYS",
        '{"test-v1":"private-root-material-that-never-enters-gateway"}',
    )
    with pytest.raises(RuntimeError) as exc:
        settings_module.get_settings()
    assert "must not possess verifier database authority" in str(exc.value)
    assert "must not possess evidence signing authority" in str(exc.value)


@pytest.mark.parametrize(
    ("role", "dsn_name", "database_role", "service_key_name", "service_key"),
    (
        (
            "learning-producer-api",
            "LEARNING_PRODUCER_DATABASE_URL",
            "producer",
            "LEARNING_PRODUCER_SERVICE_KEY",
            REAL_LEARNING_PRODUCER_SERVICE_KEY,
        ),
        (
            "learning-verifier-api",
            "LEARNING_VERIFIER_DATABASE_URL",
            "verifier",
            "LEARNING_VERIFIER_SERVICE_KEY",
            REAL_LEARNING_VERIFIER_SERVICE_KEY,
        ),
    ),
)
def test_production_learning_authority_api_has_one_db_identity_and_no_signer(
    monkeypatch, role, dsn_name, database_role, service_key_name, service_key
):
    dsn = f"postgresql://youtab_learning_{database_role}:{REAL_PG_PASSWORD}@h:5432/db"
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("YOUTAB_PROCESS_ROLE", role)
    monkeypatch.setenv("DATABASE_URL", dsn)
    monkeypatch.setenv(dsn_name, dsn)
    monkeypatch.setenv(service_key_name, service_key)
    sibling_key = (
        "LEARNING_VERIFIER_SERVICE_KEY"
        if service_key_name == "LEARNING_PRODUCER_SERVICE_KEY"
        else "LEARNING_PRODUCER_SERVICE_KEY"
    )
    monkeypatch.delenv(sibling_key, raising=False)
    monkeypatch.setenv(
        "LEARNING_EVIDENCE_VERIFY_KEYS",
        '{"test-v1":"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="}',
    )
    settings = settings_module.get_settings()
    assert settings.process_role == role
    assert settings.learning_evidence_signing_keys == "{}"


def test_production_learning_authority_api_refuses_signing_or_unrelated_db_authority(
    monkeypatch,
):
    producer_dsn = f"postgresql://youtab_learning_producer:{REAL_PG_PASSWORD}@h:5432/db"
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("YOUTAB_PROCESS_ROLE", "learning-producer-api")
    monkeypatch.setenv("DATABASE_URL", producer_dsn)
    monkeypatch.setenv("LEARNING_PRODUCER_DATABASE_URL", producer_dsn)
    monkeypatch.setenv(
        "LEARNING_VERIFIER_DATABASE_URL",
        f"postgresql://youtab_learning_verifier:{REAL_PG_PASSWORD}@h:5432/db",
    )
    monkeypatch.setenv("LEARNING_PRODUCER_SERVICE_KEY", REAL_LEARNING_PRODUCER_SERVICE_KEY)
    monkeypatch.setenv("LEARNING_VERIFIER_SERVICE_KEY", REAL_LEARNING_VERIFIER_SERVICE_KEY)
    monkeypatch.setenv(
        "LEARNING_EVIDENCE_VERIFY_KEYS",
        '{"test-v1":"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="}',
    )
    monkeypatch.setenv(
        "LEARNING_EVIDENCE_SIGNING_KEYS", '{"test-v1":"private-root-material-32-bytes-minimum"}'
    )
    with pytest.raises(RuntimeError) as exc:
        settings_module.get_settings()
    assert "must not possess evidence signing authority" in str(exc.value)
    assert "unrelated database authority" in str(exc.value)


def test_production_gateway_refuses_credential_bearing_or_external_authority_url(monkeypatch):
    _set_real_production_secrets(
        monkeypatch,
        database_url=f"postgresql://youtab:{REAL_PG_PASSWORD}@h:5432/db",
    )
    monkeypatch.setenv("LEARNING_VERIFIER_SERVICE_URL", "http://attacker.example:8000")
    with pytest.raises(RuntimeError, match="must name the internal verifier"):
        settings_module.get_settings()


def test_production_gateway_refuses_reused_internal_authority_secret(monkeypatch):
    _set_real_production_secrets(
        monkeypatch,
        database_url=f"postgresql://youtab:{REAL_PG_PASSWORD}@h:5432/db",
    )
    monkeypatch.setenv("LEARNING_PRODUCER_SERVICE_KEY", REAL_JWT)
    with pytest.raises(RuntimeError, match="must be purpose-distinct"):
        settings_module.get_settings()


def test_production_gateway_refuses_shared_producer_and_verifier_transport(monkeypatch):
    _set_real_production_secrets(
        monkeypatch,
        database_url=f"postgresql://youtab:{REAL_PG_PASSWORD}@h:5432/db",
    )
    monkeypatch.setenv("LEARNING_VERIFIER_SERVICE_KEY", REAL_LEARNING_PRODUCER_SERVICE_KEY)
    with pytest.raises(RuntimeError, match="producer and verifier service keys must be distinct"):
        settings_module.get_settings()


# ---------------------------------------------------------------------------
# Production — the safety check refuses obvious placeholders.
# ---------------------------------------------------------------------------


def test_production_env_refuses_placeholder_jwt(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", "fallback_secret")
    monkeypatch.setenv("DATABASE_URL", f"postgresql://u:{REAL_PG_PASSWORD}@h:5432/db")
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        settings_module.get_settings()


def test_production_env_refuses_short_jwt(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", "too-short")
    monkeypatch.setenv("DATABASE_URL", f"postgresql://u:{REAL_PG_PASSWORD}@h:5432/db")
    with pytest.raises(RuntimeError, match="32 characters"):
        settings_module.get_settings()


def test_production_env_refuses_placeholder_db_password(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", REAL_JWT)
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://u:change_me_postgres_password@h:5432/db",
    )
    with pytest.raises(RuntimeError, match="placeholder"):
        settings_module.get_settings()


def test_production_env_refuses_short_db_password(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", REAL_JWT)
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:short@h:5432/db")
    with pytest.raises(RuntimeError, match="shorter than"):
        settings_module.get_settings()


# ---------------------------------------------------------------------------
# Production — the safety check accepts real secrets *including* DSNs whose
# host / scheme contain words that used to be on the (faulty) placeholder list.
# This test locks in the bug fix.
# ---------------------------------------------------------------------------


def test_production_env_accepts_real_secrets(monkeypatch):
    # Production now also requires a real telephony provider: `simulated`
    # switches the prepaid credit gate off, so it is refused there. These
    # tests are about secret handling, so they name a real one and leave
    # that rule to its own suite.
    _set_real_production_secrets(
        monkeypatch,
        database_url=f"postgresql://youtab:{REAL_PG_PASSWORD}@postgres:5432/youtab_ai",
    )
    s = settings_module.get_settings()
    assert s.is_production is True
    assert s.jwt_secret == REAL_JWT
    assert s.memory_cursor_hmac_key == REAL_MEMORY_CURSOR_HMAC_KEY


def test_regression_postgres_in_hostname_does_not_false_positive(monkeypatch):
    """Lock the bug fix: ``postgres`` appearing in the URL host or scheme
    must not be mistaken for a placeholder password.

    Before the fix, ``"postgres" in self.database_url`` matched the host
    ``@postgres:5432`` and the scheme ``postgresql://``, refusing every
    legitimate deployment.
    """
    # Production now also requires a real telephony provider: `simulated`
    # switches the prepaid credit gate off, so it is refused there. These
    # tests are about secret handling, so they name a real one and leave
    # that rule to its own suite.
    _set_real_production_secrets(
        monkeypatch,
        database_url=(
            f"postgresql://postgres_user:{REAL_PG_PASSWORD}"
            "@postgres-db.internal:5432/postgres_main"
        ),
    )
    # Must not raise.
    s = settings_module.get_settings()
    assert s.is_production is True


def test_csp_policy_falls_back_to_default_when_env_is_empty(monkeypatch):
    """Regression: docker-compose used to inject ``CSP_POLICY=`` (empty) when
    the operator hadn't set it, and ``settings.csp_policy`` accepted the empty
    string. The result was a Content-Security-Policy header with no value —
    a real OWASP A05 misconfiguration. ``_env_nonempty`` now treats empty
    the same as unset.
    """
    # Production now also requires a real telephony provider: `simulated`
    # switches the prepaid credit gate off, so it is refused there. These
    # tests are about secret handling, so they name a real one and leave
    # that rule to its own suite.
    _set_real_production_secrets(
        monkeypatch,
        database_url=f"postgresql://u:{REAL_PG_PASSWORD}@h:5432/db",
    )
    monkeypatch.setenv("CSP_POLICY", "")
    s = settings_module.get_settings()
    assert s.csp_policy.startswith("default-src 'self'")
    # And explicit override still wins
    settings_module.reset_settings()
    monkeypatch.setenv("CSP_POLICY", "default-src 'self'; img-src https:")
    s = settings_module.get_settings()
    assert "img-src https:" in s.csp_policy


def test_extract_db_password_handles_special_chars(monkeypatch):
    """The password is extracted via urllib parsing, so it survives the
    URL-encoded special characters that ``openssl rand -base64`` can produce
    (e.g. ``+``, ``/``, ``=``)."""
    weird_password = "AbC%2BdEf%2FgHi%3D" + REAL_PG_PASSWORD  # encoded "+" "/" "="
    # Production now also requires a real telephony provider: `simulated`
    # switches the prepaid credit gate off, so it is refused there. These
    # tests are about secret handling, so they name a real one and leave
    # that rule to its own suite.
    _set_real_production_secrets(
        monkeypatch,
        database_url=f"postgresql://u:{weird_password}@host:5432/db",
    )
    s = settings_module.get_settings()
    assert s.is_production is True


def test_invalid_production_settings_are_never_cached_after_refusal(monkeypatch):
    """A failed first boot must not publish an unsafe singleton to later callers."""

    settings_module.reset_settings()
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", "fallback_secret")

    for _attempt in range(2):
        with pytest.raises(RuntimeError, match="Refusing to boot in production"):
            settings_module.get_settings()

    assert settings_module._settings is None
