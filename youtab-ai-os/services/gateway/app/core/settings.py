"""Centralised runtime settings — the single source of truth for config.

This module is the *only* place that reads environment variables for
operationally-sensitive values. Everywhere else imports ``get_settings()``
and uses the typed accessors.

OWASP A05 (Security Misconfiguration) lock-in: when ``APP_ENV=production``
the settings object refuses to materialise if any of:

- the JWT secret is the literal placeholder
- the database URL contains the literal placeholder password
- a required secret is missing

is true. Misconfiguration becomes a boot failure, not a runtime liability.
See ADR 0003 — OWASP-aligned security baseline.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
import secrets
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

INSECURE_JWT_PLACEHOLDERS = frozenset(
    {"fallback_secret", "change_me", "change-me", "changeme", "secret", ""}
)
# Only literal historical placeholders. Do NOT include words that appear in
# any valid postgres URL (e.g. ``postgres``) — that would false-positive on
# every legitimate DSN. We check the *password* component only, never the
# whole URL.
INSECURE_DB_PASSWORD_PLACEHOLDERS = frozenset(
    {"change_me_postgres_password", "change-me", "changeme", "postgres", "password", ""}
)
MIN_PRODUCTION_PASSWORD_LENGTH = 12

DEFAULT_DEV_DATABASE_URL = "postgresql://youtab:change_me_postgres_password@postgres:5432/youtab_ai"


def _extract_db_password(database_url: str) -> str:
    """Return the password component of a database URL, or "" if absent.

    Tolerant of malformed inputs — returns "" rather than raising. We do
    *not* check the rest of the URL for placeholders, because tokens like
    ``postgres`` legitimately appear in protocol prefixes and hostnames.
    """
    try:
        parsed = urlparse(database_url)
    except (ValueError, AttributeError):
        return ""
    return parsed.password or ""


def _env(name: str, default: str = "") -> str:
    """Return the env var, or ``default`` if unset. Empty string is allowed."""
    return os.getenv(name, default)


def _env_nonempty(name: str, default: str) -> str:
    """Return the env var, or ``default`` if unset *or empty*.

    Use this for fields where an empty string is meaningless and almost always
    indicates a misconfiguration (e.g. CSP). Operators who genuinely want to
    disable the header set the value to a single space.
    """
    value = os.getenv(name)
    return value if value else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    # Explicit narrowing: `raw not in (None, "")` is a membership test, which
    # does not narrow `str | None` for a type checker. Same behaviour.
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_bool(name: str, default: bool) -> bool:
    """Parse a boolean env var. Truthy = 1/true/yes/on (any case); anything else
    is False. An unset/empty value keeps the default — so a capability guarded by
    this stays OFF unless an operator explicitly turns it on."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _internal_authority_url_is_safe(value: str, *, suffix: str) -> bool:
    """Accept only one internal HTTP service name with no credential-bearing URL parts."""

    try:
        parsed = urlparse(value)
        port = parsed.port
    except ValueError:
        return False
    hostname = parsed.hostname or ""
    stable = hostname == f"learning-{suffix}-authority"
    slotted = bool(
        re.fullmatch(rf"[a-z0-9](?:[a-z0-9-]{{0,61}}[a-z0-9])?-learning-{suffix}", hostname)
    )
    return bool(
        parsed.scheme == "http"
        and (stable or slotted)
        and port == 8000
        and parsed.username is None
        and parsed.password is None
        and parsed.path in {"", "/"}
        and not parsed.params
        and not parsed.query
        and not parsed.fragment
    )


@dataclass(frozen=True, slots=True)
class Settings:
    # ---- environment ---------------------------------------------------------
    app_env: str = field(default_factory=lambda: _env("APP_ENV", "local"))
    process_role: str = field(default_factory=lambda: _env("YOUTAB_PROCESS_ROLE", "gateway"))

    # ---- auth ----------------------------------------------------------------
    # OWASP A02: when JWT_SECRET is unset we mint a random per-process key
    # rather than falling back to a literal that is published in this very
    # repository. A shipped constant is a signing key every reader of the
    # source already owns — anyone could forge a token for a deployment that
    # forgot to set the variable. A random key makes the forgery impossible
    # and the misconfiguration self-announcing instead (tokens stop
    # surviving a restart), while production still hard-fails in
    # ``assert_production_safe`` below. ``fallback_secret`` stays in
    # INSECURE_JWT_PLACEHOLDERS so setting it explicitly is still refused.
    jwt_secret: str = field(
        default_factory=lambda: _env("JWT_SECRET", "") or secrets.token_urlsafe(48)
    )
    jwt_algorithm: str = field(default_factory=lambda: _env("JWT_ALGORITHM", "HS256"))
    jwt_access_token_expires_minutes: int = field(
        default_factory=lambda: _env_int("JWT_ACCESS_TOKEN_EXPIRES_MINUTES", 60)
    )
    # Separate from JWT signing: a compromise or rotation of one purpose must
    # not silently grant the other. Production requires an explicit key;
    # non-production Memory code uses a process-local cursor-only key when this
    # is empty so no published fallback secret exists.
    memory_cursor_hmac_key: str = field(default_factory=lambda: _env("MEMORY_CURSOR_HMAC_KEY", ""))

    # ---- database ------------------------------------------------------------
    database_url: str = field(
        default_factory=lambda: _env("DATABASE_URL", DEFAULT_DEV_DATABASE_URL)
    )
    #: The commerce-admin connection: the publish path's privileged writer. Empty
    #: (the default) means "not configured" and the publish path falls back to
    #: the runtime session — which is fine for SQLite tests and non-production
    #: environments but is exactly what production must NOT do, because the
    #: runtime role cannot INSERT into the entitlement ledger.
    commerce_admin_database_url: str = field(
        default_factory=lambda: _env("COMMERCE_ADMIN_DATABASE_URL", "")
    )
    #: Dedicated non-HTTP identity for governed Memory projection, compaction,
    #: consolidation and Owner-wide operational inspection. It receives no
    #: BYPASSRLS; the Memory policies grant only their explicit maintenance
    #: branch. Production may not fall back to the request-facing runtime DSN.
    memory_maintenance_database_url: str = field(
        default_factory=lambda: _env("MEMORY_MAINTENANCE_DATABASE_URL", "")
    )
    #: Dedicated PostgreSQL identity for evidence-governed Learning adoption
    #: mutations.  There is deliberately no runtime-DSN fallback: an admin JWT
    #: and step-up proof are application authority, while this credential is
    #: the independent database authority required by FORCE RLS.
    learning_adoption_database_url: str = field(
        default_factory=lambda: _env("LEARNING_ADOPTION_DATABASE_URL", "")
    )
    #: Candidate-intake-only identity.  It is streamed to an isolated producer
    #: job and is forbidden in both Gateway and evidence-verifier processes.
    learning_producer_database_url: str = field(
        default_factory=lambda: _env("LEARNING_PRODUCER_DATABASE_URL", "")
    )
    #: Independent evidence/evaluation writer. It is deliberately distinct
    #: from request runtime, candidate intake, and adoption authority.
    learning_verifier_database_url: str = field(
        default_factory=lambda: _env("LEARNING_VERIFIER_DATABASE_URL", "")
    )
    learning_evidence_verify_keys: str = field(
        default_factory=lambda: _env("LEARNING_EVIDENCE_VERIFY_KEYS", "{}")
    )
    #: Verifier-only roots used to derive Ed25519 private signing keys.  This
    #: value is forbidden in the Gateway role and is streamed only to an
    #: isolated verifier helper; it is never stored in the serving container.
    learning_evidence_signing_keys: str = field(
        default_factory=lambda: _env("LEARNING_EVIDENCE_SIGNING_KEYS", "{}")
    )
    #: Directional internal transports.  Each authority sidecar receives only
    #: its own key; neither key is an evidence-signing authority.
    learning_producer_service_key: str = field(
        default_factory=lambda: _env("LEARNING_PRODUCER_SERVICE_KEY", "")
    )
    learning_verifier_service_key: str = field(
        default_factory=lambda: _env("LEARNING_VERIFIER_SERVICE_KEY", "")
    )
    learning_producer_service_url: str = field(
        default_factory=lambda: _env("LEARNING_PRODUCER_SERVICE_URL", "")
    )
    learning_verifier_service_url: str = field(
        default_factory=lambda: _env("LEARNING_VERIFIER_SERVICE_URL", "")
    )

    # The two database identities, named here and nowhere else. Reconciliation
    # and preflight take the names as inputs; a name written into their logic
    # would be a second source of truth, and the one that is wrong is always the
    # one nobody edited. See app/ops/db_acl_policy.py and
    # docs/ops/PRODUCTION_DB_ROLE_SEPARATION.md.
    #
    # The migration identity is deliberately NOT a credential: only its NAME
    # lives here, so ownership and role membership can be asserted. Its password
    # never enters the Gateway environment.
    db_runtime_role: str = field(default_factory=lambda: _env("DB_RUNTIME_ROLE", "youtab_app"))
    db_migration_role: str = field(
        default_factory=lambda: _env("DB_MIGRATION_ROLE", "youtab_migrator")
    )
    #: The commerce-admin identity's NAME. Empty (the default) means "not
    #: configured", so reconciliation and preflight skip it. Production sets it
    #: (e.g. ``youtab_commerce_admin``) together with ``COMMERCE_ADMIN_DATABASE_URL``.
    db_commerce_admin_role: str = field(default_factory=lambda: _env("DB_COMMERCE_ADMIN_ROLE", ""))

    # ---- Agent Runtime engine boundary --------------------------------------
    # The signed HTTP boundary to the Youtab Agent Runtime engine — the
    # authoritative agent executor, reached by AgentRuntimeConnector. When the
    # URL or secret is unset the boundary is NOT configured and /v1/agents
    # reports an honest NOT_CONFIGURED; it never silently falls back to the
    # in-gateway dev echo adapter (see app.agents.dev_echo_policy). The secret is
    # a CREDENTIAL: env only, never committed, and must match the engine's
    # YOUTAB_AGENT_RUNTIME_SERVICE_SECRET.
    agent_runtime_engine_url: str = field(
        default_factory=lambda: _env("AGENT_RUNTIME_ENGINE_URL", "")
    )
    agent_runtime_service_secret: str = field(
        default_factory=lambda: _env("AGENT_RUNTIME_SERVICE_SECRET", "")
    )
    agent_runtime_timeout_seconds: int = field(
        default_factory=lambda: _env_int("AGENT_RUNTIME_TIMEOUT_SECONDS", 30)
    )
    agent_runtime_contract_version: str = field(
        default_factory=lambda: _env_nonempty("AGENT_RUNTIME_CONTRACT_VERSION", "1")
    )
    # Optional Host header override for engine requests (e.g. a loopback-bound
    # engine forwarded via host.docker.internal → "127.0.0.1:8091" in the dev
    # preview). Empty = use the engine URL's host (the normal production case).
    agent_runtime_engine_host_header: str = field(
        default_factory=lambda: _env("AGENT_RUNTIME_ENGINE_HOST_HEADER", "")
    )

    # ---- MinerU document-understanding boundary -----------------------------
    # Internal, self-hosted OCR/layout service that turns an image or scanned
    # (image-only) PDF into Markdown so its real content — including tables —
    # reaches the Agent. When MINERU_API_URL is unset the capability is simply
    # OFF: image/scanned attachments are refused honestly (no silent success and
    # no external call). The URL is operator configuration on a private network,
    # never user input, so it is not an SSRF sink.
    mineru_api_url: str = field(default_factory=lambda: _env("MINERU_API_URL", ""))
    mineru_timeout_seconds: int = field(
        default_factory=lambda: _env_int("MINERU_TIMEOUT_SECONDS", 120)
    )

    # ---- Brave web-search boundary ------------------------------------------
    # Fresh-web retrieval for Chat. When BRAVE_SEARCH_API_KEY is unset the
    # capability is simply OFF (fail-safe default): no external call is ever
    # made and the router never routes a turn as web-backed. Only the API KEY is
    # configurable here — the endpoint host is a fixed constant in
    # app.websearch.brave_client, so there is no operator- or user-supplied URL
    # to steer (SSRF surface is closed by construction, not by validation). The
    # result count and timeout are capped to bound cost and latency; Brave is
    # billed per query and the Owner flagged cost as a priority.
    brave_search_api_key: str = field(default_factory=lambda: _env("BRAVE_SEARCH_API_KEY", ""))
    # AUTO web search is OFF by default even when a key is set. Sending a user's
    # message text to Brave is an external disclosure of chat content, so it must
    # not happen silently on a keyword like "today": the explicit composer toggle
    # (web_search=true) always works, but the conservative auto-heuristic runs
    # only where the operator has opted the whole deployment into it. This is the
    # privacy guardrail for the "router decides" behaviour.
    web_search_auto_enabled: bool = field(
        default_factory=lambda: _env_bool("WEB_SEARCH_AUTO_ENABLED", False)
    )
    web_search_max_results: int = field(
        default_factory=lambda: _env_int("WEB_SEARCH_MAX_RESULTS", 5)
    )
    web_search_timeout_seconds: int = field(
        default_factory=lambda: _env_int("WEB_SEARCH_TIMEOUT_SECONDS", 8)
    )

    # ---- Chat -> Agent Runtime delegation (Phase 3) -------------------------
    # When a chat turn is a heavy / multi-step / agentic task, the turn can be
    # handed to the Agent Runtime (which has web browsing, tools and a tool loop)
    # instead of answered by a single LLM completion. This is OFF by default and
    # fail-safe: it activates ONLY when BOTH the flag is on AND a concrete agent
    # id is configured. It stays off until the Owner has (a) chosen the agent id,
    # (b) confirmed the usage/billing model for delegated turns, and (c) ratified
    # the agentic-control ADR — see the Phase 3 notes. The agent id and goal_mode
    # are configuration, not hard-coded guesses, so the same code serves whatever
    # agent the Owner points it at.
    chat_agent_delegation_enabled: bool = field(
        default_factory=lambda: _env_bool("CHAT_AGENT_DELEGATION_ENABLED", False)
    )
    chat_delegation_agent: str = field(default_factory=lambda: _env("CHAT_DELEGATION_AGENT", ""))
    chat_delegation_goal_mode: bool = field(
        default_factory=lambda: _env_bool("CHAT_DELEGATION_GOAL_MODE", False)
    )
    # How long chat STREAMS a delegated run before handing it off. This is a
    # presentation budget, not the run's lifetime: when it expires the turn
    # closes and the client follows the run from there. It is not a cost control
    # — `chat_delegation_run_max_seconds` below is.
    chat_delegation_max_wait_seconds: int = field(
        default_factory=lambda: _env_int("CHAT_DELEGATION_MAX_WAIT_SECONDS", 300)
    )
    # The run's OWN ceiling, enforced by the engine (`enforce_max_runtime`).
    # Until this was passed, nothing bounded a delegated run at all: the engine
    # defaults `max_runtime_seconds` to None and the gateway never set it, so
    # chat's only way to stop a runaway was to cancel the run when its own
    # 300s stream budget expired. That destroyed real work — a measured
    # document job needed 6m34s and was killed at 5m00s with its output
    # discarded. Bounding the run here is what makes it safe to stop watching
    # without killing it. 30 minutes covers the long agentic jobs we have
    # measured with room to spare, while still being a ceiling.
    chat_delegation_run_max_seconds: int = field(
        default_factory=lambda: _env_int("CHAT_DELEGATION_RUN_MAX_SECONDS", 1800)
    )

    # ---- redis / qdrant / minio ---------------------------------------------
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", "redis://redis:6379/0"))
    qdrant_url: str = field(default_factory=lambda: _env("QDRANT_URL", "http://qdrant:6333"))

    # ---- providers / telephony ----------------------------------------------
    ai_provider: str = field(default_factory=lambda: _env("AI_PROVIDER", "youtab"))
    # Lower-cased here, and that matters beyond tidiness. This variable selects
    # more than a carrier: `simulated` also switches the prepaid credit gate off
    # (`app/voice/service.place_call`), on the sound reasoning that a call which
    # reaches no carrier and bills nothing should not need paying for. That
    # reasoning holds everywhere except production, where the same sentence
    # reads: lose one line from .env and every call is free — the compose
    # default is `simulated`, so no attacker and no bug in this repository is
    # required. `assert_production_safe` below refuses to boot on it, and a
    # comparison against a value that had not been normalised would let
    # `SIMULATED` walk straight past that check.
    call_provider: str = field(
        default_factory=lambda: (_env("CALL_PROVIDER", "simulated") or "simulated").strip().lower()
    )

    # ---- security headers / CORS --------------------------------------------
    # Empty default = no CORS allowed; flip on per-deployment via env.
    cors_allowed_origins: str = field(default_factory=lambda: _env("CORS_ALLOWED_ORIGINS", ""))
    # HSTS max-age. The browser keeps the policy this long; default 1 year.
    hsts_max_age: int = field(default_factory=lambda: _env_int("HSTS_MAX_AGE", 31_536_000))
    # Content-Security-Policy header value. Override per-deployment.
    csp_policy: str = field(
        default_factory=lambda: _env_nonempty(
            "CSP_POLICY",
            "default-src 'self'; img-src 'self' data: https:; "
            "script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "connect-src 'self' https://api.youtab.io; "
            "frame-ancestors 'none'; base-uri 'self'; object-src 'none'",
        )
    )

    # ---- request safety ------------------------------------------------------
    max_request_body_bytes: int = field(
        default_factory=lambda: _env_int("MAX_REQUEST_BODY_BYTES", 10 * 1024 * 1024)
    )

    # ---- observability / logging --------------------------------------------
    # Filesystem directory for runtime + audit logs. Default ``/app/logs``
    # matches the production container mount; CI / dev / test override via
    # ``LOG_DIR=/tmp/<x>`` or the conftest.py monkeypatch + reset_settings()
    # pattern. ADR 0003 and this module's own docstring make settings.py the
    # only place that reads env vars for operationally-sensitive values; the
    # prior hardcoded path in ``app/observability/logger.py`` and
    # ``app/logging/audit.py`` bypassed that contract — surfaced by PR #24,
    # root-caused in ``docs/progress/PHASE_C_ANALYSIS_B_LOGDIR_INVESTIGATION.md``.
    log_dir: str = field(default_factory=lambda: _env("LOG_DIR", "/app/logs"))

    @property
    def agent_runtime_enabled(self) -> bool:
        """True when the engine boundary is fully configured (URL + strong secret)."""
        return bool(
            self.agent_runtime_engine_url
            and self.agent_runtime_service_secret
            and len(self.agent_runtime_service_secret) >= 43
        )

    # ---- production safety checks -------------------------------------------
    @property
    def is_production(self) -> bool:
        return self.app_env.lower() in {"prod", "production"}

    def assert_production_safe(self) -> None:
        """Hard-fail the boot if the gateway would start with insecure defaults
        in a production-flagged environment.

        We refuse to be the kind of platform that ships with ``fallback_secret``
        or ``change_me_postgres_password``. The check is precise — it parses
        the database URL and only inspects the *password* component, never the
        host or scheme — so legitimate URLs (``postgresql://...@postgres:5432``)
        are accepted on their merits.
        """
        if not self.is_production:
            return

        problems: list[str] = []

        # JWT secret
        if self.jwt_secret.strip().lower() in INSECURE_JWT_PLACEHOLDERS:
            problems.append("JWT_SECRET is unset or a known placeholder")
        elif len(self.jwt_secret) < 32:
            problems.append("JWT_SECRET is shorter than 32 characters")

        if not self.memory_cursor_hmac_key:
            problems.append("MEMORY_CURSOR_HMAC_KEY is unset")
        elif len(self.memory_cursor_hmac_key) < 32:
            problems.append("MEMORY_CURSOR_HMAC_KEY is shorter than 32 characters")
        elif self.memory_cursor_hmac_key == self.jwt_secret:
            problems.append("MEMORY_CURSOR_HMAC_KEY must be distinct from JWT_SECRET")

        # Database password — extracted from DSN, not substring-matched.
        db_password = _extract_db_password(self.database_url)
        if db_password.strip().lower() in INSECURE_DB_PASSWORD_PLACEHOLDERS:
            problems.append("DATABASE_URL password is unset or a known placeholder")
        elif len(db_password) < MIN_PRODUCTION_PASSWORD_LENGTH:
            problems.append(
                f"DATABASE_URL password is shorter than {MIN_PRODUCTION_PASSWORD_LENGTH} characters"
            )

        if not self.learning_adoption_database_url:
            problems.append("LEARNING_ADOPTION_DATABASE_URL is unset")
        elif self.learning_adoption_database_url == self.database_url:
            problems.append("LEARNING_ADOPTION_DATABASE_URL must be distinct from DATABASE_URL")
        else:
            adoption_password = _extract_db_password(self.learning_adoption_database_url)
            if adoption_password.strip().lower() in INSECURE_DB_PASSWORD_PLACEHOLDERS:
                problems.append(
                    "LEARNING_ADOPTION_DATABASE_URL password is unset or a known placeholder"
                )
            elif len(adoption_password) < MIN_PRODUCTION_PASSWORD_LENGTH:
                problems.append(
                    "LEARNING_ADOPTION_DATABASE_URL password is shorter than "
                    f"{MIN_PRODUCTION_PASSWORD_LENGTH} characters"
                )

        if self.learning_verifier_database_url:
            problems.append("Gateway must not possess LEARNING_VERIFIER_DATABASE_URL")
        if self.learning_producer_database_url:
            problems.append("Gateway must not possess LEARNING_PRODUCER_DATABASE_URL")
        if self.learning_evidence_signing_keys not in {"", "{}"}:
            problems.append("Gateway must not possess LEARNING_EVIDENCE_SIGNING_KEYS")
        channel_keys = {
            "LEARNING_PRODUCER_SERVICE_KEY": self.learning_producer_service_key,
            "LEARNING_VERIFIER_SERVICE_KEY": self.learning_verifier_service_key,
        }
        sensitive = {
            self.jwt_secret,
            self.memory_cursor_hmac_key,
            db_password,
            _extract_db_password(self.learning_adoption_database_url),
        }
        for name, key in channel_keys.items():
            if len(key) < 32:
                problems.append(f"{name} is unset or too short")
            elif key in sensitive:
                problems.append(f"{name} must be purpose-distinct")
        if (
            self.learning_producer_service_key
            and self.learning_producer_service_key == self.learning_verifier_service_key
        ):
            problems.append("Learning producer and verifier service keys must be distinct")
        if not _internal_authority_url_is_safe(
            self.learning_producer_service_url, suffix="producer"
        ):
            problems.append("LEARNING_PRODUCER_SERVICE_URL must name the internal producer")
        if not _internal_authority_url_is_safe(
            self.learning_verifier_service_url, suffix="verifier"
        ):
            problems.append("LEARNING_VERIFIER_SERVICE_URL must name the internal verifier")

        try:
            evidence_keys = json.loads(self.learning_evidence_verify_keys)
        except (TypeError, ValueError):
            evidence_keys = None
        if not isinstance(evidence_keys, dict) or not evidence_keys:
            problems.append("LEARNING_EVIDENCE_VERIFY_KEYS must be a non-empty JSON keyring")
        else:
            try:
                self.learning_evidence_keyring()
            except (RuntimeError, ValueError):
                problems.append("LEARNING_EVIDENCE_VERIFY_KEYS contains an invalid public key")

        if problems:
            raise RuntimeError(
                "Refusing to boot in production with insecure defaults: "
                + "; ".join(problems)
                + ". See docs/architecture/security.md (A02, A05) and ADR 0003."
            )

    def learning_evidence_keyring(self) -> dict[str, Any]:
        """Return public-only Ed25519 keys; these cannot mint evidence."""

        # Keep the deployment-policy module importable in the bounded parser
        # environment. Runtime cryptography remains mandatory when the keyring
        # is actually validated or used.
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        raw = json.loads(self.learning_evidence_verify_keys)
        if not isinstance(raw, dict) or not raw:
            raise RuntimeError("learning evidence verification keyring unavailable")
        keys: dict[str, Ed25519PublicKey] = {}
        for key_id, encoded in raw.items():
            if not isinstance(key_id, str) or not key_id or not isinstance(encoded, str):
                raise RuntimeError("learning evidence public keyring malformed")
            try:
                public_bytes = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error) as error:
                raise RuntimeError("learning evidence public keyring malformed") from error
            if len(public_bytes) != 32:
                raise RuntimeError("learning evidence public key must be Ed25519")
            keys[key_id] = Ed25519PublicKey.from_public_bytes(public_bytes)
        return keys

    def assert_learning_verifier_production_safe(self) -> None:
        """Validate the isolated verifier without importing Gateway authority."""

        if not self.is_production:
            return
        problems: list[str] = []
        password = ""
        if not self.learning_verifier_database_url:
            problems.append("LEARNING_VERIFIER_DATABASE_URL is unset")
        else:
            password = _extract_db_password(self.learning_verifier_database_url)
            if password.strip().lower() in INSECURE_DB_PASSWORD_PLACEHOLDERS:
                problems.append("LEARNING_VERIFIER_DATABASE_URL password is insecure")
            elif len(password) < MIN_PRODUCTION_PASSWORD_LENGTH:
                problems.append("LEARNING_VERIFIER_DATABASE_URL password is too short")
        if self.learning_adoption_database_url:
            problems.append("Learning verifier must not possess adoption database authority")
        if self.learning_producer_database_url:
            problems.append("Learning verifier must not possess producer database authority")
        try:
            signing_keys = json.loads(self.learning_evidence_signing_keys)
        except (TypeError, ValueError):
            signing_keys = None
        if not isinstance(signing_keys, dict) or not signing_keys:
            problems.append("LEARNING_EVIDENCE_SIGNING_KEYS must be a non-empty JSON keyring")
        elif any(
            not isinstance(key_id, str) or not key_id or not isinstance(root, str) or len(root) < 32
            for key_id, root in signing_keys.items()
        ):
            problems.append("LEARNING_EVIDENCE_SIGNING_KEYS contains an invalid root")
        elif password in signing_keys.values():
            problems.append(
                "LEARNING_EVIDENCE_SIGNING_KEYS must be distinct from the verifier database credential"
            )
        elif len(set(signing_keys.values())) != len(signing_keys):
            problems.append("LEARNING_EVIDENCE_SIGNING_KEYS contains duplicate private roots")
        elif len(signing_keys) != 1:
            problems.append(
                "LEARNING_EVIDENCE_SIGNING_KEYS must contain exactly one active private root"
            )
        if problems:
            raise RuntimeError("Refusing unsafe Learning verifier: " + "; ".join(problems))

    def assert_learning_producer_production_safe(self) -> None:
        """Validate candidate intake without granting evidence or adoption authority."""

        if not self.is_production:
            return
        problems: list[str] = []
        if not self.learning_producer_database_url:
            problems.append("LEARNING_PRODUCER_DATABASE_URL is unset")
        else:
            password = _extract_db_password(self.learning_producer_database_url)
            if password.strip().lower() in INSECURE_DB_PASSWORD_PLACEHOLDERS:
                problems.append("LEARNING_PRODUCER_DATABASE_URL password is insecure")
            elif len(password) < MIN_PRODUCTION_PASSWORD_LENGTH:
                problems.append("LEARNING_PRODUCER_DATABASE_URL password is too short")
        if self.learning_adoption_database_url:
            problems.append("Learning producer must not possess adoption database authority")
        if self.learning_verifier_database_url:
            problems.append("Learning producer must not possess verifier database authority")
        if self.learning_evidence_signing_keys not in {"", "{}"}:
            problems.append("Learning producer must not possess evidence signing authority")
        try:
            self.learning_evidence_keyring()
        except (RuntimeError, ValueError):
            problems.append("Learning producer requires valid public evidence keys")
        if problems:
            raise RuntimeError("Refusing unsafe Learning producer: " + "; ".join(problems))

    def assert_learning_authority_api_production_safe(self) -> None:
        """Validate a non-ingress DB authority API without evidence signing power."""

        if not self.is_production:
            return
        problems: list[str] = []
        if self.learning_evidence_signing_keys not in {"", "{}"}:
            problems.append("Learning authority API must not possess evidence signing authority")
        expected_dsn = ""
        service_key = ""
        if self.process_role == "learning-producer-api":
            expected_dsn = self.learning_producer_database_url
            service_key = self.learning_producer_service_key
            if not self.learning_producer_database_url:
                problems.append("LEARNING_PRODUCER_DATABASE_URL is unset")
            if self.learning_verifier_service_key:
                problems.append("Learning producer API has verifier transport authority")
            if self.learning_verifier_database_url or self.learning_adoption_database_url:
                problems.append("Learning producer API has unrelated database authority")
        elif self.process_role == "learning-verifier-api":
            expected_dsn = self.learning_verifier_database_url
            service_key = self.learning_verifier_service_key
            if not self.learning_verifier_database_url:
                problems.append("LEARNING_VERIFIER_DATABASE_URL is unset")
            if self.learning_producer_service_key:
                problems.append("Learning verifier API has producer transport authority")
            if self.learning_producer_database_url or self.learning_adoption_database_url:
                problems.append("Learning verifier API has unrelated database authority")
        else:
            problems.append("unknown Learning authority API role")
        if expected_dsn and self.database_url != expected_dsn:
            problems.append("DATABASE_URL must equal the dedicated Learning authority DSN")
        authority_password = _extract_db_password(expected_dsn)
        if authority_password.strip().lower() in INSECURE_DB_PASSWORD_PLACEHOLDERS:
            problems.append("Learning authority database password is insecure")
        elif len(authority_password) < MIN_PRODUCTION_PASSWORD_LENGTH:
            problems.append("Learning authority database password is too short")
        if len(service_key) < 32:
            problems.append("Learning authority directional service key is unset or too short")
        if service_key == authority_password:
            problems.append("Learning authority service and database secrets must be distinct")
        try:
            self.learning_evidence_keyring()
        except (RuntimeError, ValueError):
            problems.append("Learning authority API requires valid public evidence keys")
        forbidden_credentials = (
            "JWT_SECRET",
            "MEMORY_CURSOR_HMAC_KEY",
            "OPENAI_API_KEY",
            "DEEPSEEK_API_KEY",
            "MOONSHOT_API_KEY",
            "MOLLIE_API_KEY",
            "TWILIO_AUTH_TOKEN",
            "GOOGLE_OAUTH_CLIENT_SECRET",
        )
        present = [name for name in forbidden_credentials if os.getenv(name)]
        if present:
            problems.append("request/provider credentials are forbidden: " + ", ".join(present))
        if problems:
            raise RuntimeError("Refusing unsafe Learning authority API: " + "; ".join(problems))

    def assert_memory_maintenance_configured(self) -> None:
        """Fail the privileged Memory worker path, without blocking migrations."""

        if self.is_production and not self.memory_maintenance_database_url:
            raise RuntimeError(
                "Refusing privileged Memory work in production without "
                "MEMORY_MAINTENANCE_DATABASE_URL"
            )

    def assert_memory_worker_production_safe(self) -> None:
        """Validate the isolated worker without importing Gateway authority.

        The worker needs one dedicated database identity and Qdrant. Giving it
        request-signing or provider credentials merely to satisfy Gateway boot
        checks would collapse the process boundary this role exists to create.
        """

        if not self.is_production:
            return
        problems: list[str] = []
        if not self.memory_maintenance_database_url:
            problems.append("MEMORY_MAINTENANCE_DATABASE_URL is unset")
        if self.database_url != self.memory_maintenance_database_url:
            problems.append("DATABASE_URL must equal the dedicated maintenance DSN")
        for name, dsn in (
            ("DATABASE_URL", self.database_url),
            ("MEMORY_MAINTENANCE_DATABASE_URL", self.memory_maintenance_database_url),
        ):
            password = _extract_db_password(dsn)
            if password.strip().lower() in INSECURE_DB_PASSWORD_PLACEHOLDERS:
                problems.append(f"{name} password is unset or a known placeholder")
            elif len(password) < MIN_PRODUCTION_PASSWORD_LENGTH:
                problems.append(
                    f"{name} password is shorter than {MIN_PRODUCTION_PASSWORD_LENGTH} characters"
                )
        forbidden_credentials = (
            "JWT_SECRET",
            "MEMORY_CURSOR_HMAC_KEY",
            "OPENAI_API_KEY",
            "DEEPSEEK_API_KEY",
            "MOONSHOT_API_KEY",
            "MOLLIE_API_KEY",
            "TWILIO_AUTH_TOKEN",
            "GOOGLE_OAUTH_CLIENT_SECRET",
        )
        present = [name for name in forbidden_credentials if os.getenv(name)]
        if present:
            problems.append("request/provider credentials are forbidden: " + ", ".join(present))
        if problems:
            raise RuntimeError(
                "Refusing to boot Memory maintenance worker in production: " + "; ".join(problems)
            )

    def assert_can_serve_calls_safely(self) -> None:
        """Refuse to *serve* with the telephony provider that bills nothing.

        `simulated` turns the prepaid credit gate off in `place_call`, on the
        sound reasoning that a call reaching no carrier and billing nothing
        should not need paying for. In production the same setting means
        anyone who can reach the endpoint calls for free, and the compose file
        defaults to it — so one dropped line in .env is enough, with no
        attacker and no bug required.

        Separate from :meth:`assert_production_safe`, and that separation is
        the whole point of this method existing.

        It was inside that check, which every process loading settings
        triggers — including the Alembic runner, which has no telephony
        environment and no business having one. The production deploy died in
        `RUN_MIGRATIONS` on `alembic current`, a read-only command, because
        importing `env.py` was enough to fail the check. Nothing had migrated
        yet, but nothing could deploy either.

        A secret being a placeholder makes any process unsafe. A telephony
        provider only matters to the one answering call requests, so only that
        one asks.
        """
        if not self.is_production:
            return
        if self.call_provider == "simulated":
            raise RuntimeError(
                "Refusing to serve in production with CALL_PROVIDER='simulated': "
                "it disables the prepaid credit gate and makes every call free. "
                "Set CALL_PROVIDER in .env. "
                "See docs/architecture/security.md (A02, A05) and ADR 0003."
            )
        if not self.call_provider:
            raise RuntimeError(
                "Refusing to serve in production with CALL_PROVIDER unset. "
                "See docs/architecture/security.md (A02, A05) and ADR 0003."
            )


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        # Validate before publishing the singleton. Publishing first made a
        # failed initial production boot fail open: later callers received the
        # cached invalid object without rerunning its role safety gate.
        candidate = Settings()
        if candidate.process_role == "gateway":
            candidate.assert_production_safe()
        elif candidate.process_role == "memory-maintenance-worker":
            candidate.assert_memory_worker_production_safe()
        elif candidate.process_role == "learning-verifier":
            candidate.assert_learning_verifier_production_safe()
        elif candidate.process_role == "learning-producer":
            candidate.assert_learning_producer_production_safe()
        elif candidate.process_role in {"learning-producer-api", "learning-verifier-api"}:
            candidate.assert_learning_authority_api_production_safe()
        else:
            raise RuntimeError(f"Unknown YOUTAB_PROCESS_ROLE: {candidate.process_role!r}")
        _settings = candidate
    return _settings


def reset_settings() -> None:
    """Test hook."""
    global _settings
    _settings = None
