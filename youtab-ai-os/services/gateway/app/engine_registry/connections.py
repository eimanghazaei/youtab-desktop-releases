"""How to REACH a provider — endpoint and credential env var name, as data.

The Engine Registry deliberately holds no endpoint and no credential. That is
right: a registry entry describes *inventory and evidence*, and putting a URL in
it would let a belief about where an engine lives stand in for a check.

But something has to know. Until this module existed that something was a dict
literal in ``app.youtab_chat.executors.registry`` mapping three provider ids to
three hardcoded base URLs and three env var names. Which meant a provider the
Owner added from the console could be registered, named, activated and bound —
and still had nowhere to send a request. The console could describe an engine it
could not reach.

So the reach-facts move here, into a file the Owner writes through a governed
path, and the executor registry reads them instead of holding them.

What is stored, and what is emphatically not
--------------------------------------------
Stored: ``provider_id``, ``base_url``, and the **NAME** of the environment
variable holding the credential.

Not stored, ever: the credential itself. :func:`_reject_secret_shaped` refuses
anything that looks like a key before it can be written, because this file is
committed, and a secret that reaches it has already leaked by the time anybody
notices. The value is read from the process environment at request time, exactly
as it was before — that part does not change, and must not.

``base_url`` must be ``https://``. A provider added over plaintext would ship
every prompt and every bearer token in the clear, and the console is the one
place where that mistake is a single form field away.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _resolve_path() -> Path:
    """Where the connections file lives — durable by default.

    Anything under the application package is in the image layer, so a console
    write there is discarded by the next ``up -d --build``. The activation
    journal learned that the expensive way: every attestation vanished on a
    rebuild and an admitted engine silently became unroutable. This uses the
    same governance directory and the same env-var override, so both survive by
    the same mechanism and there is one thing to mount rather than two.

    Falls back to the package directory when the governance directory is not
    writable, which is the case in tests and in a bare checkout. The seed
    defaults below make that fallback harmless: no file simply means the three
    shipped providers.
    """
    override = os.environ.get("ENGINE_CONNECTIONS_PATH", "").strip()
    if override:
        return Path(override)
    governance = Path("/app/var/governance")
    if governance.is_dir() and os.access(governance, os.W_OK):
        return governance / "provider_connections.v1.json"
    return Path(__file__).resolve().parent / "connections.v1.json"


CONNECTIONS_PATH: Path = _resolve_path()

#: Provider ids and env var names are identifiers, not free text. Anchored so a
#: newline or a shell metacharacter cannot ride along into a header name.
_IDENTIFIER = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_ENV_VAR_NAME = re.compile(r"^[A-Z][A-Z0-9_]{2,63}$")

#: Substrings that mean somebody pasted a value where a NAME belongs. Kept
#: deliberately broad: a false refusal costs one confused minute, and a missed
#: one commits a live credential to git.
_SECRET_SHAPES: tuple[str, ...] = ("sk-", "bearer ", "api_key=", "token=", "secret=")


class ProviderConnectionError(ValueError):
    """A connection record was refused. Never carries the offending value."""


class ProviderConnection(BaseModel):
    """Where one provider's OpenAI-compatible endpoint lives, and which env var
    holds its bearer token."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider_id: str = Field(min_length=1, max_length=64)
    base_url: str = Field(min_length=8, max_length=512)
    #: NAME only. ``None`` for a local runtime that needs no credential.
    auth_env_var: str | None = Field(default=None, max_length=64)
    # Absent on historical rows: infer their existing environment/none behavior.
    credential_mode: str | None = None
    #: Which adapter implementation speaks to it. Only one exists today; the
    #: field is here so adding a second is a data change with a code change
    #: beside it, rather than a silent reinterpretation of every existing row.
    adapter: str = Field(default="openai_compat", max_length=32)

    @field_validator("provider_id")
    @classmethod
    def _identifier(cls, value: str) -> str:
        if not _IDENTIFIER.match(value):
            raise ProviderConnectionError(
                "provider id must be letters, digits, dot, dash or underscore"
            )
        return value

    @field_validator("base_url")
    @classmethod
    def _https_only(cls, value: str) -> str:
        url = value.strip().rstrip("/")
        if not url.startswith("https://"):
            # The one exception a developer will reach for is localhost, and it
            # is not needed: the local runtime is registered in code with its
            # own adapter and never passes through here.
            raise ProviderConnectionError(
                "base_url must be https:// — a provider endpoint carries a token"
            )
        if any(ch in url for ch in ("\n", "\r", " ")):
            raise ProviderConnectionError("base_url must not contain whitespace")
        parsed = urlsplit(url)
        if not parsed.hostname or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
            raise ProviderConnectionError("base_url must not contain credentials, query or fragment")
        return url

    @field_validator("auth_env_var")
    @classmethod
    def _env_var_name_only(cls, value: str | None) -> str | None:
        if value is None:
            return None
        candidate = value.strip()
        if not candidate:
            return None
        lowered = candidate.lower()
        if any(shape in lowered for shape in _SECRET_SHAPES):
            raise ProviderConnectionError(
                "auth_env_var must be the NAME of an environment variable, not a credential"
            )
        if not _ENV_VAR_NAME.match(candidate):
            raise ProviderConnectionError(
                "auth_env_var must look like an env var name: UPPER_SNAKE_CASE, e.g. ACME_API_KEY"
            )
        return candidate

    @model_validator(mode="after")
    def _credential_source(self) -> ProviderConnection:
        mode = self.credential_mode or ("environment" if self.auth_env_var else "none")
        if mode not in {"environment", "backend", "none"}:
            raise ProviderConnectionError("unknown credential mode")
        if (mode == "environment") != bool(self.auth_env_var):
            raise ProviderConnectionError("environment mode requires an env var name; other modes forbid it")
        return self

    @property
    def effective_credential_mode(self) -> str:
        return self.credential_mode or ("environment" if self.auth_env_var else "none")

    def credential_present(self) -> bool:
        """Whether the named variable actually holds something, right now.

        A boolean, and only ever a boolean. The console needs to distinguish
        "you have not installed the key yet" from "the key is wrong", and this
        answers the first without the second ever passing through a response
        body, a log line or a screenshot.
        """
        if self.effective_credential_mode == "backend":
            from app.engine_registry.provider_credentials import present

            return present(self.provider_id)
        if self.effective_credential_mode == "none":
            return True
        return bool(os.environ.get(self.auth_env_var, "").strip())


#: Shipped defaults. These are the three rows that used to be a dict literal in
#: the executor registry, moved verbatim so this change adds a seam without
#: changing a single dispatch decision.
_SEED: tuple[ProviderConnection, ...] = (
    ProviderConnection(
        provider_id="moonshot",
        base_url="https://api.moonshot.ai/v1",
        auth_env_var="MOONSHOT_API_KEY",
    ),
    ProviderConnection(
        provider_id="deepseek",
        base_url="https://api.deepseek.com/v1",
        auth_env_var="DEEPSEEK_API_KEY",
    ),
    ProviderConnection(
        provider_id="openai",
        base_url="https://api.openai.com/v1",
        auth_env_var="OPENAI_API_KEY",
    ),
)


def _write_atomically(path: Path, payload: bytes) -> None:
    """Replace ``path`` or leave it exactly as it was.

    Same reasoning as the Registry's own writer: a truncate-then-write that is
    interrupted leaves a file that will not parse, and this one decides where
    every cloud request is sent.
    """
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".connections-", suffix=".tmp")
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def _serialize(connections: dict[str, ProviderConnection]) -> bytes:
    document: dict[str, Any] = {
        "schema_version": "1.0.0",
        "connections": [connections[key].model_dump(mode="json") for key in sorted(connections)],
    }
    return (json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


def load_connections(*, path: Path | None = None) -> dict[str, ProviderConnection]:
    """Every known provider connection, keyed by provider id.

    Read fresh on every call rather than cached, so a connection the Owner adds
    from the console takes effect on the next request instead of on the next
    deploy — which is the entire difference between a console and a form that
    files a ticket.

    A missing file yields the seed rather than an error: a deployment that has
    never used the console must behave exactly as it did before this module
    existed.
    """
    target = path or CONNECTIONS_PATH
    seeded = {item.provider_id: item for item in _SEED}
    if not target.exists():
        return seeded
    try:
        document = json.loads(target.read_text(encoding="utf-8"))
        rows = document.get("connections", [])
    except (OSError, json.JSONDecodeError) as error:
        raise ProviderConnectionError(
            f"provider connections file is unreadable: {error}"
        ) from error

    for row in rows:
        connection = ProviderConnection.model_validate(row)
        seeded[connection.provider_id] = connection
    return seeded


def upsert_connection(connection: ProviderConnection, *, path: Path | None = None) -> None:
    """Add or replace one provider connection.

    Validation has already happened by construction — a ``ProviderConnection``
    cannot exist with a plaintext endpoint or a pasted secret — so this is only
    the write.
    """
    target = path or CONNECTIONS_PATH
    connections = load_connections(path=target)
    connections[connection.provider_id] = connection
    _write_atomically(target, _serialize(connections))


def remove_connection(provider_id: str, *, path: Path | None = None) -> None:
    """Forget how to reach a provider. Refuses silently-unknown ids."""
    target = path or CONNECTIONS_PATH
    connections = load_connections(path=target)
    if provider_id not in connections:
        raise ProviderConnectionError(f"unknown provider connection: {provider_id}")
    del connections[provider_id]
    _write_atomically(target, _serialize(connections))


__all__ = [
    "CONNECTIONS_PATH",
    "ProviderConnection",
    "ProviderConnectionError",
    "load_connections",
    "remove_connection",
    "upsert_connection",
]
