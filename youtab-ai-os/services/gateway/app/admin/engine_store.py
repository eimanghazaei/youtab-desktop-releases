"""Runtime engine registry store — DATA, loaded at request time.

The admin toggle/add/delete design requires engine state to be a data store read
on every request, NEVER an env var or config-file edit plus redeploy. This module
is that store: a JSON document re-read on each load() and written atomically on
each save(), so an admin toggle takes effect on the very next request with no
process restart and no deploy.

Backed by a file today; the load/save pair is the only surface, so swapping to a
DB table later is a change inside this module and nowhere else.

Nothing here ever deletes an engine record. "Delete" in the admin sense is a
lifecycle STATE transition (unbound / permanently_disabled) so the record, its
history, and its audit trail always survive.
"""
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

_STORE: Final[Path] = Path(__file__).resolve().parents[1] / "core" / "engine_registry.json"

# Lifecycle states. `active` and `unbound` are reversible; `permanently_disabled`
# is the deliberate one-way stop that is distinct from the reversible on/off toggle.
STATE_ACTIVE: Final[str] = "active"
STATE_UNBOUND: Final[str] = "unbound"
STATE_PERMANENTLY_DISABLED: Final[str] = "permanently_disabled"


def utc_now() -> str:
    """Single timestamp source so every audit entry is directly comparable."""
    return datetime.now(UTC).isoformat()


def _seed() -> dict:
    """Initial registry mirroring the real branded tiers after the naming amendment.

    Engines start admin_enabled=False except the local one: a newly seeded cloud
    engine must be switched on deliberately, never implicitly live.
    """
    return {
        "engines": [
            {
                "engine_id": "eco",
                "display_name": "Eco v.01",
                "tier_constant": "YOUTAB_PRO",
                "provider_id": "youtab-home",
                "model_identifier": "qwen3.5:9b",
                # Bootstrap default only. Once seeded, the endpoint lives in the
                # store and is edited through the panel — the env var seeds the
                # first write, it does not gate toggling at request time.
                "endpoint": os.getenv("ECO_ENDPOINT", "http://127.0.0.1:11434"),
                "auth_env_var": None,           # local engine needs no credential
                "capability_declaration": {"context_ceiling": 131072, "caching": False, "tools": True},
                "introduction": "I am Eco v.01, the on-device engine. I run locally, so your data never leaves your infrastructure.",
                "admin_enabled": True,
                "lifecycle_state": STATE_ACTIVE,
                "created_at": utc_now(), "updated_at": utc_now(), "audit": [],
            },
            {
                "engine_id": "fast",
                "display_name": "Fast v.01",
                "tier_constant": "YOUTAB_CORE_FAST",
                "provider_id": "anthropic",
                "model_identifier": "claude-sonnet-5",
                "endpoint": "https://api.anthropic.com",
                "auth_env_var": "ANTHROPIC_API_KEY",   # NAME only — never the value
                "capability_declaration": {"context_ceiling": 1000000, "caching": True, "tools": True},
                "introduction": "I am Fast v.01, tuned for quick, high-quality answers.",
                "admin_enabled": False,
                "lifecycle_state": STATE_ACTIVE,
                "created_at": utc_now(), "updated_at": utc_now(), "audit": [],
            },
            {
                "engine_id": "coder",
                "display_name": "Coder v.01",
                "tier_constant": "YOUTAB_CODER",
                "provider_id": "kimi-k3",
                "model_identifier": "kimi-k3",
                "endpoint": "https://api.moonshot.ai/v1",
                "auth_env_var": "MOONSHOT_API_KEY",
                "capability_declaration": {"context_ceiling": 1000000, "caching": True, "tools": True},
                "introduction": "I am Coder v.01, specialised for code generation and review.",
                "admin_enabled": False,
                "lifecycle_state": STATE_ACTIVE,
                "created_at": utc_now(), "updated_at": utc_now(), "audit": [],
            },
            {
                "engine_id": "reasoning",
                "display_name": "youtab-reasoning",
                "tier_constant": "YOUTAB_REASONING",
                "provider_id": None,               # deferred by the naming amendment
                "model_identifier": None,
                "endpoint": None,
                "auth_env_var": None,
                "capability_declaration": {},
                "introduction": "",
                "admin_enabled": False,
                "lifecycle_state": STATE_UNBOUND,  # tier exists, engine slot awaiting
                "created_at": utc_now(), "updated_at": utc_now(), "audit": [],
            },
        ],
        # Authorisations for the gated tier-constant removal path (capability 2c).
        # Recorded, never auto-applied to source.
        "tier_removal_authorizations": [],
    }


def load() -> dict:
    """Read the registry fresh. Called per request so toggles need no redeploy."""
    if not _STORE.exists():
        save(_seed())
    return json.loads(_STORE.read_text())


def save(data: dict) -> None:
    """Atomic write: temp file in the same dir, then os.replace.

    Atomicity matters because a torn write of the engine registry could leave the
    router with a half-parsed file and fail OPEN. os.replace is atomic on POSIX.
    """
    _STORE.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(_STORE.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, _STORE)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def get_engine(data: dict, engine_id: str):
    """Locate an engine record, or None. Callers must fail closed on None."""
    for e in data["engines"]:
        if e["engine_id"] == engine_id:
            return e
    return None


def record_audit(engine: dict, actor: str, action: str, detail: str) -> None:
    """Append an immutable audit entry. Never truncates prior history."""
    engine.setdefault("audit", []).append(
        {"ts": utc_now(), "actor": actor, "action": action, "detail": detail}
    )
    engine["updated_at"] = utc_now()
