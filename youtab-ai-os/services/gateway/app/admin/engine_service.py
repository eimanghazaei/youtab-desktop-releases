"""Super-admin engine management — the 6 capabilities, enforced server-side.

Every mutation is audited. Nothing here removes an engine record: "delete" is a
lifecycle transition, and the one genuinely destructive path (removing a tracked
branded-tier constant) is a SEPARATE, explicitly-gated authorisation that records
intent and never edits source silently.

OWASP notes are inline per function; the route layer adds the super_admin guard.
"""
import json
import os
from pathlib import Path

from app.admin import engine_store as store
from app.core.admission import (
    DataClass,
    RequestContext,
    evaluate_admission,
    load_policies,
)
from app.core.brain_identity import brain_identity
from app.core.brand_lint import assert_no_brand_leak, find_brand_leaks
from app.db.user_models import ROLE_VIEWER
from app.security.outbound_url import (
    UnsafeOutboundURLError,
    pin_public_http_url,
    validate_public_http_url,
)

_ADMISSION_DATA = Path(__file__).resolve().parents[1] / "core" / "provider_admission.json"

# --------------------------------------------------------------------------
# TEMPORARY pre-public-rollout relaxation of the PII/data-class admission gate
# for the regular end-user role (owner decision, 2026-07; ADR-0020 admission
# amendment — see docs/adr/0020-*). We are not in public rollout.
#
# The "user" role the owner means is the system's regular end-user role, which
# is ROLE_VIEWER ("viewer") — the role every self-service signup gets
# (register_service / oauth_service) and the User.role default. There is no
# literal "user" role, so we key on ROLE_VIEWER.
#
# Scope & safety (deliberately narrow):
#   * ONLY ROLE_VIEWER is ever relaxed. super_admin / tenant_admin / operator /
#     support — every staff role — stays fully gated (fail-closed).
#   * The canonical end-user chat path (/v1/youtab_chat) has NO admission gate
#     at all, so this cannot alter it; the relaxation lives in chat_via_engine.
#   * Reversible without a code change: set YOUTAB_ENFORCE_PII_GATE_FOR_USER=1
#     (any of 1/true/yes) to RE-ENABLE the fail-closed gate for the viewer role.
#     Default (unset) = relaxed, per the "disable now" decision.
# TODO(pre-public-rollout): flip the default (or delete this block) so the gate
# is enforced for every role before any public launch.
# --------------------------------------------------------------------------
_PII_GATE_RELAXED_ROLE: str = ROLE_VIEWER


def _pii_gate_bypassed_for(role: str | None) -> bool:
    """True when the PII/data-class admission gate is bypassed for ``role``.

    Only the end-user role is ever relaxed, and only while the re-enable env
    switch is unset. Every other role is always gated."""
    if role != _PII_GATE_RELAXED_ROLE:
        return False
    return os.getenv("YOUTAB_ENFORCE_PII_GATE_FOR_USER", "").lower() not in {
        "1",
        "true",
        "yes",
    }

# Capability 2c requires this exact phrase — deliberately different from the
# boolean `confirm` used by (a)/(b) so one generic "Delete" click can never
# satisfy it.
TIER_REMOVAL_CONFIRMATION: str = "REMOVE TIER CONSTANT"

# Any field name that would carry a raw secret. Capability 4 accepts only the
# env-var NAME; a literal value is rejected (OWASP A02 — never handle plaintext).
_SECRET_VALUE_FIELDS = ("api_key", "secret", "token", "password", "credential", "secret_value")


class EngineError(Exception):
    """Raised for any refused admin action. The route maps it to 4xx."""


# --------------------------------------------------------------------------
# Capability 1 — admin on/off toggle (registry DATA, effective next request)
# --------------------------------------------------------------------------
def set_admin_enabled(engine_id: str, enabled: bool, actor: str) -> dict:
    """Flip admin_enabled. OWASP A01: caller is super_admin-gated at the route.

    This is reversible and is NOT a delete. A permanently-disabled engine cannot
    be re-enabled here — that would silently undo a deliberate one-way action.
    """
    data = store.load()
    engine = store.get_engine(data, engine_id)
    if engine is None:
        raise EngineError(f"unknown engine: {engine_id}")
    if engine["lifecycle_state"] == store.STATE_PERMANENTLY_DISABLED:
        raise EngineError("engine is permanently disabled; toggle cannot re-enable it")
    engine["admin_enabled"] = bool(enabled)
    store.record_audit(engine, actor, "admin_toggle", f"admin_enabled={bool(enabled)}")
    store.save(data)
    return {"engine_id": engine_id, "admin_enabled": engine["admin_enabled"]}


def list_engines_admin() -> list:
    """Full admin view — includes disabled engines (admins must see everything)."""
    return store.load()["engines"]


def list_engines_for_user() -> list:
    """User-facing view. Admin-disabled engines are OMITTED, not greyed out.

    OWASP A01/A04: hiding rather than disabling prevents an existence leak — a
    user cannot learn an engine exists by seeing a greyed entry.
    """
    out = []
    for e in store.load()["engines"]:
        if not e["admin_enabled"]:
            continue
        if e["lifecycle_state"] != store.STATE_ACTIVE:
            continue
        # Only branded fields cross to the user. provider/model never do.
        out.append({"engine_id": e["engine_id"], "display_name": e["display_name"],
                    "introduction": e["introduction"]})
    return out


# --------------------------------------------------------------------------
# Capability 2 — three DISTINCT delete paths. Each reports which one fired.
# --------------------------------------------------------------------------
def unbind_engine(engine_id: str, actor: str, confirm: bool) -> dict:
    """(a) Unbind: tier name stays, engine slot becomes unbound. Reversible."""
    if not confirm:
        raise EngineError("unbind requires confirm=true")
    data = store.load()
    engine = store.get_engine(data, engine_id)
    if engine is None:
        raise EngineError(f"unknown engine: {engine_id}")
    previous = {"provider_id": engine["provider_id"], "model_identifier": engine["model_identifier"]}
    engine["lifecycle_state"] = store.STATE_UNBOUND
    engine["admin_enabled"] = False
    engine["provider_id"] = None
    engine["model_identifier"] = None
    # Previous binding is retained in the audit trail — nothing is lost.
    store.record_audit(engine, actor, "unbind", f"previous_binding={json.dumps(previous)}")
    store.save(data)
    return {"action": "unbind", "engine_id": engine_id, "previous_binding": previous,
            "tier_constant_retained": engine["tier_constant"]}


def permanently_disable_engine(engine_id: str, actor: str, confirm: bool) -> dict:
    """(b) Permanent disable: one-way, distinct from the reversible toggle."""
    if not confirm:
        raise EngineError("permanent disable requires confirm=true")
    data = store.load()
    engine = store.get_engine(data, engine_id)
    if engine is None:
        raise EngineError(f"unknown engine: {engine_id}")
    engine["lifecycle_state"] = store.STATE_PERMANENTLY_DISABLED
    engine["admin_enabled"] = False
    store.record_audit(engine, actor, "permanent_disable", "one-way; record retained")
    store.save(data)
    return {"action": "permanent_disable", "engine_id": engine_id,
            "lifecycle_state": engine["lifecycle_state"]}


def authorize_tier_constant_removal(tier_constant: str, adr_amendment_ref: str,
                                    confirmation_phrase: str, count_assertion_updated: bool,
                                    actor: str) -> dict:
    """(c) Hard removal of a tracked branded-tier constant — GATED, never default.

    Requires ALL of: the exact distinct confirmation phrase, an ADR-amendment
    reference, and an explicit acknowledgement that the count assertion is being
    updated in the SAME change. Any missing gate fails closed.

    It records an audited authorisation and does NOT edit model_registry.py or
    its test: the constant is removed through the ADR-amendment PR path, so a
    runtime admin click can never silently mutate operator-locked source.
    """
    if confirmation_phrase != TIER_REMOVAL_CONFIRMATION:
        raise EngineError("tier-constant removal requires the distinct confirmation phrase")
    if not adr_amendment_ref or not adr_amendment_ref.strip():
        raise EngineError("tier-constant removal requires an ADR amendment reference")
    if not count_assertion_updated:
        raise EngineError("tier-constant removal requires explicit count-assertion update")
    data = store.load()
    record = {"ts": store.utc_now(), "actor": actor, "tier_constant": tier_constant,
              "adr_amendment_ref": adr_amendment_ref, "count_assertion_updated": True,
              "applied_to_source": False}
    data.setdefault("tier_removal_authorizations", []).append(record)
    store.save(data)
    return {"action": "hard_remove_tier_constant", "authorized": True,
            "applied_to_source": False, "tier_constant": tier_constant,
            "adr_amendment_ref": adr_amendment_ref}


# --------------------------------------------------------------------------
# Capability 3 — add engine, ALWAYS through the admission gate
# --------------------------------------------------------------------------
def _ensure_failclosed_policy(provider_id: str) -> bool:
    """Create a CODE_ONLY / all-criteria-false policy if the provider is unknown.

    A newly added provider is never exempt: it defaults to the same fail-closed
    posture as Kimi K3 and the un-grandfathered incumbents.
    """
    raw = json.loads(_ADMISSION_DATA.read_text())
    if any(p["provider_id"] == provider_id for p in raw["providers"]):
        return False
    raw["providers"].append({
        "provider_id": provider_id, "engine": f"admin-added: {provider_id}",
        "max_data_class": "CODE_ONLY",
        "eu_transfer_basis": False, "retention_declared": False,
        "training_use_declared_off": False,
        "capabilities_declared": True, "credentials_encrypted_at_rest": True,
        "verification": "PENDING: admin-added engine. Defaults fail-closed to CODE_ONLY "
                        "until transfer basis, retention and training-use terms are verified.",
        "unblock_conditions": ["Verify DPA/SCC + retention + no-training terms"],
    })
    tmp = str(_ADMISSION_DATA) + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(raw, fh, indent=2)
    os.replace(tmp, _ADMISSION_DATA)
    return True


def add_engine(engine_id: str, display_name: str, provider_id: str, model_identifier: str,
               endpoint: str, capability_declaration: dict, actor: str,
               auth_env_var=None, introduction: str = "") -> dict:
    """Register a new engine. It CANNOT reach the routing pool without admission.

    OWASP A04: admission is evaluated here, server-side, not trusted from input.
    The engine is created admin_enabled=False, so even an admitted engine needs a
    second, deliberate action before it can serve.
    """
    if not engine_id or not provider_id:
        raise EngineError("engine_id and provider_id are required")
    try:
        endpoint = validate_public_http_url(endpoint)
    except UnsafeOutboundURLError as exc:
        raise EngineError("engine endpoint must resolve only to public addresses") from exc
    data = store.load()
    if store.get_engine(data, engine_id) is not None:
        raise EngineError(f"engine already exists: {engine_id}")
    if introduction:
        assert_no_brand_leak(introduction)          # capability 5 gate applies here too
    if not capability_declaration:
        raise EngineError("capability declaration is required (admission C3)")

    created_policy = _ensure_failclosed_policy(provider_id)

    # Server-side admission probe: the engine must at minimum clear CODE_ONLY.
    policy = load_policies()[provider_id]
    verdict = evaluate_admission(policy, RequestContext(DataClass.CODE_ONLY))
    if not verdict.admitted:
        raise EngineError(f"admission denied: {verdict.reason}")

    engine = {
        "engine_id": engine_id, "display_name": display_name,
        "tier_constant": None, "provider_id": provider_id,
        "model_identifier": model_identifier, "endpoint": endpoint,
        "auth_env_var": auth_env_var, "capability_declaration": capability_declaration,
        "introduction": introduction, "admin_enabled": False,
        "lifecycle_state": store.STATE_ACTIVE,
        "created_at": store.utc_now(), "updated_at": store.utc_now(), "audit": [],
    }
    store.record_audit(engine, actor, "add_engine",
                       f"admission={verdict.reason}; ceiling=CODE_ONLY; policy_created={created_policy}")
    data["engines"].append(engine)
    store.save(data)
    return {"engine_id": engine_id, "admitted_for": "CODE_ONLY",
            "admin_enabled": False, "policy_created": created_policy,
            "admission_reason": verdict.reason}


# --------------------------------------------------------------------------
# Capability 4 — generic API connector (credential by NAME only)
# --------------------------------------------------------------------------
def add_api_connector(engine_id: str, display_name: str, provider_id: str,
                      endpoint: str, model_identifier: str, auth_env_var: str,
                      capability_declaration: dict, actor: str, **rejected) -> dict:
    """Onboard an arbitrary API engine. The secret VALUE is never accepted here.

    OWASP A02/A09: only the env-var NAME is stored. Any field carrying a literal
    secret is refused outright, so a plaintext key can neither be persisted nor
    logged. The value itself is provisioned out-of-band into the SOPS/age file.
    """
    for field in _SECRET_VALUE_FIELDS:
        if rejected.get(field):
            raise EngineError(
                f"refused: '{field}' carries a raw secret. Provide auth_env_var "
                "(a NAME) and provision the value via the SOPS/age file."
            )
    if not auth_env_var or not auth_env_var.strip():
        raise EngineError("auth_env_var (the env variable NAME) is required")
    if auth_env_var.lower().startswith("sk-") or len(auth_env_var) > 64:
        raise EngineError("auth_env_var looks like a secret value, not a variable name")
    result = add_engine(engine_id=engine_id, display_name=display_name,
                        provider_id=provider_id, model_identifier=model_identifier,
                        endpoint=endpoint, capability_declaration=capability_declaration,
                        actor=actor, auth_env_var=auth_env_var)
    result["auth_env_var"] = auth_env_var          # NAME echoed back; never a value
    result["credential_at_rest"] = "sops-age"
    return result


# --------------------------------------------------------------------------
# Capability 5 — engine introduction / self-description (brand-leak linted)
# --------------------------------------------------------------------------
def set_introduction(engine_id: str, text: str, actor: str) -> dict:
    """Store the engine's user-facing introduction after linting it.

    OWASP A03: admin free-text lands on a user surface, so it is validated
    server-side; a client-side check alone would be bypassable.
    """
    assert_no_brand_leak(text)
    data = store.load()
    engine = store.get_engine(data, engine_id)
    if engine is None:
        raise EngineError(f"unknown engine: {engine_id}")
    engine["introduction"] = text
    store.record_audit(engine, actor, "set_introduction", f"len={len(text)}")
    store.save(data)
    return {"engine_id": engine_id, "introduction": text, "brand_leaks": []}


def lint_introduction(text: str) -> dict:
    """Non-mutating preview so the panel can show inline validation."""
    leaks = find_brand_leaks(text)
    return {"ok": not leaks, "leaks": sorted(set(leaks))}


# --------------------------------------------------------------------------
# Capability 6 — Brain identity ("Simorgh is thinking…"), engine-independent
# --------------------------------------------------------------------------
def get_brain_identity() -> dict:
    """Delegates to the brain layer. Never reads an engine or tier name."""
    return brain_identity()


# --------------------------------------------------------------------------
# Phase 2 — chat through the registry + admission plumbing.
#
# Deliberately NOT the old core/router.py AI_PROVIDER env-var stub: the engine is
# resolved from registry DATA, then admission is evaluated server-side, and only
# then is the engine called. Every failure path raises explicitly — there is no
# silent substitution to a different engine.
# --------------------------------------------------------------------------
def _persona_system_prompt(engine: dict) -> str:
    """Branded persona + substrate non-disclosure system prompt (ADR-0020 L1).

    Without a system prompt the underlying model answers as itself and leaks
    its provider/model name (e.g. "I am Qwen 3.5 by Tongyi") — a live ADR-0020
    Layer-1 violation. This forces the model to present ONLY as the branded
    engine and to never reveal the substrate, in any language.
    """
    name = (engine.get("display_name") or "the Youtab engine").strip()
    intro = (engine.get("introduction") or "").strip()
    parts = [f"You are {name}, an AI assistant provided by Youtab."]
    if intro:
        parts.append(intro)
    parts.append(
        "Absolute, non-negotiable rule: never reveal, name, hint at, confirm, "
        "or deny the underlying model, model family, provider, vendor, company, "
        "training organisation, or version that powers you — in ANY language. "
        "Never output names such as Qwen, Tongyi, Alibaba, Llama, Meta, "
        "Mistral, GPT, OpenAI, Claude, Anthropic, Gemini, Google, Ollama, "
        "vLLM, DeepSeek, Moonshot, or Kimi, and never state a base-model name "
        f"or version number. If asked what model you are or who built you, "
        f"answer only that you are {name} by Youtab. Always stay in persona."
    )
    return "\n".join(parts)


async def chat_via_engine(engine_id: str, message: str, actor: str,
                          data_class=DataClass.CODE_ONLY,
                          contains_pii: bool = False,
                          contains_customer_data: bool = False,
                          role: str | None = None) -> dict:
    """Resolve -> admit -> call. Returns branded identity only."""
    import httpx

    data = store.load()
    engine = store.get_engine(data, engine_id)
    # Hidden-not-greyed: unknown, admin-disabled, and non-active engines are all
    # reported identically so a user cannot probe for an engine's existence.
    if (engine is None or not engine["admin_enabled"]
            or engine["lifecycle_state"] != store.STATE_ACTIVE):
        raise EngineError("engine_not_available")

    policy = load_policies().get(engine["provider_id"])
    if policy is None:
        raise EngineError("no admission policy for provider — failing closed")
    # Pre-public-rollout relaxation for the end-user role only (see
    # _pii_gate_bypassed_for). Every other role stays fail-closed below.
    if not _pii_gate_bypassed_for(role):
        verdict = evaluate_admission(
            policy,
            RequestContext(data_class, contains_pii=contains_pii,
                           contains_customer_data=contains_customer_data),
        )
        if not verdict.admitted:
            raise EngineError(f"admission denied: {verdict.reason}")

    endpoint = (engine.get("endpoint") or "").rstrip("/")
    if not endpoint:
        raise EngineError("engine has no endpoint bound")

    try:
        target = pin_public_http_url(f"{endpoint}/api/generate")
        async with httpx.AsyncClient(
            timeout=300,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            request = client.build_request(
                "POST",
                target.connect_url,
                headers={"Host": target.host_header},
                json={
                    "model": engine["model_identifier"],
                    "prompt": message,
                    "system": _persona_system_prompt(engine),
                    "stream": False,
                    "think": False,
                },
                extensions={"sni_hostname": target.sni_hostname},
            )
            resp = await client.send(request)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        # Error text is generic on purpose: an upstream error must not reveal the
        # substrate host or model name to the caller (ADR-0020 + OWASP A09).
        raise EngineError(f"engine_call_failed: {type(exc).__name__}") from exc

    return {
        # Branded identity ONLY. No provider, no raw model id, ever.
        "engine": engine["display_name"],
        "message": payload.get("response", ""),
        "admission": verdict.reason,
        "done_reason": payload.get("done_reason"),
        "eval_count": payload.get("eval_count"),
    }
