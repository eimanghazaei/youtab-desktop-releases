"""Super-admin engine management HTTP surface (capabilities 1-6).

Every mutating route is behind require_role("super_admin") — OWASP A01. The
service layer holds the enforcement; this layer only authenticates, validates
shapes, and maps refusals to status codes, so the guarantees cannot be bypassed
by calling the API directly instead of using the panel.

Route prefixes are a promise about WHO may call, not a folder name
-----------------------------------------------------------------
``/v1/superadmin/...`` is the Owner. ``/v1/admin/...`` is staff. A reader — or a
future reverse proxy, or an access review — must be able to tell which of the
two a path is from the path alone, without opening the handler to check the
guard.

The activation and binding routes at the bottom of this file are therefore
mounted under ``/v1/superadmin/`` even though they live beside the older
``/v1/admin/engines`` routes here. Those older routes are ALSO
``require_role("super_admin")``: their prefix predates this rule and is
misleading, and moving them now would break a shipped console. New Owner
surfaces do not inherit that mistake.

``require_role`` is exact-match — it compares the role for equality, with no
hierarchy — so a staff ``admin`` receives 403 on every route below. The prefix
and the guard say the same thing, which is the point.

Route shapes deliberately separate the three delete paths (capability 2):
  (a) POST /v1/admin/engines/{id}/unbind
  (b) POST /v1/admin/engines/{id}/permanent-disable
  (c) POST /v1/admin/engines/tier-constant-removal   <- NOT under an engine id,
      so a generic per-engine "Delete" call can never reach it by accident.
"""

from app.admin import activation_service as act
from app.admin import binding_service as bind
from app.admin import cognition_service as cognition
from app.admin import engine_selection_service as selection
from app.admin import engine_service as svc
from app.admin import registry_service as reg
from app.admin import routing_service as routing
from app.auth.dependencies import get_current_user, require_role
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_ADMIN_WRITE
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/v1/admin/engines", tags=["admin-engines"])

# Owner-only surfaces live under /v1/superadmin/. See the module docstring:
# the prefix is a promise about WHO may call, and these two are guarded by
# require_role("super_admin"), so they belong here and not beside the older
# /v1/admin/engines routes they sit next to in this file.
superadmin_engines_router = APIRouter(prefix="/v1/superadmin/engines", tags=["superadmin"])
profiles_router = APIRouter(prefix="/v1/superadmin/profiles", tags=["superadmin"])
routing_router = APIRouter(prefix="/v1/superadmin/routing", tags=["superadmin"])
cognition_router = APIRouter(prefix="/v1/superadmin/cognition", tags=["superadmin"])
#: Which Engine does the NON-chat thinking. Separate from ``routing_router``
#: because they answer different questions about different traffic: that one
#: orders the chat tier ladder, this one assigns the four cognitive purposes
#: that never touch a tier. Folding them into one path would invite the reading
#: that reordering the ladder also moves agent reasoning, which it does not.
selection_router = APIRouter(prefix="/v1/superadmin/engine-selection", tags=["superadmin"])
brain_router = APIRouter(prefix="/v1/admin", tags=["admin-engines"])
public_router = APIRouter(prefix="/v1/engines", tags=["engines"])


def _actor(user: dict) -> str:
    """Stable audit identity. Falls back so an audit entry is never anonymous."""
    return str(user.get("email") or user.get("sub") or user.get("user_id") or "unknown")


def _guard(fn, *a, **kw):
    """Map service refusals to HTTP without leaking internals (OWASP A09)."""
    try:
        return fn(*a, **kw)
    except svc.EngineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except ValueError as exc:  # brand-lint rejection
        raise HTTPException(status_code=422, detail=str(exc)) from None


class ToggleBody(BaseModel):
    enabled: bool


class ConfirmBody(BaseModel):
    confirm: bool = False


class TierRemovalBody(BaseModel):
    tier_constant: str = Field(min_length=1)
    adr_amendment_ref: str = Field(min_length=1)
    confirmation_phrase: str = Field(min_length=1)
    count_assertion_updated: bool = False


class AddEngineBody(BaseModel):
    engine_id: str = Field(min_length=1, max_length=64)
    display_name: str = Field(min_length=1, max_length=64)
    provider_id: str = Field(min_length=1, max_length=64)
    model_identifier: str = Field(min_length=1, max_length=128)
    endpoint: str = Field(min_length=1, max_length=512)
    capability_declaration: dict = Field(default_factory=dict)
    introduction: str = ""


class ConnectorBody(AddEngineBody):
    # NAME of the env var only. A raw secret is refused by the service.
    auth_env_var: str = Field(min_length=1, max_length=64)


class IntroBody(BaseModel):
    text: str = Field(max_length=4000)


@router.get("")
async def list_engines(user=Depends(require_role("super_admin"))):
    """Admin view — includes disabled engines, which admins must be able to see."""
    return {"engines": svc.list_engines_admin()}


@router.patch("/{engine_id}/toggle")
async def toggle_engine(
    engine_id: str, body: ToggleBody, user=Depends(require_role("super_admin"))
):
    """Capability 1 — reversible admin on/off, effective on the next request."""
    return _guard(svc.set_admin_enabled, engine_id, body.enabled, _actor(user))


@router.post("/{engine_id}/unbind")
async def unbind(engine_id: str, body: ConfirmBody, user=Depends(require_role("super_admin"))):
    """Capability 2a — the default, low-friction delete. Tier name survives."""
    return _guard(svc.unbind_engine, engine_id, _actor(user), body.confirm)


@router.post("/{engine_id}/permanent-disable")
async def permanent_disable(
    engine_id: str, body: ConfirmBody, user=Depends(require_role("super_admin"))
):
    """Capability 2b — one-way disable. Distinct from the reversible toggle."""
    return _guard(svc.permanently_disable_engine, engine_id, _actor(user), body.confirm)


@router.post("/tier-constant-removal")
async def tier_constant_removal(body: TierRemovalBody, user=Depends(require_role("super_admin"))):
    """Capability 2c — separate, triple-gated authorisation. Never a delete click.

    Records an audited authorisation; the constant itself is removed through the
    ADR-amendment PR path, never by mutating operator-locked source at runtime.
    """
    return _guard(
        svc.authorize_tier_constant_removal,
        body.tier_constant,
        body.adr_amendment_ref,
        body.confirmation_phrase,
        body.count_assertion_updated,
        _actor(user),
    )


@router.post("")
async def add_engine(body: AddEngineBody, user=Depends(require_role("super_admin"))):
    """Capability 3 — always through admission; created disabled and CODE_ONLY."""
    return _guard(
        svc.add_engine,
        body.engine_id,
        body.display_name,
        body.provider_id,
        body.model_identifier,
        body.endpoint,
        body.capability_declaration,
        _actor(user),
        None,
        body.introduction,
    )


@router.post("/api-connector")
async def add_connector(body: ConnectorBody, user=Depends(require_role("super_admin"))):
    """Capability 4 — generic API engine. Credential by env-var NAME only."""
    return _guard(
        svc.add_api_connector,
        body.engine_id,
        body.display_name,
        body.provider_id,
        body.endpoint,
        body.model_identifier,
        body.auth_env_var,
        body.capability_declaration,
        _actor(user),
    )


@router.put("/{engine_id}/introduction")
async def set_introduction(
    engine_id: str, body: IntroBody, user=Depends(require_role("super_admin"))
):
    """Capability 5 — validated server-side so a client bypass cannot leak a name."""
    return _guard(svc.set_introduction, engine_id, body.text, _actor(user))


@router.post("/introduction/lint")
async def lint_introduction(body: IntroBody, user=Depends(require_role("super_admin"))):
    """Non-mutating preview so the panel can show inline validation."""
    return svc.lint_introduction(body.text)


@brain_router.get("/brain-identity")
async def brain_identity(user=Depends(require_role("super_admin"))):
    """Capability 6 — the Brain's own identity. Never an engine or tier name."""
    return svc.get_brain_identity()


@public_router.get("")
async def user_visible_engines(user=Depends(get_current_user)):
    """User-facing list. Admin-disabled engines are OMITTED (no existence leak)."""
    return {"engines": svc.list_engines_for_user()}


class ChatBody(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    # Declared sensitivity. Flags below can only RAISE it, never lower it.
    data_class: str = "CODE_ONLY"
    contains_pii: bool = False
    contains_customer_data: bool = False


@public_router.post("/{engine_id}/chat")
async def engine_chat(engine_id: str, body: ChatBody, user=Depends(require_role("super_admin"))):
    """Phase 2 — chat through registry + admission, not the AI_PROVIDER stub.

    An unknown, admin-disabled, or admission-denied engine all fail explicitly;
    the brain never silently swaps in a different engine.
    """
    from app.core.admission import DataClass

    try:
        dc = DataClass[body.data_class.upper()]
    except KeyError:
        raise HTTPException(status_code=422, detail="unknown data_class") from None
    try:
        return await svc.chat_via_engine(
            engine_id,
            body.message,
            _actor(user),
            dc,
            body.contains_pii,
            body.contains_customer_data,
            role=user.get("role"),
        )
    except svc.EngineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


# ---------------------------------------------------------------------------
# Activation and bindings — the two decisions that used to require SSH.
#
# Neither of these adds a permission. Both call the same governed primitives the
# CLI calls, so anything the command line refuses is refused here, with the same
# message, for the same reason. What changes is only that the Owner can reach
# them from the console instead of from a shell on the host — which is the
# difference between an engine being activatable and an engine being activated.
# ---------------------------------------------------------------------------


def _guard_admin(fn, *a, **kw):
    """Map activation/binding refusals to 400 without leaking internals."""
    try:
        return fn(*a, **kw)
    except (act.ActivationAdminError, bind.BindingAdminError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


class AttestBody(BaseModel):
    state: str = Field(min_length=1, max_length=64)
    #: A POINTER to evidence, never the evidence. The journal screens this for
    #: credential-shaped text before it is appended, and the append is permanent.
    evidence_ref: str = Field(min_length=1, max_length=256)
    reason: str = Field(default="", max_length=256)
    #: Preview by default. A governed transition should never be one stray
    #: click away, and the preview runs every refusal the write runs.
    apply: bool = False


class RevokeBody(BaseModel):
    state: str = Field(min_length=1, max_length=64)
    reason: str = Field(min_length=1, max_length=256)
    apply: bool = False


class RebindBody(BaseModel):
    primary_engine_id: str = Field(min_length=1, max_length=64)
    alternate_engine_ids: list[str] = Field(default_factory=list, max_length=8)
    apply: bool = False


class ProfileStateBody(BaseModel):
    state: str = Field(min_length=1, max_length=32)
    apply: bool = False


@superadmin_engines_router.get("/activation")
async def activation_overview(user=Depends(require_role("super_admin"))):
    """Every engine: what it is, what it can perceive, and whether it may serve.

    Capability and admission are reported side by side because they are the two
    independent reasons an engine will not take a turn, and they are constantly
    mistaken for each other. An engine can pass all seven governance states and
    still refuse an image — the registry says it has no eyes, and no amount of
    attesting changes that.
    """
    return act.activation_overview()


@superadmin_engines_router.get("/{engine_id}/activation")
async def engine_activation(engine_id: str, user=Depends(require_role("super_admin"))):
    """The seven states for one engine, and which are still missing."""
    return _guard_admin(act.engine_activation, engine_id)


@superadmin_engines_router.post("/{engine_id}/attest")
async def attest_state(engine_id: str, body: AttestBody, user=Depends(require_role("super_admin"))):
    """Attest one governance state. Owner-only, ordered, append-only, audited."""
    return _guard_admin(
        act.attest,
        engine_id=engine_id,
        state=body.state,
        evidence_ref=body.evidence_ref,
        reason=body.reason,
        actor=_actor(user),
        apply=body.apply,
    )


@superadmin_engines_router.post("/{engine_id}/revoke")
async def revoke_state(engine_id: str, body: RevokeBody, user=Depends(require_role("super_admin"))):
    """Withdraw one attestation. Appends a revocation; never deletes history."""
    return _guard_admin(
        act.revoke,
        engine_id=engine_id,
        state=body.state,
        reason=body.reason,
        actor=_actor(user),
        apply=body.apply,
    )


@profiles_router.get("")
async def list_profile_bindings(user=Depends(require_role("super_admin"))):
    """Every tier, the engine behind it, and the engines it could legally take."""
    return bind.list_bindings()


@profiles_router.post("/{profile_id}/rebind")
async def rebind_profile(
    profile_id: str, body: RebindBody, user=Depends(require_role("super_admin"))
):
    """Point a tier at a different engine. Does NOT offer it to users."""
    return _guard_admin(
        bind.rebind,
        profile_id=profile_id,
        primary_engine_id=body.primary_engine_id,
        alternate_engine_ids=body.alternate_engine_ids,
        actor=_actor(user),
        apply=body.apply,
    )


@profiles_router.post("/{profile_id}/state")
async def set_profile_state(
    profile_id: str, body: ProfileStateBody, user=Depends(require_role("super_admin"))
):
    """Enable or retire a tier — the second decision, taken separately."""
    return _guard_admin(
        bind.set_state,
        profile_id=profile_id,
        state=body.state,
        actor=_actor(user),
        apply=body.apply,
    )


# ---------------------------------------------------------------------------
# Inventory, naming and order — the three things the Owner asked to do from the
# panel instead of from a shell.
#
# 1. add an engine WITH its API (endpoint + credential env var name)
# 2. give the model its public name
# 3. say which request goes to which model — the ladder order
#
# All three are governed writes. None of them adds a permission: the registry
# mutations are the same calls the command line makes, and the routing policy is
# validated by its own contract before a byte is written.
# ---------------------------------------------------------------------------


def _guard_registry(fn, *a, **kw):
    """Map registry/routing/cognition console refusals to 400 without leaking
    internals."""
    try:
        return fn(*a, **kw)
    except (
        reg.RegistryAdminError,
        routing.RoutingAdminError,
        cognition.CognitionAdminError,
    ) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


class AddEngineWithApiBody(BaseModel):
    engine_id: str = Field(min_length=1, max_length=64)
    provider_id: str = Field(min_length=1, max_length=64)
    #: The provider's OWN model name. It goes on the wire verbatim, so a
    #: prettified version here is a 404 at the vendor.
    model_id: str = Field(min_length=1, max_length=128)
    base_url: str = Field(min_length=8, max_length=512)
    #: The NAME of the environment variable, never the key. Anything shaped
    #: like a credential is refused before it can reach a committed file.
    auth_env_var: str | None = Field(default=None, max_length=64)
    credential_mode: str | None = None
    family: str = Field(default="openai", max_length=32)
    modalities: list[str] = Field(default_factory=lambda: ["text"], max_length=4)
    context_window: int = Field(default=0, ge=0, le=10_000_000)
    tool_calling: bool = False
    tool_calling_evidence_ref: str | None = None
    #: Optional at creation. An engine with no public name is inventory the
    #: router cannot reach, which is a legitimate state to sit in while you
    #: evaluate it.
    product_name: str | None = Field(default=None, max_length=64)
    apply: bool = False


class ProductNameBody(BaseModel):
    #: ``None`` withdraws the name, returning the engine to unreachable
    #: inventory. Distinct from the empty string, which is refused.
    product_name: str | None = Field(default=None, max_length=64)
    apply: bool = False


class RemoveBody(BaseModel):
    apply: bool = False


class RoutingPolicyBody(BaseModel):
    #: Position 1 answers first. THIS is "which request goes to which model".
    text_ladder: list[str] = Field(min_length=1, max_length=8)
    image_tier: str = Field(min_length=1, max_length=64)
    heavy_image_tier: str = Field(min_length=1, max_length=64)
    document_tier: str = Field(min_length=1, max_length=64)
    apply: bool = False


@superadmin_engines_router.get("/inventory")
async def engine_inventory(user=Depends(require_role("super_admin"))):
    """Every engine and provider, with capability, name and reachability.

    Reports whether each provider's credential env var is SET — a boolean, and
    only ever a boolean. It distinguishes "the key was never installed" from
    "the key is wrong" without the key itself passing through a response body,
    a log line, or a screenshot of this panel.
    """
    return _guard_registry(reg.inventory)


@superadmin_engines_router.post("/with-api")
async def add_engine_with_api(
    body: AddEngineWithApiBody, user=Depends(require_role("super_admin"))
):
    """Capability 1 — register an engine AND how to reach it.

    Distinct from the older ``POST /v1/admin/engines`` and its api-connector
    sibling, which write a separate runtime store that routing never reads. An
    engine added there could be listed, toggled and described, and would never
    take a request. This writes the governed Registry record and the provider
    connection, which are the two things routing actually consults.

    Created disabled, unevaluated and un-admitted: adding an engine cannot put
    it in front of a user. That stays a separate, audited decision in the
    activation journal.
    """
    return _guard_registry(
        reg.add_engine,
        engine_id=body.engine_id,
        provider_id=body.provider_id,
        model_id=body.model_id,
        base_url=body.base_url,
        auth_env_var=body.auth_env_var,
        credential_mode=body.credential_mode,
        family=body.family,
        modalities=body.modalities,
        context_window=body.context_window,
        tool_calling=body.tool_calling,
        tool_calling_evidence_ref=body.tool_calling_evidence_ref,
        product_name=body.product_name,
        actor=_actor(user),
        apply=body.apply,
    )


def _backend_credential_connection(provider_id: str):
    from app.engine_registry.connections import load_connections

    connection = load_connections().get(provider_id)
    if connection is None or connection.effective_credential_mode != "backend":
        raise HTTPException(status_code=404, detail="backend credential provider not found")
    return connection


@superadmin_engines_router.put(
    "/providers/{provider_id}/credential",
    dependencies=[Depends(require_step_up(SCOPE_ADMIN_WRITE))],
)
async def store_provider_credential(
    provider_id: str, request: Request,
    user=Depends(require_role("super_admin")),
):
    """Install or rotate a backend-held key. Never return its value."""
    from app.engine_registry.provider_credentials import ProviderCredentialError, store

    _backend_credential_connection(provider_id)
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(status_code=400, detail="invalid credential request") from None
    if not isinstance(body, dict) or set(body) - {"api_key", "step_up_token"} or not isinstance(body.get("api_key"), str):
        raise HTTPException(status_code=400, detail="invalid credential request")
    try:
        store(provider_id, body["api_key"])
    except ProviderCredentialError:
        raise HTTPException(status_code=503, detail="provider credential unavailable") from None
    return {"provider_id": provider_id, "credential_present": True}


@superadmin_engines_router.delete(
    "/providers/{provider_id}/credential",
    dependencies=[Depends(require_step_up(SCOPE_ADMIN_WRITE))],
)
async def delete_provider_credential(
    provider_id: str, user=Depends(require_role("super_admin")),
):
    """Revoke the backend key; subsequent dispatches must fail closed."""
    from app.engine_registry.provider_credentials import ProviderCredentialError, remove

    _backend_credential_connection(provider_id)
    try:
        remove(provider_id)
    except ProviderCredentialError:
        raise HTTPException(status_code=503, detail="provider credential unavailable") from None
    return {"provider_id": provider_id, "credential_present": False}


@superadmin_engines_router.put("/{engine_id}/product-name")
async def set_product_name(
    engine_id: str, body: ProductNameBody, user=Depends(require_role("super_admin"))
):
    """Capability 2 — the name the model answers under, and that MOVES TRAFFIC.

    Routing resolves tiers by this name. It is not the profile catalogue's
    label and not the introduction prose, and the distinction is easy to lose:
    you can rebind a tier all day and chat will not move.

    Brand-linted server-side, because the string becomes a tier name on a user
    surface and a client-side check is a suggestion.
    """
    return _guard_registry(
        reg.set_product_name,
        engine_id=engine_id,
        product_name=body.product_name,
        actor=_actor(user),
        apply=body.apply,
    )


@superadmin_engines_router.post("/{engine_id}/remove")
async def remove_engine(
    engine_id: str, body: RemoveBody, user=Depends(require_role("super_admin"))
):
    """Delete an engine record. Distinct from the reversible disable above.

    Refused while a tier's current binding points at it — that refusal prevents
    an outage on the NEXT restart rather than at the write, because the profile
    catalogue validates its bindings when it loads.
    """
    return _guard_registry(
        reg.remove_engine, engine_id=engine_id, actor=_actor(user), apply=body.apply
    )


@superadmin_engines_router.post("/providers/{provider_id}/remove")
async def remove_provider(
    provider_id: str, body: RemoveBody, user=Depends(require_role("super_admin"))
):
    """Delete a provider once nothing points at it.

    Never cascades. Removing a vendor deletes exactly the vendor, and the
    refusal lists the engines still to clear.
    """
    return _guard_registry(
        reg.remove_provider, provider_id=provider_id, actor=_actor(user), apply=body.apply
    )


@routing_router.get("")
async def routing_policy(user=Depends(require_role("super_admin"))):
    """Capability 3, read — the ladder, in order, with each rung's position.

    Rung 1 answers first; rung 2 when rung 1 cannot serve. Rungs no engine
    publishes are flagged, because such a rung is skipped at every request and
    the traffic lands one position lower with nothing on screen saying why.
    """
    return _guard_registry(routing.get_policy)


@routing_router.put("")
async def set_routing_policy(body: RoutingPolicyBody, user=Depends(require_role("super_admin"))):
    """Capability 3, write — reorder the ladder, reassign image and document.

    The image tiers are checked for SIGHT rather than for existence. A blind
    engine on the image rung reproduces the original production failure exactly:
    every layer reports success and the model answers as though nothing were
    attached.
    """
    return _guard_registry(
        routing.set_policy,
        text_ladder=body.text_ladder,
        image_tier=body.image_tier,
        heavy_image_tier=body.heavy_image_tier,
        document_tier=body.document_tier,
        actor=_actor(user),
        apply=body.apply,
    )


class CognitionPolicyBody(BaseModel):
    #: What a turn that names no level gets. Not a ceiling — the answer to "the
    #: caller expressed no preference".
    default_reasoning_effort: str = Field(min_length=1, max_length=16)
    #: ``None`` — the field omitted — means every level the wire contract
    #: defines: NO artificial ceiling, and the shipped state. A list narrows it.
    #: Absence is carried as absence rather than as a sentinel number, which is
    #: the whole point of Owner mandate §7.
    selectable_reasoning_efforts: list[str] | None = Field(default=None, max_length=8)
    apply: bool = False


@cognition_router.get("")
async def cognition_policy(user=Depends(require_role("super_admin"))):
    """Read — how hard the platform may think, and what it thinks by default.

    Reports the stored value AND what it resolves to, because an unset
    selectable set and one that happens to list all four levels behave
    identically today and differently the moment a level is added to the wire
    contract. The panel must be able to tell them apart.
    """
    return _guard_registry(cognition.get_policy)


@cognition_router.put("")
async def set_cognition_policy(
    body: CognitionPolicyBody, user=Depends(require_role("super_admin"))
):
    """Write — raise or lower the platform default, or narrow what may be asked.

    This is the capability the compiled pin removed. Until Owner mandate §7 the
    visible-reasoning level was fixed in two places at once — a schema validator
    that coerced every value to "none" and an endpoint constant that ignored the
    payload — so no amount of console work could grant a user more deliberation.

    Defaults to a preview (``apply=false``). Raising the default changes the
    shape of every turn that does not name a level, which is most of them, so
    reading the consequence is deliberately not the same action as accepting it.
    """
    return _guard_registry(
        cognition.set_policy,
        default_reasoning_effort=body.default_reasoning_effort,
        selectable_reasoning_efforts=body.selectable_reasoning_efforts,
        actor=_actor(user),
        apply=body.apply,
    )


# ---------------------------------------------------------------------------
# Capability 7 — which Engine does the thinking that is NOT chat.
#
# The ladder above orders chat. It says nothing about agent reasoning, the
# legacy inference surface, memory reflection or importance scoring, and those
# four resolved through `AI_PROVIDER` until they got a policy document of their
# own. The document had no writer, so this is it.
#
# Writes ONE file. It does not touch the activation journal: admission is a
# separate audited decision with its own routes above, and a selection route
# that could admit an engine in passing would make "point inference here" mean
# "put this engine into production".
# ---------------------------------------------------------------------------


def _guard_selection(fn, *a, **kw):
    """Map selection refusals to 400 without leaking internals."""
    try:
        return fn(*a, **kw)
    except selection.EngineSelectionAdminError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


class EngineAssignmentBody(BaseModel):
    #: A registry engine id. ``None`` unassigns the purpose, handing it back to
    #: the legacy ``AI_PROVIDER`` variable — which is distinct from the empty
    #: string, refused by the contract precisely so that a cleared form field
    #: cannot silently become that fallback.
    engine_id: str | None = Field(default=None, max_length=128)
    #: Preview by default, like every other governed write on this surface. The
    #: preview runs every refusal the write runs.
    apply: bool = False


@selection_router.get("")
async def engine_selection(user=Depends(require_role("super_admin"))):
    """Capability 7, read — what serves each cognitive purpose, and what could.

    Reports the EFFECTIVE engine per purpose, not merely the stored one. An
    unassigned purpose is served by the legacy ``AI_PROVIDER`` variable, so a
    panel showing only the document would show four empty fields for a system
    that is answering fine, and the Owner would have nothing to act on.
    """
    return _guard_selection(selection.get_selection)


@selection_router.put("/{purpose}")
async def set_engine_selection(
    purpose: str, body: EngineAssignmentBody, user=Depends(require_role("super_admin"))
):
    """Capability 7, write — point one purpose at one Engine, or unassign it.

    Refuses an engine the Registry does not define, one the activation journal
    does not admit, one with no executor bound in the model gateway, and one whose
    capabilities cannot serve the purpose (a text-only engine on ``embedding``) —
    the same gates the request path applies, so an assignment saved here is one
    the next request can actually resolve.
    """
    return _guard_selection(
        selection.set_selection,
        purpose=purpose,
        engine_id=body.engine_id,
        actor=_actor(user),
        apply=body.apply,
    )


# ---------------------------------------------------------------------------
# ADR-0048 completion — health/availability, ordered fallback, cognition policy,
# effective-configuration readback, version history and rollback.
#
# All share the selection surface and its guard. The readbacks mutate nothing;
# the writes are the same governed, versioned path as the assignment above and
# never touch the activation journal. Literal paths (/availability, /effective,
# /versions, /rollback, /cognition/policy) and the two-segment
# /{purpose}/fallback do not collide with the one-segment /{purpose} route.
# ---------------------------------------------------------------------------


class SelectionFallbackBody(BaseModel):
    #: Ordered fallback engine ids for the purpose; position 0 is tried first. An
    #: empty list clears the fallback. Each must pass the same gates as a primary.
    engine_ids: list[str] = Field(default_factory=list, max_length=8)
    apply: bool = False


class SelectionCognitionBody(BaseModel):
    #: One of the ReasoningEffort values, or ``None`` to clear. Validated
    #: server-side; an unknown value is refused, never coerced.
    reasoning_effort: str | None = Field(default=None, max_length=32)
    #: The embedding-space identity, or ``None`` to clear. Distinct from the empty
    #: string, which the contract refuses.
    embedding_space_id: str | None = Field(default=None, max_length=128)
    apply: bool = False


class SelectionRollbackBody(BaseModel):
    target_version_id: str = Field(min_length=1, max_length=64)
    apply: bool = False


@selection_router.get("/availability")
async def engine_selection_availability(user=Depends(require_role("super_admin"))):
    """Per-engine health/availability and per-purpose eligibility — a readback.

    For each Engine: whether the journal admits it, whether an executor is bound,
    whether it is therefore available to serve now, and which cognitive purposes
    its capabilities make it eligible for. Writes nothing.
    """
    return _guard_selection(selection.get_availability)


@selection_router.get("/effective")
async def engine_selection_effective(user=Depends(require_role("super_admin"))):
    """Effective configuration — what the runtime would resolve for each purpose now.

    Reports the engine that would actually serve (the assigned primary, or the
    fallback applied because the primary could not), or a typed, visible refusal.
    Capability- and fallback-aware, and policy-only: unlike the assignment read it
    does not fall back to the legacy ``AI_PROVIDER`` variable.
    """
    return _guard_selection(selection.get_effective_configuration)


@selection_router.get("/versions")
async def engine_selection_versions(user=Depends(require_role("super_admin"))):
    """The immutable version history of the cognitive policy.

    Every prior version, oldest first, with its actor, timestamp, the version it
    superseded, and (on a rollback) the version it restored.
    """
    return _guard_selection(selection.get_history)


@selection_router.post("/rollback")
async def rollback_engine_selection(
    body: SelectionRollbackBody, user=Depends(require_role("super_admin"))
):
    """Reactivate a prior policy version by writing a NEW version that restores it.

    Never mutates history. Refuses a version whose assignments are no longer
    admitted — a de-admitted version cannot be brought back as a silent refusal.
    """
    return _guard_selection(
        selection.do_rollback,
        target_version_id=body.target_version_id,
        actor=_actor(user),
        apply=body.apply,
    )


@selection_router.put("/cognition/policy")
async def set_engine_selection_cognition(
    body: SelectionCognitionBody, user=Depends(require_role("super_admin"))
):
    """Set the cognition policy — reasoning effort and embedding-space identity.

    Typed, versioned fields: changing them is a policy revision, not a code edit.
    An unknown reasoning-effort value is refused server-side.
    """
    return _guard_selection(
        selection.set_cognition,
        reasoning_effort=body.reasoning_effort,
        embedding_space_id=body.embedding_space_id,
        actor=_actor(user),
        apply=body.apply,
    )


@selection_router.put("/{purpose}/fallback")
async def set_engine_selection_fallback(
    purpose: str, body: SelectionFallbackBody, user=Depends(require_role("super_admin"))
):
    """Set one purpose's ordered fallback list.

    Each fallback runs the same identity/admission/executor/capability gates the
    primary does. Whether a stored fallback is applied is decided at resolution,
    where its live admission is re-checked — a fallback is applied only when
    admitted.
    """
    return _guard_selection(
        selection.set_fallback,
        purpose=purpose,
        engine_ids=body.engine_ids,
        actor=_actor(user),
        apply=body.apply,
    )
