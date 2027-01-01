"""The public Agent identity contract.

One authoritative answer to "which agents may I use, and what are they called",
served to Chat, the Agents app and Agent Call alike so that three surfaces
cannot drift into three different opinions about the roster.

What crosses to a client is deliberately a *separate type* rather than a
filtered dict. ``PublicAgent`` has no provider, engine, model or variant field,
so there is no field for one to be assigned to by accident, and adding one is a
visible schema change in review. That is the same argument
:class:`PublicProfileView` already makes in the registry; this module extends
it with the three things a client additionally needs -- an icon, coarse
capabilities, and whether the agent can actually serve right now -- without
letting any of them become a fingerprint of the engine underneath.

Two rules worth stating because they are easy to erode:

*Availability is derived, never asserted.* An agent is available only when its
profile is enabled AND the engine its current binding resolves to is routable,
which is the conjunction of all seven governance states folded from the
activation journal. A profile existing, or being marked enabled, is not
evidence that anything can serve it. The states live in the journal precisely
so that "we wrote enabled in a JSON file" cannot substitute for "an Owner
attested credential installation, evaluation, runtime activation and production
admission".

*Capabilities are coarse on purpose.* The engine registry knows context window,
adapter version, cost profile and a dozen other facts. Publishing that set
would let a client fingerprint which engine is behind which agent by matching
capability tuples, which is the disclosure this contract exists to prevent. So
the public surface carries four booleans that describe what the agent can do
for the user, not what it is.
"""

from __future__ import annotations

from enum import Enum
from typing import Final

from app.auth.dependencies import get_current_user
from app.db.database import SessionLocal
from app.engine_registry.activation import EngineActivationService
from app.engine_registry.profiles import LogicalProfileCatalogue, ProfileState
from app.entitlements.resolver import resolve_effective_package
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/agents", tags=["agents-public"])

# The product these agents are entitled under. Matches the id `main.py` uses
# when it resolves an API key's package, so a caller sees the same roster
# whichever door they came in through.
AGENT_PRODUCT_ID: Final[str] = "youtab_ai_os"


class AgentAvailability(str, Enum):
    """Why a client can or cannot start a session on this agent."""

    AVAILABLE = "available"
    # The agent exists and is entitled, but nothing can serve it right now.
    UNAVAILABLE = "unavailable"


# Role -> icon. A deterministic glyph per role rather than per agent, because
# the profile catalogue does not carry artwork and inventing a unique icon per
# agent here would put a design decision in a routing module. When the
# catalogue gains an `icon` field this mapping becomes the fallback for
# profiles that have not set one.
_ROLE_ICONS: Final[dict[str, str]] = {
    "reasoning": "agent-reasoning",
    "conversational": "agent-conversational",
    "economy": "agent-economy",
    "vision": "agent-vision",
}
_DEFAULT_ICON: Final[str] = "agent-generic"


class AgentCapabilities(BaseModel):
    """What the agent can do for a user. Never what it is made of."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: bool = True
    vision: bool = False
    tools: bool = False
    reasoning: bool = False


class PublicAgent(BaseModel):
    """The only agent shape a normal user's client ever receives."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_id: str = Field(min_length=1, max_length=64)
    public_label: str = Field(min_length=1, max_length=96)
    display_name: str = Field(min_length=1, max_length=64)
    display_version: str | None = None
    role: str
    icon: str
    capabilities: AgentCapabilities
    availability: AgentAvailability


def _capabilities_for(role: str) -> AgentCapabilities:
    """Coarse capabilities from the agent's declared role.

    Derived from the role rather than read off the resolved engine on purpose:
    reading the engine would make the response vary with the binding, and a
    client watching that variation could infer a rebinding it is not entitled
    to know about.
    """
    return AgentCapabilities(
        text=True,
        vision=(role == "vision"),
        tools=(role in {"reasoning", "conversational"}),
        reasoning=(role == "reasoning"),
    )


def _entitled_profile_ids(db: Session, user: dict) -> set[str] | None:
    """Profile ids this caller may see, or ``None`` for "no restriction".

    Resolved server-side from the account's effective package. The billing
    account comes from the authenticated user's row, never from the request --
    the resolver's own docstring makes that a precondition, and honouring it
    here is what stops a client from listing somebody else's roster by naming
    their tenant.

    A client that asks for an agent outside this set gets 404, not 403: a
    forbidden response would confirm the agent exists, which is the existence
    leak the engine list already takes care to avoid.
    """
    billing_account_id = user.get("tenant_id")
    if not billing_account_id:
        return set()
    package = resolve_effective_package(
        db,
        billing_account_id=str(billing_account_id),
        product_id=AGENT_PRODUCT_ID,
    )
    document = package.entitlements
    if document.unlisted_profile_policy == "allow":
        return None
    return set(document.allowed_profile_ids)


def _serialise(profile, *, available: bool) -> PublicAgent:
    role = profile.role.value
    return PublicAgent(
        profile_id=profile.profile_id,
        public_label=profile.public_label,
        display_name=profile.display_name,
        display_version=profile.display_version,
        role=role,
        icon=_ROLE_ICONS.get(role, _DEFAULT_ICON),
        capabilities=_capabilities_for(role),
        availability=(AgentAvailability.AVAILABLE if available else AgentAvailability.UNAVAILABLE),
    )


def _visible_agents(db: Session, user: dict) -> list[PublicAgent]:
    catalogue = LogicalProfileCatalogue.load()
    activation = EngineActivationService()
    entitled = _entitled_profile_ids(db, user)

    out: list[PublicAgent] = []
    for profile in catalogue.snapshot.profiles:
        if profile.state is not ProfileState.ENABLED:
            continue
        if entitled is not None and profile.profile_id not in entitled:
            continue
        binding = profile.current_binding()
        available = bool(binding is not None and activation.is_routable(binding.primary_engine_id))
        out.append(_serialise(profile, available=available))
    return out


@router.get("", response_model=list[PublicAgent])
async def list_agents(user=Depends(get_current_user)) -> list[PublicAgent]:
    """Every agent this caller is entitled to, with live availability."""
    db = SessionLocal()
    try:
        return _visible_agents(db, user)
    finally:
        db.close()


@router.get("/{profile_id}", response_model=PublicAgent)
async def get_agent(profile_id: str, user=Depends(get_current_user)) -> PublicAgent:
    """One agent by public id. 404 when absent, disabled or not entitled."""
    db = SessionLocal()
    try:
        agents = _visible_agents(db, user)
    finally:
        db.close()
    for agent in agents:
        if agent.profile_id == profile_id:
            return agent
    raise HTTPException(status_code=404, detail="agent not found")
