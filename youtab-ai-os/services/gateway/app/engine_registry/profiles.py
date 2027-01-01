"""Logical Youtab profiles and the versioned bindings that attach them to engines.

Why this module exists
----------------------
Today a public product name is a *string on a physical engine row*:
``registry.v1.json`` carries ``legacy_projection.product_alias = "Pirouz v2.0"``
on ``moonshot.kimi_k3``. That works, and it is exactly why it is dangerous —
the product identity is a property of the substrate. Replacing the substrate
therefore means editing the row that owns the name, and the two facts move
together whether or not that was intended. There is no place to say "Pirouz
v2.0 is a Youtab identity that *currently* runs on Kimi", because identity and
engine are the same field.

This module separates the three things that were fused:

1. **Logical identity** — what the product calls itself. Stable, public,
   provider-free. ``Amour v0.3`` exists as an identity before any engine is
   chosen for it, and survives every engine that ever serves it.
2. **Physical inventory** — which engines exist, what they can do, what
   evidence backs them. That stays entirely in the Engine Registry. This
   module adds no engine, no capability, no provider and no evidence: it
   *references* engine ids and fails closed on one it cannot find.
3. **Binding** — a versioned, timestamped, auditable statement that identity X
   currently runs on engine Y, with named alternates and a rollback pointer to
   the version it replaced. Rebinding is a binding-version bump. Nothing about
   the identity changes, so nothing downstream of the identity changes either.

What this module is deliberately NOT
------------------------------------
* **Not a second Brain.** It never classifies a turn, never scores, ranks or
  compares profiles, and never chooses *between* identities. Given a profile
  it was handed, it returns the engine that profile is bound to. Which profile
  a turn should use remains the One Brain's decision, made where it is made
  today (``app.youtab_chat.capability_routing``).
* **Not a second router.** It performs no dispatch and holds no executor. The
  engine id it returns is fed to the *existing* executor registry by the
  *existing* caller.
* **Not a second Engine Registry.** It stores no engine facts. The catalogue
  declares ``physical_inventory_authority = "versioned_engine_registry"`` in
  the artifact itself, and the loader refuses to start if a bound engine id is
  absent from that Registry.
* **Not an admission system.** Admission is the seven-state governed journal in
  :mod:`app.engine_registry.activation`. This module takes the already-computed
  admitted set as an argument and filters by it; it cannot widen it.

Why ``EngineDescriptor.enabled`` is not consulted here
------------------------------------------------------
It would look like the obvious gate and it would be wrong. WP-06 requires every
row in ``registry.v1.json`` to *claim nothing* — ``legacy_unverified`` /
``unverified`` / ``unknown`` / ``enabled: false`` is the CODE_ONLY baseline for
engines that exist in code, and the GLM and Moonshot engines serving production
today all read ``enabled: false`` there. Reading that flag as permission would
make ``Pirouz v2.0`` unresolvable while it is live. The operative enabled state
is ``GovernanceState.ENABLED`` in the activation journal, which is one of the
seven conjuncts behind ``is_routable`` — so gating on the admitted set already
gates on "enabled", through the system that actually owns the fact.

Security posture
----------------
* **A01** — resolution can only narrow: an engine absent from the admitted set
  is unreachable through this path, and there is no argument that bypasses it.
* **A09** — :meth:`LogicalProfileCatalogue.public_profiles` is checked at
  runtime against every provider id, engine id, model id and variant in the
  Registry, so a provider name cannot reach a public surface even if somebody
  types one into the artifact.
* No I/O in the contracts; no credential, endpoint or secret anywhere.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from collections.abc import Set as AbstractSet
from datetime import datetime
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints, model_validator

from .contracts import (
    DeploymentMode,
    EngineDescriptor,
    Identifier,
    ProvenanceRecord,
    RegistryContractError,
    StrictRegistryModel,
    utc_now,
)
from .registry import VersionedEngineRegistry, get_engine_registry

PROFILES_PATH = Path(__file__).with_name("profiles.v1.json")
MAX_PROFILES_BYTES = 1 * 1024 * 1024

#: A policy *reference*, never a policy value. The ``cost:``/``quality:``
#: prefix is enforced so a provider or model name cannot be smuggled into the
#: artifact disguised as a policy pointer.
PolicyReference = Annotated[
    str,
    StringConstraints(
        min_length=8,
        max_length=192,
        pattern=r"^(?:cost|quality):[a-z0-9][a-z0-9._/-]*$",
        strip_whitespace=True,
    ),
]

AuditReference = Annotated[
    str,
    StringConstraints(
        min_length=3,
        max_length=256,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]*$",
        strip_whitespace=True,
    ),
]


class BindingContractError(RegistryContractError):
    """A deterministic logical-profile or binding failure.

    Subclasses :class:`RegistryContractError` so every existing fail-closed
    handler that already catches Registry contract failures catches these too,
    rather than letting a new error class escape as a 500.
    """


class ProfileRole(str, Enum):
    """The capability/task role a logical identity is assigned.

    A vocabulary, not a routing rule: several identities may share a role, and
    nothing here decides which of them a turn gets. The One Brain does that.
    """

    ECONOMY = "economy"
    CONVERSATIONAL = "conversational"
    REASONING = "reasoning"
    VISION = "vision"
    CODING = "coding"
    FAST = "fast"
    GENERAL = "general"


class ProfileState(str, Enum):
    """Whether the *identity* is offered. Distinct from engine admission.

    ``INACTIVE`` is how an identity exists before it has an engine — which is
    the entire point of separating the two. ``Amour v0.3`` is a real, named,
    reserved Youtab identity today and resolves to nothing, because no engine
    has been bound to it yet.
    """

    ENABLED = "enabled"
    INACTIVE = "inactive"


class DeploymentScope(str, Enum):
    """Sovereignty scope a profile's engines must satisfy."""

    LOCAL_ONLY = "local_only"
    CLOUD_PERMITTED = "cloud_permitted"


class SovereigntyConstraint(StrictRegistryModel):
    """Where a profile's engines are allowed to run, and what may leave.

    Checked against the Registry's own ``deployment_mode`` / ``data_egress`` /
    ``regions`` facts, so a binding cannot quietly move a local-only identity
    onto a cloud engine.
    """

    deployment_scope: DeploymentScope
    data_egress_permitted: bool
    permitted_regions: tuple[str, ...] = Field(default=(), max_length=32)

    @model_validator(mode="after")
    def _regions_are_unique(self) -> SovereigntyConstraint:
        if len(self.permitted_regions) != len(set(self.permitted_regions)):
            raise BindingContractError("permitted_regions must not contain duplicates")
        if (
            self.deployment_scope is DeploymentScope.LOCAL_ONLY
            and self.data_egress_permitted
        ):
            raise BindingContractError(
                "a local-only profile must not permit data egress"
            )
        return self


class PolicyReferences(StrictRegistryModel):
    """Pointers to the cost and quality policies that govern this identity."""

    cost_policy_ref: PolicyReference
    quality_policy_ref: PolicyReference

    @model_validator(mode="after")
    def _references_address_their_own_domain(self) -> PolicyReferences:
        if not self.cost_policy_ref.startswith("cost:"):
            raise BindingContractError("cost_policy_ref must be a cost: reference")
        if not self.quality_policy_ref.startswith("quality:"):
            raise BindingContractError("quality_policy_ref must be a quality: reference")
        return self


class EngineBinding(StrictRegistryModel):
    """One versioned statement of which engines currently serve one identity.

    A binding is append-only in practice: replacing an engine adds a new
    version whose ``rollback_to_binding_version`` names the one it supersedes.
    That is what makes a rollback a *lookup* rather than a reconstruction — the
    previous binding is still present, with its own engines and timestamp.
    """

    binding_version: int = Field(ge=1)
    primary_engine_id: Identifier
    alternate_engine_ids: tuple[Identifier, ...] = Field(default=(), max_length=16)
    effective_at: datetime
    rollback_to_binding_version: int | None = Field(default=None, ge=1)
    audit_ref: AuditReference

    @model_validator(mode="after")
    def _engines_are_distinct_and_rollback_points_backwards(self) -> EngineBinding:
        engines = (self.primary_engine_id, *self.alternate_engine_ids)
        if len(engines) != len(set(engines)):
            raise BindingContractError(
                "an engine must not appear twice in one binding"
            )
        if self.rollback_to_binding_version is not None:
            if self.rollback_to_binding_version >= self.binding_version:
                raise BindingContractError(
                    "rollback target must be an earlier binding version"
                )
        elif self.binding_version != 1:
            raise BindingContractError(
                "every binding after the first must name the version it replaces"
            )
        return self

    def engine_ids(self) -> tuple[str, ...]:
        """Candidate engines, primary first, then alternates in declared order.

        Order is data, not preference computed here: the artifact states it and
        this returns it. Ranking would be a selection decision, and selection
        is not this module's to make.
        """
        return (self.primary_engine_id, *self.alternate_engine_ids)


class LogicalProfile(StrictRegistryModel):
    """One stable, provider-free Youtab identity and its binding history."""

    profile_id: Identifier
    display_name: str = Field(min_length=1, max_length=64)
    display_version: str | None = Field(default=None, min_length=1, max_length=32)
    public_label: str = Field(min_length=1, max_length=96)
    role: ProfileRole
    state: ProfileState
    sovereignty: SovereigntyConstraint
    policies: PolicyReferences
    bindings: tuple[EngineBinding, ...] = Field(default=(), max_length=64)
    current_binding_version: int | None = Field(default=None, ge=1)
    provenance: ProvenanceRecord

    @model_validator(mode="after")
    def _identity_and_bindings_are_coherent(self) -> LogicalProfile:
        expected = (
            f"{self.display_name} {self.display_version}"
            if self.display_version is not None
            else self.display_name
        )
        if self.public_label != expected:
            raise BindingContractError(
                f"public_label {self.public_label!r} does not match "
                f"display name/version {expected!r}"
            )
        versions = [binding.binding_version for binding in self.bindings]
        if len(versions) != len(set(versions)):
            raise BindingContractError(
                f"duplicate binding version in profile {self.profile_id}"
            )
        if versions != sorted(versions):
            raise BindingContractError("bindings must be stored in version order")
        for binding in self.bindings:
            target = binding.rollback_to_binding_version
            if target is not None and target not in set(versions):
                raise BindingContractError(
                    f"rollback target {target} is not a binding of {self.profile_id}"
                )
        if self.current_binding_version is None:
            # An identity with no binding is the reserved-but-unbound case, and
            # it must not also claim to be on offer — that would advertise a
            # tier that resolves to nothing.
            if self.state is ProfileState.ENABLED:
                raise BindingContractError(
                    f"enabled profile {self.profile_id} has no current binding"
                )
        elif self.current_binding_version not in set(versions):
            raise BindingContractError(
                f"current binding {self.current_binding_version} is not a "
                f"binding of {self.profile_id}"
            )
        return self

    def current_binding(self) -> EngineBinding | None:
        """The binding in force, or ``None`` for a reserved-but-unbound identity."""

        if self.current_binding_version is None:
            return None
        return next(
            binding
            for binding in self.bindings
            if binding.binding_version == self.current_binding_version
        )

    def binding(self, binding_version: int) -> EngineBinding:
        """One historical binding by version. Fails closed on an unknown one."""

        found = next(
            (b for b in self.bindings if b.binding_version == binding_version),
            None,
        )
        if found is None:
            raise BindingContractError(
                f"unknown binding version {binding_version} for {self.profile_id}"
            )
        return found

    def rollback_binding(self) -> EngineBinding | None:
        """The binding the current one would revert to, if any."""

        current = self.current_binding()
        if current is None or current.rollback_to_binding_version is None:
            return None
        return self.binding(current.rollback_to_binding_version)


class PublicProfileView(StrictRegistryModel):
    """What a client may see. Contains no provider, engine, model or variant.

    Separate type rather than a filtered dict so the absence is structural: a
    field that does not exist cannot be populated by accident, and adding one
    is a visible schema change in review.
    """

    profile_id: Identifier
    display_name: str = Field(min_length=1, max_length=64)
    display_version: str | None = None
    public_label: str = Field(min_length=1, max_length=96)
    role: ProfileRole
    state: ProfileState


class ResolvedBinding(StrictRegistryModel):
    """Internal resolution result. Never serialised to a user-facing surface."""

    profile_id: Identifier
    public_label: str
    binding_version: int
    engine_id: Identifier
    considered_engine_ids: tuple[Identifier, ...] = Field(max_length=17)


class ProfileMutationAction(str, Enum):
    """The three governed things that may happen to a logical identity."""

    REBIND_PROFILE = "rebind_profile"
    ROLLBACK_PROFILE = "rollback_profile"
    SET_PROFILE_STATE = "set_profile_state"


class ProfileMutation(StrictRegistryModel):
    """Authenticated, authorized, audited compare-and-swap binding change.

    Shaped exactly like :class:`~app.engine_registry.contracts.RegistryMutation`
    so the governance story is one story: base-revision compare-and-swap,
    monotonic version, Owner identity, audit reference, no side effects.

    Rebinding and *offering* are separate actions on purpose. Attaching an
    engine to ``Amour v0.3`` should not simultaneously put it in front of
    users; that is a second decision, taken by a second mutation, visible as a
    second line in the audit trail.
    """

    base_revision: int = Field(ge=1)
    next_catalogue_version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    action: ProfileMutationAction
    actor_identity: str = Field(min_length=1, max_length=128)
    authenticated: Literal[True]
    authorized: Literal[True]
    authorization_transition: Literal["GovernanceMutation"]
    audit_ref: AuditReference
    profile_id: Identifier
    primary_engine_id: Identifier | None = None
    alternate_engine_ids: tuple[Identifier, ...] = Field(default=(), max_length=16)
    state: ProfileState | None = None

    @model_validator(mode="after")
    def _one_payload_for_action(self) -> ProfileMutation:
        if self.action is ProfileMutationAction.REBIND_PROFILE:
            if self.primary_engine_id is None or self.state is not None:
                raise BindingContractError(
                    "rebind requires a primary engine and must not set state"
                )
        elif self.action is ProfileMutationAction.SET_PROFILE_STATE:
            if self.state is None or self.primary_engine_id is not None:
                raise BindingContractError(
                    "set-state requires a state and must not carry engines"
                )
            if self.alternate_engine_ids:
                raise BindingContractError("set-state must not carry engines")
        elif self.primary_engine_id is not None or self.state is not None:
            raise BindingContractError(
                "rollback derives its engines from history and takes no payload"
            )
        return self


class LogicalProfileCatalogueSnapshot(StrictRegistryModel):
    """One immutable, canonical revision of the logical profile catalogue."""

    schema_version: Literal["1.0.0"]
    catalogue_version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    revision: int = Field(ge=1)
    generated_at: datetime
    previous_digest: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    one_brain: Literal[True]
    # These three declarations are the machine-checkable form of "we did not
    # build a second Brain, a second router or a second Registry". A test reads
    # them; a reviewer does not have to take it on trust.
    selection_authority: Literal["one_brain"]
    binding_authority: Literal["versioned_engine_bindings"]
    physical_inventory_authority: Literal["versioned_engine_registry"]
    profiles: tuple[LogicalProfile, ...] = Field(max_length=256)

    @model_validator(mode="after")
    def _identities_are_distinct(self) -> LogicalProfileCatalogueSnapshot:
        ids = [profile.profile_id for profile in self.profiles]
        labels = [profile.public_label for profile in self.profiles]
        for label, values in (("profile_id", ids), ("public_label", labels)):
            if len(values) != len(set(values)):
                raise BindingContractError(f"duplicate {label}")
        return self


def canonical_profiles_bytes(snapshot: LogicalProfileCatalogueSnapshot) -> bytes:
    """The deterministic, reviewable catalogue representation.

    Byte-identical to :func:`app.engine_registry.registry.canonical_registry_bytes`
    in method, so the two artifacts stay diffable the same way.
    """

    text = json.dumps(snapshot.model_dump(mode="json"), ensure_ascii=False, indent=2)
    return (text + "\n").encode("utf-8")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise BindingContractError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _read_profiles_object(path: Path) -> dict[str, Any]:
    """Read bounded, regular, UTF-8 JSON without following a symlink.

    Same hardening as the Registry loader, for the same reason: this file is
    read at process start on every gateway, so a symlink swap or a
    memory-exhausting blob is a denial-of-service primitive if it is not
    bounded here.
    """

    if path.is_symlink():
        raise BindingContractError("profile catalogue must not be a symlink")
    try:
        stat = path.stat()
    except OSError as error:
        raise BindingContractError(f"cannot stat profile catalogue: {error}") from error
    if not path.is_file():
        raise BindingContractError("profile catalogue must be a regular file")
    if stat.st_size > MAX_PROFILES_BYTES:
        raise BindingContractError("profile catalogue exceeds maximum size")
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise BindingContractError(f"cannot read profile catalogue: {error}") from error
    if b"\x00" in raw:
        raise BindingContractError("profile catalogue contains NUL bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BindingContractError("profile catalogue is not valid UTF-8") from error
    try:
        value = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, BindingContractError) as error:
        raise BindingContractError(f"invalid profile catalogue JSON: {error}") from error
    if not isinstance(value, dict):
        raise BindingContractError("profile catalogue root must be an object")
    return value


def _engine_satisfies(
    engine: EngineDescriptor, constraint: SovereigntyConstraint
) -> bool:
    """True when one engine is inside a profile's sovereignty envelope.

    Three independent conditions, all of which must hold. Written as an ``and``
    of named booleans rather than a chain of early returns so a future fourth
    condition cannot be added in a position where it is unreachable.
    """

    scope_holds = (
        constraint.deployment_scope is not DeploymentScope.LOCAL_ONLY
        or engine.deployment_mode is DeploymentMode.LOCAL
    )
    egress_holds = constraint.data_egress_permitted or not engine.data_egress
    region_holds = not constraint.permitted_regions or set(engine.regions) <= set(
        constraint.permitted_regions
    )
    return scope_holds and egress_holds and region_holds


class LogicalProfileCatalogue:
    """Immutable catalogue view plus the provider-neutral binding resolver.

    Construction validates every binding against the Engine Registry, so a
    catalogue that references an engine which does not exist, or which violates
    its own profile's sovereignty envelope, cannot be loaded at all. Failing at
    load is the point: an invalid reference discovered at request time is an
    outage, and one discovered at import is a failed deploy.
    """

    def __init__(
        self,
        snapshot: LogicalProfileCatalogueSnapshot,
        *,
        registry: VersionedEngineRegistry | None = None,
    ) -> None:
        self.snapshot = snapshot
        self._registry = registry if registry is not None else get_engine_registry()
        self._profiles = {profile.profile_id: profile for profile in snapshot.profiles}
        self._validate_against_registry()

    # ---- construction --------------------------------------------------

    def _validate_against_registry(self) -> None:
        """The engine serving each identity must exist, and must fit its envelope.

        Also refuses a binding whose engine already carries a *different*
        public alias. Two names for one engine is precisely the drift this
        module exists to end: the legacy ``product_alias`` projection and the
        catalogue would disagree about what the user is looking at.

        Scoped to the CURRENT binding, and that scope is load-bearing
        -----------------------------------------------------------
        This used to check every binding a profile had ever had. Bindings are
        append-only, so that made an engine permanently un-removable the moment
        any tier pointed at it once: decommissioning a vendor was refused
        forever by a row describing what used to serve, and the Registry's
        ``remove_engine`` verb was unreachable in practice for exactly the
        engines anyone would want to remove.

        A superseded binding is history. It records what served last month, and
        last month's engine is allowed to no longer exist — insisting otherwise
        makes the inventory a graveyard rather than an inventory.

        Nothing is weakened, because rollback does not move a pointer backwards:
        it re-applies the target binding's engines as a NEW current binding
        (see :meth:`apply_mutation`), which lands right here and is refused if
        that engine is gone. So a rollback onto a removed engine still fails —
        at the moment somebody attempts it, with a message naming it, instead of
        by making every removal impossible in advance.
        """

        for profile in self.snapshot.profiles:
            binding = profile.current_binding()
            if binding is not None:
                for engine_id in binding.engine_ids():
                    try:
                        engine = self._registry.engine(engine_id)
                    except RegistryContractError as error:
                        raise BindingContractError(
                            f"{profile.profile_id} binding "
                            f"{binding.binding_version} references unknown engine "
                            f"{engine_id}"
                        ) from error
                    if not _engine_satisfies(engine, profile.sovereignty):
                        raise BindingContractError(
                            f"{profile.profile_id} binding "
                            f"{binding.binding_version} engine {engine_id} "
                            "violates the profile sovereignty constraint"
                        )
                    projection = engine.legacy_projection
                    alias = projection.product_alias if projection is not None else None
                    if alias is not None and alias != profile.public_label:
                        raise BindingContractError(
                            f"{profile.profile_id} binds {engine_id}, which the "
                            f"legacy projection already publishes as {alias!r}"
                        )

    @classmethod
    def load(
        cls,
        path: Path = PROFILES_PATH,
        *,
        registry: VersionedEngineRegistry | None = None,
        require_canonical: bool = True,
    ) -> LogicalProfileCatalogue:
        value = _read_profiles_object(path)
        try:
            snapshot = LogicalProfileCatalogueSnapshot.model_validate(value)
        except BindingContractError:
            raise
        except Exception as error:
            raise BindingContractError(
                f"profile catalogue contract validation failed: {error}"
            ) from error
        if require_canonical and path.read_bytes() != canonical_profiles_bytes(snapshot):
            raise BindingContractError("profile catalogue JSON is not canonical")
        return cls(snapshot, registry=registry)

    def digest(self) -> str:
        """Content digest of the canonical form; used to chain revisions."""

        return hashlib.sha256(canonical_profiles_bytes(self.snapshot)).hexdigest()

    # ---- reads ---------------------------------------------------------

    def profile(self, profile_id: str) -> LogicalProfile:
        try:
            return self._profiles[profile_id]
        except KeyError as error:
            raise BindingContractError(f"unknown logical profile: {profile_id}") from error

    def profile_for_label(self, public_label: str) -> LogicalProfile:
        """Look an identity up by the string the product shows.

        The bridge from the existing branded-tier vocabulary to profile ids:
        callers that already hold ``"Pirouz v2.0"`` do not have to learn a new
        identifier to use bindings.
        """

        found = next(
            (p for p in self.snapshot.profiles if p.public_label == public_label),
            None,
        )
        if found is None:
            raise BindingContractError(f"unknown public label: {public_label}")
        return found

    def public_profiles(self) -> tuple[PublicProfileView, ...]:
        """Every identity, in a shape that structurally cannot carry a provider.

        The runtime check below is redundant with :class:`PublicProfileView`
        having no engine fields — deliberately. The type stops a field being
        added; the check stops a provider or model *name* being typed into a
        display string, which the type cannot see.
        """

        views = tuple(
            PublicProfileView(
                profile_id=profile.profile_id,
                display_name=profile.display_name,
                display_version=profile.display_version,
                public_label=profile.public_label,
                role=profile.role,
                state=profile.state,
            )
            for profile in self.snapshot.profiles
        )
        self._reject_physical_identifiers(views)
        return views

    def _reject_physical_identifiers(
        self, views: Iterable[PublicProfileView]
    ) -> None:
        """Fail closed if any public string contains a physical identifier."""

        forbidden: set[str] = set()
        for provider in self._registry.snapshot.providers:
            forbidden.add(provider.provider_id.lower())
        for engine in self._registry.snapshot.engines:
            forbidden.update(
                {
                    engine.engine_id.lower(),
                    engine.model_id.lower(),
                    engine.variant.lower(),
                    engine.family.lower(),
                    engine.provider_id.lower(),
                }
            )
        for view in views:
            haystack = json.dumps(view.model_dump(mode="json"), ensure_ascii=False).lower()
            for token in forbidden:
                if token and token in haystack:
                    raise BindingContractError(
                        f"public profile view for {view.profile_id} leaks the "
                        f"physical identifier {token!r}"
                    )

    def eligible_engine_ids(self, profile_id: str) -> tuple[str, ...]:
        """Engines the current binding names, primary first. Inert.

        Returns ``()`` for a reserved-but-unbound or inactive identity, which
        is the honest answer rather than an error: the identity is real, it
        simply has nothing behind it yet.
        """

        profile = self.profile(profile_id)
        if profile.state is not ProfileState.ENABLED:
            return ()
        binding = profile.current_binding()
        return binding.engine_ids() if binding is not None else ()

    # ---- resolution ----------------------------------------------------

    def resolve(
        self,
        profile_id: str,
        *,
        admitted_engine_ids: AbstractSet[str],
    ) -> ResolvedBinding | None:
        """Logical profile → current binding → one admitted physical engine.

        The whole provider-neutral contract in one function. It takes the
        admitted set rather than computing one, so admission stays exactly
        where it is today and this cannot widen it: intersecting with a set it
        was handed is the only power it has.

        Returns ``None`` — never a fallback to some other identity — when the
        profile is inactive, unbound, or none of its engines are admitted. The
        caller keeps whatever decision it already had, which is what makes this
        safe to introduce on a live path.
        """

        profile = self.profile(profile_id)
        binding = profile.current_binding()
        if profile.state is not ProfileState.ENABLED or binding is None:
            return None

        candidates = binding.engine_ids()
        for engine_id in candidates:
            if engine_id not in admitted_engine_ids:
                continue
            # Re-checked at resolution, not only at load: the Registry can be
            # reloaded in-process, and a sovereignty violation must never
            # become reachable because validation happened earlier.
            engine = self._registry.engine(engine_id)
            if not _engine_satisfies(engine, profile.sovereignty):
                continue
            return ResolvedBinding(
                profile_id=profile.profile_id,
                public_label=profile.public_label,
                binding_version=binding.binding_version,
                engine_id=engine_id,
                considered_engine_ids=candidates,
            )
        return None

    def resolve_engine_id(
        self,
        profile_id: str,
        *,
        admitted_engine_ids: AbstractSet[str] | None = None,
    ) -> str | None:
        """:meth:`resolve`, defaulting the admitted set to the governed journal.

        The journal is imported lazily and inside the call, matching the
        existing pattern in ``capability_routing``: activation imports the
        Registry, so a module-level import here would close a cycle. A journal
        that cannot be read yields ``None`` — an unreadable audit trail must
        deny, not permit.
        """

        if admitted_engine_ids is None:
            from .activation import EngineActivationService

            try:
                admitted_engine_ids = EngineActivationService().routable_engine_ids()
            except Exception:  # pragma: no cover - governance must not break chat
                return None
        resolution = self.resolve(profile_id, admitted_engine_ids=admitted_engine_ids)
        return resolution.engine_id if resolution is not None else None


    # ---- mutation ------------------------------------------------------

    def apply_mutation(
        self,
        mutation: ProfileMutation,
        *,
        clock: Callable[[], datetime] = utc_now,
    ) -> LogicalProfileCatalogue:
        """Return a new catalogue. Performs no write, activation or deployment.

        Every result is re-validated through the full contract stack — the
        profile validator, the catalogue validator, and the Registry
        cross-check in ``__init__``. So a rebind onto an engine that does not
        exist, or that breaks the profile's sovereignty envelope, is refused
        here, before any bytes are written, rather than discovered at the next
        request.
        """

        if mutation.base_revision != self.snapshot.revision:
            raise BindingContractError("stale profile catalogue mutation")
        current_version = tuple(
            int(part) for part in self.snapshot.catalogue_version.split(".")
        )
        next_version = tuple(
            int(part) for part in mutation.next_catalogue_version.split(".")
        )
        if next_version <= current_version:
            raise BindingContractError("catalogue version must increase")

        profile = self.profile(mutation.profile_id)
        data = profile.model_dump(mode="json")

        if mutation.action is ProfileMutationAction.SET_PROFILE_STATE:
            assert mutation.state is not None
            data["state"] = mutation.state.value
        else:
            versions = [b.binding_version for b in profile.bindings]
            new_version = max(versions, default=0) + 1
            if mutation.action is ProfileMutationAction.REBIND_PROFILE:
                assert mutation.primary_engine_id is not None
                primary = mutation.primary_engine_id
                alternates = list(mutation.alternate_engine_ids)
            else:
                current = profile.current_binding()
                if current is None:
                    raise BindingContractError(
                        f"{profile.profile_id} has no binding to roll back"
                    )
                target_version = current.rollback_to_binding_version
                if target_version is None:
                    raise BindingContractError(
                        f"{profile.profile_id} binding {current.binding_version} "
                        "is the first binding and has nothing to roll back to"
                    )
                target = profile.binding(target_version)
                # Rollback re-applies the superseded binding's engines as a NEW
                # version rather than moving a pointer backwards. The history
                # then records that a rollback happened, which a pointer move
                # would erase.
                primary = target.primary_engine_id
                alternates = list(target.alternate_engine_ids)
            data["bindings"].append(
                {
                    "binding_version": new_version,
                    "primary_engine_id": primary,
                    "alternate_engine_ids": alternates,
                    "effective_at": clock().isoformat(),
                    "rollback_to_binding_version": profile.current_binding_version,
                    "audit_ref": mutation.audit_ref,
                }
            )
            data["current_binding_version"] = new_version

        try:
            updated = LogicalProfile.model_validate(data)
        except BindingContractError:
            raise
        except Exception as error:
            raise BindingContractError(f"mutation result is invalid: {error}") from error

        profiles = [p for p in self.snapshot.profiles if p.profile_id != updated.profile_id]
        profiles.append(updated)
        try:
            next_snapshot = LogicalProfileCatalogueSnapshot(
                schema_version=self.snapshot.schema_version,
                catalogue_version=mutation.next_catalogue_version,
                revision=self.snapshot.revision + 1,
                generated_at=clock(),
                previous_digest=self.digest(),
                one_brain=True,
                selection_authority=self.snapshot.selection_authority,
                binding_authority=self.snapshot.binding_authority,
                physical_inventory_authority=self.snapshot.physical_inventory_authority,
                profiles=tuple(sorted(profiles, key=lambda item: item.profile_id)),
            )
        except BindingContractError:
            raise
        except Exception as error:
            raise BindingContractError(f"mutation result is invalid: {error}") from error
        return LogicalProfileCatalogue(next_snapshot, registry=self._registry)


@lru_cache(maxsize=1)
def get_profile_catalogue() -> LogicalProfileCatalogue:
    """Load and validate the committed catalogue once per process."""

    return LogicalProfileCatalogue.load()


def resolve_profile_engine_id(
    profile_id: str,
    *,
    catalogue: LogicalProfileCatalogue | None = None,
    admitted_engine_ids: AbstractSet[str] | None = None,
) -> str | None:
    """Module-level convenience wrapper over the process-wide catalogue."""

    active = catalogue if catalogue is not None else get_profile_catalogue()
    return active.resolve_engine_id(
        profile_id, admitted_engine_ids=admitted_engine_ids
    )


__all__ = [
    "AuditReference",
    "BindingContractError",
    "DeploymentScope",
    "EngineBinding",
    "LogicalProfile",
    "LogicalProfileCatalogue",
    "LogicalProfileCatalogueSnapshot",
    "MAX_PROFILES_BYTES",
    "PROFILES_PATH",
    "PolicyReference",
    "PolicyReferences",
    "ProfileMutation",
    "ProfileMutationAction",
    "ProfileRole",
    "ProfileState",
    "PublicProfileView",
    "ResolvedBinding",
    "SovereigntyConstraint",
    "canonical_profiles_bytes",
    "get_profile_catalogue",
    "resolve_profile_engine_id",
]
