"""Typed, versioned entitlement documents — what a package allows.

Why a document and not columns on ``plans``
-------------------------------------------
``Plan`` is the commercial identity: what a package is called, what it costs,
which checkout it belongs to. That is a different lifecycle from what a package
*allows*. Prices change for marketing reasons; entitlements change for
governance reasons, and every historical version has to stay readable because a
usage record settled last week was settled under the entitlements in force last
week. Columns cannot express that — a column has one value, the current one.

So entitlements are an immutable versioned document, and the record that holds
one is append-only. Correcting a limit means publishing a new version, never
editing a published one, which is the same shape the Engine Registry and the
activation journal already use for the same reason.

Three rules the types enforce rather than document
--------------------------------------------------
* **Money is integer micro-EUR.** ``0.1 + 0.2 != 0.3`` in binary floating point,
  and a cost ceiling compared with ``>=`` against an accumulated float is a
  ceiling that drifts. EUR 3.00 is ``3_000_000``; there is no float anywhere on
  a billing path.
* **Windows are durations, never calendar days.** Every limit here carries
  ``window_seconds`` and is evaluated against a rolling timestamp span. A
  midnight counter lets an account spend its whole day at 23:59 and again at
  00:01, and makes the limit mean something different in every timezone.
* **Public identifiers only.** A package references logical profile ids
  (``amour.v03``), never a provider, model or engine id. Which engine serves a
  profile is a versioned binding that must be able to change without touching
  commercial policy — and a substrate id on a public entitlement surface is a
  substrate id one serialization away from a user.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Annotated, Any, Final, Literal

from app.usage.contracts import Workload
from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Rolling-window durations used by the approved policy, named so a limit reads
#: as the policy sentence it came from rather than as a magic number.
SIX_HOURS_SECONDS: Final[int] = 6 * 60 * 60
TWELVE_HOURS_SECONDS: Final[int] = 12 * 60 * 60
TWENTY_FOUR_HOURS_SECONDS: Final[int] = 24 * 60 * 60
THIRTY_DAYS_SECONDS: Final[int] = 30 * 24 * 60 * 60

#: One euro in the integer unit every monetary field on this path uses.
MICRO_EUR_PER_EUR: Final[int] = 1_000_000

PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]


class EntitlementContractError(ValueError):
    """An entitlement document is not valid. Carries no account data."""


class _Frozen(BaseModel):
    """Immutable, extra-forbidding base.

    ``extra="forbid"`` is the mass-assignment control: an entitlement document
    arriving from a database row or an admin payload cannot introduce a field
    the code does not know about, so a typo'd or injected key is a refusal
    rather than a silently ignored limit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


class ProfileMetering(StrEnum):
    """Whether a profile's usage draws down the package's commercial budgets.

    ``EXEMPT`` removes a profile from the Compute Unit and provider-cost
    windows and nothing else. It is an accounting statement about supplier
    cost — a locally-hosted engine has no invoice behind it — not a licence to
    skip concurrency, measurement, authentication, tenant isolation or abuse
    control. Exempt usage is still fully recorded; "free" must never be
    allowed to drift into "untracked".
    """

    METERED = "metered"
    EXEMPT = "exempt"


class RollingRequestLimit(_Frozen):
    """At most ``max_requests`` in any rolling ``window_seconds`` span."""

    window_seconds: PositiveInt
    max_requests: NonNegativeInt


class ComputeUnitAllowance(_Frozen):
    """The aggregate budget, in Youtab Compute Units."""

    window_seconds: PositiveInt
    max_units: NonNegativeInt
    # Explicit rather than implied. "No carry-over" is a policy sentence with a
    # real alternative, and a reader should not have to infer it from the
    # absence of code implementing the other behaviour.
    carry_over: bool = False


class ConcurrencyAllowance(_Frozen):
    """Simultaneous in-flight requests per account, across devices and tabs."""

    max_active_requests: PositiveInt


class ProviderCostCeiling(_Frozen):
    """The independent money limit, alongside Compute Units.

    Two thresholds, and they do different jobs. ``target`` is where automatic
    routing may start preferring cheaper eligible tiers. ``hard_ceiling`` is
    where no paid-provider request may start at all. The gap between them
    absorbs settlement lag, price changes, retries and estimation error — it is
    headroom for the accounting, never additional allowance for the account.
    """

    window_seconds: PositiveInt
    target_micro_usd: NonNegativeInt
    hard_ceiling_micro_usd: NonNegativeInt
    #: Normalized provider cost of one Compute Unit, for reservation estimates.
    compute_unit_micro_usd: PositiveInt

    @model_validator(mode="after")
    def _ceiling_is_above_target(self) -> ProviderCostCeiling:
        if self.hard_ceiling_micro_usd < self.target_micro_usd:
            raise EntitlementContractError(
                "hard_ceiling_micro_usd must not be below target_micro_usd"
            )
        return self


class WorkloadAllowance(_Frozen):
    """What a package grants for ONE workload — Chat or Agent, never both.

    A workload allowance is COMPLETE. It carries its own profiles, its own
    rolling windows, its own compute budget, its own concurrency and its own
    cost ceiling, because "Agent inherits Chat's limits unless overridden" is
    the design that lets an Agent run quietly spend a Chat budget. If a package
    grants a workload, it says what that workload may do.

    Absence is the refusal. A workload that is not listed is not granted — not
    granted-with-zero, not granted-and-unlimited. That asymmetry is deliberate:
    every other reading turns a forgotten key into an entitlement.
    """

    #: Profiles this workload may use. Empty with a ``deny`` policy grants none.
    allowed_profile_ids: tuple[str, ...] = ()
    unlisted_profile_policy: Literal["allow", "deny"] = "deny"
    profile_request_limits: dict[str, tuple[RollingRequestLimit, ...]] = Field(default_factory=dict)
    profile_metering: dict[str, ProfileMetering] = Field(default_factory=dict)

    #: The three budgets, per workload. Required: a granted workload with no
    #: declared budget would be an unbounded one.
    compute_units: ComputeUnitAllowance
    concurrency: ConcurrencyAllowance
    provider_cost: ProviderCostCeiling

    #: Named capabilities this workload may use — tool calling, file
    #: attachment, web access. A closed list per package; the resolver treats an
    #: unlisted feature as not permitted.
    features: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _limits_reference_allowed_profiles(self) -> WorkloadAllowance:
        if self.unlisted_profile_policy == "deny":
            declared = set(self.allowed_profile_ids)
            for mapping, label in (
                (self.profile_request_limits, "request limit"),
                (self.profile_metering, "metering rule"),
            ):
                unknown = sorted(set(mapping) - declared)
                if unknown:
                    raise ValueError(
                        f"{label}s reference profiles this workload does not allow: {unknown}"
                    )
        return self

    def allows_profile(self, profile_id: str) -> bool:
        if profile_id in self.allowed_profile_ids:
            return True
        return self.unlisted_profile_policy == "allow"

    def request_limits_for(self, profile_id: str) -> tuple[RollingRequestLimit, ...]:
        return self.profile_request_limits.get(profile_id, ())

    def metering_for(self, profile_id: str) -> ProfileMetering:
        return self.profile_metering.get(profile_id, ProfileMetering.METERED)

    def permits_feature(self, feature: str) -> bool:
        return feature in self.features


class EntitlementDocument(_Frozen):
    """Everything one package version allows.

    Fields for files, agents and vision are present and nullable on purpose.
    They are the capabilities this system is meant to govern next, and reserving
    the shape now is what stops the second capability from being bolted on
    beside this one instead of through it. ``None`` means "no approved policy
    yet", which is different from a zero limit and must stay different.
    """

    #: 1.0 is the shape Free v1 was published under. 1.1 adds
    #: ``profile_metering`` and ``pricing_policy_version``. The canonical
    #: serializer drops the 1.1 keys from a 1.0 document — see
    #: :func:`canonical_document_bytes`.
    schema_version: Literal["1.0", "1.1", "1.2"] = "1.0"

    package_key: str = Field(min_length=1, max_length=32, pattern=r"^[a-z][a-z0-9_]*$")
    public_name: str = Field(min_length=1, max_length=64)

    #: Logical profile ids this package may select. NEVER engine or model ids.
    allowed_profile_ids: tuple[str, ...] = ()

    #: What happens to a public profile this document does not list.
    #:
    #: ``allow`` exists so that introducing per-tier governance cannot silently
    #: revoke a tier for which no Owner limit has been approved. A version that
    #: lists two profiles and denies the rest would remove six tiers from every
    #: Free account the day it shipped — a product change disguised as a
    #: quota change. When the remaining tiers have approved numbers, a later
    #: version flips this to ``deny`` deliberately.
    unlisted_profile_policy: Literal["allow", "deny"] = "deny"

    #: Rolling request limits, keyed by logical profile id. A profile absent
    #: from this map is not rate-limited *by tier* — it remains bounded by the
    #: aggregate CU allowance, the concurrency limit and the cost ceiling.
    profile_request_limits: dict[str, tuple[RollingRequestLimit, ...]] = Field(default_factory=dict)

    #: SCHEMA 1.1. Commercial metering per profile; a profile absent from this
    #: map is METERED. Exempt profiles are excluded from the CU and cost
    #: windows and from nothing else.
    profile_metering: dict[str, ProfileMetering] = Field(default_factory=dict)

    #: SCHEMA 1.1. The exact pricing policy this document's cost arithmetic
    #: assumes. Pricing is a separate authority with its own lifecycle; naming
    #: the version here is what lets a settlement be explained by the rates in
    #: force when it was reserved.
    pricing_policy_version: str | None = None

    compute_units: ComputeUnitAllowance
    concurrency: ConcurrencyAllowance
    provider_cost: ProviderCostCeiling

    #: Per-request active-context entitlement. A CEILING, not a target: the
    #: Context Budgeter still sends the smallest context that answers the turn.
    active_context_tokens: PositiveInt

    #: Reserved for the capabilities this system governs next. None = no policy.
    file_storage_bytes: int | None = None
    indexed_project_tokens: int | None = None
    #: Per-workload grants, schema 1.2. A document that declares this is
    #: governed workload-by-workload and grants NOTHING it does not list. A
    #: document that omits it is a legacy chat-only document: see
    #: :meth:`allowance_for`.
    workloads: dict[str, WorkloadAllowance] | None = None

    #: Superseded by ``workloads[Workload.AGENT]``. Kept so 1.0/1.1 documents
    #: still parse and still serialize to their original bytes; it grants
    #: nothing on its own and no resolver reads it.
    agent_limits: dict[str, Any] | None = None
    vision_limits: dict[str, Any] | None = None

    #: Whether a paid upgrade exists to offer when a limit is reached. Read by
    #: the error contract; never a grant of anything by itself.
    upgrade_available: bool = False

    @model_validator(mode="after")
    def _limits_reference_allowed_profiles(self) -> EntitlementDocument:
        """A limit on a profile the package cannot select is a contradiction.

        Almost always a typo in a profile id, and one that would otherwise
        enforce nothing while looking like governance.
        """
        if self.unlisted_profile_policy == "deny":
            unknown = sorted(set(self.profile_request_limits) - set(self.allowed_profile_ids))
            if unknown:
                raise EntitlementContractError(
                    f"profile_request_limits reference profiles this package does not "
                    f"allow: {', '.join(unknown)}"
                )
        return self

    def allowance_for(self, workload: Workload) -> WorkloadAllowance | None:
        """What this package grants for ``workload``, or ``None`` if nothing.

        Two eras, one rule — an ungranted workload is refused:

        * schema 1.2 declares ``workloads`` explicitly. A workload it does not
          list is not granted.
        * schema 1.0/1.1 predate the distinction. Those documents describe Chat
          and only Chat, so Chat is synthesized from their flat fields and
          Agent is not granted. Reading a legacy document as granting Agent
          would hand every existing account an entitlement nobody sold it.

        The synthesized allowance is computed, never stored, so a legacy
        document's canonical bytes — and therefore its digest — are untouched.
        """
        if self.workloads is not None:
            return self.workloads.get(str(workload))
        if str(workload) != "chat":
            return None
        return WorkloadAllowance(
            allowed_profile_ids=self.allowed_profile_ids,
            unlisted_profile_policy=self.unlisted_profile_policy,
            profile_request_limits=self.profile_request_limits,
            profile_metering=self.profile_metering,
            compute_units=self.compute_units,
            concurrency=self.concurrency,
            provider_cost=self.provider_cost,
        )

    def allows_workload(self, workload: Workload) -> bool:
        return self.allowance_for(workload) is not None

    def granted_workloads(self) -> tuple[str, ...]:
        if self.workloads is not None:
            return tuple(sorted(self.workloads))
        return ("chat",)

    def allows_profile(self, profile_id: str, workload: Workload) -> bool:
        allowance = self.allowance_for(workload)
        return allowance is not None and allowance.allows_profile(profile_id)

    def request_limits_for(
        self, profile_id: str, workload: Workload
    ) -> tuple[RollingRequestLimit, ...]:
        allowance = self.allowance_for(workload)
        return () if allowance is None else allowance.request_limits_for(profile_id)

    def metering_for(self, profile_id: str, workload: Workload) -> ProfileMetering:
        allowance = self.allowance_for(workload)
        if allowance is None:
            return ProfileMetering.METERED
        return allowance.metering_for(profile_id)

    def is_exempt(self, profile_id: str, workload: Workload) -> bool:
        return self.metering_for(profile_id, workload) is ProfileMetering.EXEMPT

    def compute_units_for(self, workload: Workload) -> ComputeUnitAllowance | None:
        allowance = self.allowance_for(workload)
        return None if allowance is None else allowance.compute_units

    def concurrency_for(self, workload: Workload) -> ConcurrencyAllowance | None:
        allowance = self.allowance_for(workload)
        return None if allowance is None else allowance.concurrency

    def provider_cost_for(self, workload: Workload) -> ProviderCostCeiling | None:
        allowance = self.allowance_for(workload)
        return None if allowance is None else allowance.provider_cost

    def permits_feature(self, feature: str, workload: Workload) -> bool:
        allowance = self.allowance_for(workload)
        return allowance is not None and allowance.permits_feature(feature)

    def _legacy_allows_profile(self, profile_id: str) -> bool:
        """Whether this package may select ``profile_id`` at all.

        Entitlement, not availability: a profile may be allowed here and still
        be unselectable right now because its engine is not admitted, or
        because a rolling limit is temporarily exhausted. Those are different
        answers to a user and must stay different in the code.
        """
        if profile_id in self.allowed_profile_ids:
            return True
        return self.unlisted_profile_policy == "allow"

    def _legacy_request_limits_for(self, profile_id: str) -> tuple[RollingRequestLimit, ...]:
        return self.profile_request_limits.get(profile_id, ())

    def _legacy_metering_for(self, profile_id: str) -> ProfileMetering:
        """Metered unless a version explicitly exempts the profile.

        Defaulting to METERED is the fail-closed direction: a profile nobody
        has ruled on consumes budget, rather than silently costing nothing.
        """
        return self.profile_metering.get(profile_id, ProfileMetering.METERED)

    def _legacy_is_exempt(self, profile_id: str) -> bool:
        return self._legacy_metering_for(profile_id) is ProfileMetering.EXEMPT


#: Keys introduced by schema 1.1. A 1.0 document MUST serialize exactly as it
#: did before these existed.
#:
#: This is not tidiness. Free v1 is published in production with digest
#: c231dd4c8a4bab22...; the resolver refuses any row whose stored config no
#: longer recomputes to its stored digest, treating the mismatch as tampering.
#: Adding a field to this model without excluding it here would change v1's
#: bytes, break that digest, and take entitlement resolution down for every
#: account — an outage caused by a purely additive change. A test pins the v1
#: digest literally so this can never regress silently.
_SCHEMA_1_1_ONLY_KEYS: Final[frozenset[str]] = frozenset(
    {"profile_metering", "pricing_policy_version"}
)

#: Keys introduced by schema 1.2. Same rule, one version later — and the reason
#: this is now a TABLE rather than a second constant: the 1.1 exclusion only
#: fired for documents declaring "1.0", so adding a 1.2 key without generalizing
#: would have changed every 1.1 document's bytes while leaving 1.0 correct. The
#: bug would have looked like a passing test suite and a broken Free v2.
_SCHEMA_1_2_ONLY_KEYS: Final[frozenset[str]] = frozenset({"workloads"})

#: Which keys did not exist at each declared version. Serialization strips every
#: key introduced AFTER the version a document was published under.
_KEYS_INTRODUCED_AFTER: Final[dict[str, frozenset[str]]] = {
    "1.0": _SCHEMA_1_1_ONLY_KEYS | _SCHEMA_1_2_ONLY_KEYS,
    "1.1": _SCHEMA_1_2_ONLY_KEYS,
    "1.2": frozenset(),
}


def canonical_document_bytes(document: EntitlementDocument) -> bytes:
    """Deterministic serialization: same document, same bytes, every process.

    The digest computed from this is what makes an "immutable" historical
    version checkable rather than merely promised — a row edited in place stops
    matching its own digest.

    Serialization is pinned to the document's own schema version, so a document
    published under 1.0 keeps producing 1.0 bytes forever.
    """
    payload = document.model_dump(mode="json")
    for key in _KEYS_INTRODUCED_AFTER.get(str(payload.get("schema_version")), frozenset()):
        payload.pop(key, None)
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def document_digest(document: EntitlementDocument) -> str:
    return hashlib.sha256(canonical_document_bytes(document)).hexdigest()


def parse_document(raw: dict[str, Any]) -> EntitlementDocument:
    """Validate a stored document, refusing rather than coercing.

    A row that no longer parses must fail closed at the resolver, not be
    repaired here into something plausible: the repaired version would decide
    what an account may spend.
    """
    try:
        return EntitlementDocument.model_validate(raw)
    except Exception as error:  # pydantic ValidationError and friends
        raise EntitlementContractError(f"entitlement document is not valid: {error}") from error


__all__ = [
    "MICRO_EUR_PER_EUR",
    "SIX_HOURS_SECONDS",
    "THIRTY_DAYS_SECONDS",
    "TWELVE_HOURS_SECONDS",
    "TWENTY_FOUR_HOURS_SECONDS",
    "ComputeUnitAllowance",
    "ConcurrencyAllowance",
    "EntitlementContractError",
    "EntitlementDocument",
    "ProfileMetering",
    "ProviderCostCeiling",
    "RollingRequestLimit",
    "canonical_document_bytes",
    "document_digest",
    "parse_document",
]
