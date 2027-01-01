"""Typed vocabulary for governed usage: states, events, amounts, refusals.

The state machine is the whole design
-------------------------------------
Every amount an account is charged, and every concurrency slot it holds, is a
consequence of exactly one reservation being in exactly one state. Nothing here
is a flag that code sets when it remembers to: a transition is legal or it
raises, and each legal transition appends one immutable ledger event.

That is why the enums below are exhaustive and why :data:`LEGAL_TRANSITIONS`
exists as data rather than as a chain of ``if`` statements. An event type with
no defined transition would be an event nobody can explain after the fact, and
a settlement path with no state to move out of is how usage gets double-charged.

Late settlement
---------------
A reservation whose lease expired has already given its concurrency slot back.
When the work it was covering turns out to have really run, the usage still
happened and must still be recorded — but the reservation must not come back to
life to record it. ``expired -> expired_settled`` is a distinct terminal
transition emitting a distinct event, so late usage is preserved as evidence,
counted against the account's windows, and visibly marked for reconciliation,
while the slot it used to hold stays released.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

# Non-model ledger/profile identity for the exact Code-First route.
CODE_FIRST_ROUTE_ID: Final[str] = "simorgh.code_first"


class UsageContractError(ValueError):
    """A usage value or transition is not valid. Carries no account data."""


class ReservationState(StrEnum):
    """Where one reservation currently is. Terminal unless stated otherwise."""

    #: In flight. THE ONLY state that holds a concurrency slot.
    RESERVED = "reserved"
    #: Work completed and actual usage was recorded. Terminal.
    SETTLED = "settled"
    #: Work did not consume billable usage; allowance returned. Terminal.
    RELEASED = "released"
    #: Lease elapsed with no outcome. Slot reclaimed. Terminal unless late
    #: settlement arrives, which moves it to EXPIRED_SETTLED — never back.
    EXPIRED = "expired"
    #: Late settlement of an already-expired reservation. Terminal.
    EXPIRED_SETTLED = "expired_settled"
    #: Execution errored with no billable usage. Distinct from RELEASED, which
    #: is a deliberate return of unused allowance rather than a failure.
    FAILED = "failed"


class LedgerEventType(StrEnum):
    """One immutable record per transition. Never updated, never deleted."""

    RESERVED = "reserved"
    SETTLED = "settled"
    #: Settlement that arrived after the lease expired. Marked distinctly so it
    #: can never be read as an ordinary settlement.
    SETTLED_LATE = "settled_late"
    RELEASED = "released"
    EXPIRED = "expired"
    FAILED = "failed"
    #: An Owner-authorized correction to an ALREADY-SETTLED amount. Appended as
    #: a signed delta with a reason; the original event is never edited, so the
    #: correction and what it corrected both stay readable.
    ADJUSTED = "adjusted"


#: Every legal transition, as data. ``None`` is "no reservation yet".
#:
#: ADJUSTED deliberately has no state change: a correction to a settled amount
#: must not move a terminal reservation anywhere. It is legal only from the two
#: states in which an amount has actually been settled, so there is nothing to
#: adjust in RESERVED (not yet settled), RELEASED / FAILED (nothing was
#: charged) or EXPIRED (nothing was charged; use late settlement instead).
LEGAL_TRANSITIONS: Final[
    dict[tuple[ReservationState | None, LedgerEventType], ReservationState]
] = {
    (None, LedgerEventType.RESERVED): ReservationState.RESERVED,
    (ReservationState.RESERVED, LedgerEventType.SETTLED): ReservationState.SETTLED,
    (ReservationState.RESERVED, LedgerEventType.RELEASED): ReservationState.RELEASED,
    (ReservationState.RESERVED, LedgerEventType.EXPIRED): ReservationState.EXPIRED,
    (ReservationState.RESERVED, LedgerEventType.FAILED): ReservationState.FAILED,
    # Late settlement: forward to its own terminal state, never back to RESERVED.
    (ReservationState.EXPIRED, LedgerEventType.SETTLED_LATE): ReservationState.EXPIRED_SETTLED,
    # Corrections do not move the reservation.
    (ReservationState.SETTLED, LedgerEventType.ADJUSTED): ReservationState.SETTLED,
    (ReservationState.EXPIRED_SETTLED, LedgerEventType.ADJUSTED): ReservationState.EXPIRED_SETTLED,
}

#: States that hold an account-wide concurrency slot. Exactly one, on purpose:
#: if this set ever grew, an expired or settled reservation would keep occupying
#: capacity it no longer uses, and late settlement could re-acquire a slot.
CONCURRENCY_HOLDING_STATES: Final[frozenset[ReservationState]] = frozenset(
    {ReservationState.RESERVED}
)

#: States whose amounts consume rolling-window allowance. RESERVED counts at its
#: worst-case reservation (an in-flight request has already committed the
#: allowance); the settled states count what actually happened; RELEASED,
#: FAILED and bare EXPIRED consumed nothing and must stop counting.
ALLOWANCE_CONSUMING_STATES: Final[frozenset[ReservationState]] = frozenset(
    {
        ReservationState.RESERVED,
        ReservationState.SETTLED,
        ReservationState.EXPIRED_SETTLED,
    }
)

#: States that consume one request against a per-profile rolling window. A
#: request that failed or was released did not get an answer, so it does not
#: spend the user's per-tier allowance.
REQUEST_CONSUMING_STATES: Final[frozenset[ReservationState]] = frozenset(
    {
        ReservationState.RESERVED,
        ReservationState.SETTLED,
        ReservationState.EXPIRED_SETTLED,
    }
)


def next_state(current: ReservationState | None, event: LedgerEventType) -> ReservationState:
    """The state ``event`` moves ``current`` to, or refuse.

    Fail closed: an undefined transition is a bug or an attack, and either way
    the safe answer is to refuse rather than to guess a plausible state.
    """
    try:
        return LEGAL_TRANSITIONS[(current, event)]
    except KeyError:
        raise IllegalTransitionError(current, event) from None


class UsageRefusalCode(StrEnum):
    """Typed refusal reasons. Stable identifiers for later Admin APIs.

    Public-safe by construction: a code names a limit or an authority problem
    and never a provider, a model, an amount belonging to somebody else, or a
    database detail.
    """

    PROFILE_NOT_ENTITLED = "profile_not_entitled"
    PROFILE_REQUEST_LIMIT = "profile_request_limit"
    #: A caller-supplied identifier is empty or longer than its column. Refused
    #: HERE rather than by the database, because a driver's constraint error
    #: quotes the statement's parameters — so an oversized hostile value ends up
    #: echoed back through an exception message and into every log that catches
    #: it. The refusal below names the field, the limit and the length, and
    #: never the value.
    IDENTIFIER_TOO_LONG = "identifier_too_long"
    COMPUTE_UNIT_LIMIT = "compute_unit_limit"
    COST_HARD_CEILING = "cost_hard_ceiling"
    RETAIL_CREDIT_INSUFFICIENT = "retail_credit_insufficient"
    CONCURRENCY_LIMIT = "concurrency_limit"
    IDEMPOTENCY_CONFLICT = "idempotency_conflict"
    ILLEGAL_TRANSITION = "illegal_transition"
    GOVERNANCE_UNAVAILABLE = "governance_unavailable"
    #: The package does not grant this workload at all. Distinct from
    #: PROFILE_NOT_ENTITLED: the profile may be fine and the workload still not
    #: be sold with this package.
    WORKLOAD_NOT_ENTITLED = "workload_not_entitled"
    #: The value is not a workload this layer governs — an unlisted capability,
    #: or a separate product such as Agent Call.
    WORKLOAD_NOT_GOVERNED_HERE = "workload_not_governed_here"


class UsageRefused(RuntimeError):  # noqa: N818 - reads as its refusal, not an error type
    """A governed operation was refused. Never carries credential material."""

    def __init__(self, code: UsageRefusalCode, detail: str, **context: object) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        #: Safe, structured context for a later RFC 7807 response: limits, used
        #: counts, reset instants. Never another account's data.
        self.context = context


class IllegalTransitionError(UsageRefused):
    """The state machine was asked for a transition that does not exist."""

    def __init__(self, current: ReservationState | None, event: LedgerEventType) -> None:
        super().__init__(
            UsageRefusalCode.ILLEGAL_TRANSITION,
            f"{event.value} is not legal from {current.value if current else 'no reservation'}",
            current_state=current.value if current else None,
            event=event.value,
        )


class Workload(StrEnum):
    """WHAT was executed, as a closed vocabulary. Never inferred from a payload.

    Chat and Agent are governed separately because they consume the account's
    allowance differently and can be entitled differently: a package may grant
    Chat and withhold Agent, give them different rolling windows, different
    compute budgets and different concurrency. A single "operation" string could
    not express that, and a string the caller chooses could not be trusted to.

    Absent from this enum, deliberately: **Agent Call**. It is a separate
    product with its own package and its own billing account scope, and it is
    not part of Free, Pro, Team, Business or Enterprise. Putting it here would
    let an Agent Call execution consume a Chat/Agent package allowance, which is
    exactly the leak the separation exists to prevent. ``assert_governed_here``
    refuses it by name rather than silently failing an enum lookup, so the
    refusal explains itself.

    File and voice are likewise absent: they are recorded capabilities today,
    not governed workloads. They join this enum when a package actually declares
    limits for them, not before — an unlisted value must be refused, never
    treated as unlimited.
    """

    CHAT = "chat"
    AGENT = "agent"


#: Products whose usage must never resolve against a Chat/Agent package. Named
#: so the refusal is explicit; see :class:`Workload`.
SEPARATE_PRODUCT_WORKLOADS: Final[frozenset[str]] = frozenset({"agent_call"})


def parse_workload(value: str) -> Workload:
    """A governed workload, or refuse. Fail closed on anything unlisted."""
    if value in SEPARATE_PRODUCT_WORKLOADS:
        raise UsageRefused(
            UsageRefusalCode.WORKLOAD_NOT_GOVERNED_HERE,
            f"{value!r} belongs to a separate product and cannot consume a package allowance",
            workload=value,
        )
    try:
        return Workload(value)
    except ValueError:
        raise UsageRefused(
            UsageRefusalCode.WORKLOAD_NOT_GOVERNED_HERE,
            f"{value!r} is not a governed workload",
            workload=value,
        ) from None


class UsageSource(StrEnum):
    """Where a usage figure came from. Never inferred, always recorded.

    The distinction is load-bearing for reconciliation: an estimate is the
    system's own conservative guess and may be revised, while a
    provider-reported figure is external evidence and may not be quietly
    replaced by a nicer number.
    """

    PROVIDER_REPORTED = "provider_reported"
    ESTIMATED = "estimated"


@dataclass(frozen=True)
class ProviderUsage:
    """Measured (or conservatively estimated) usage for one operation.

    Cached and uncached input are separate fields, not a ratio applied to a
    total, because they are priced differently and a single "input_tokens"
    number cannot be split back apart afterwards without inventing the split.

    ``source`` travels with the numbers for their whole life. PR 2 does not
    populate this from a live executor — the execution contract carries no
    usage fields today and extending it is Chat-path work — so every figure
    reaching the ledger in this PR is ESTIMATED and says so.
    """

    #: Input the provider served from its own prompt cache (cheaper).
    cached_input_tokens: int = 0
    #: Input the provider processed normally.
    uncached_input_tokens: int = 0
    output_tokens: int = 0
    #: Hidden reasoning tokens, where a provider bills them separately.
    reasoning_tokens: int = 0
    #: Whole-unit modalities, priced per unit rather than per token.
    image_units: int = 0
    audio_units: int = 0
    file_processing_units: int = 0
    tool_calls: int = 0
    agent_steps: int = 0
    source: UsageSource = UsageSource.ESTIMATED

    def __post_init__(self) -> None:
        for field_name in (
            "cached_input_tokens",
            "uncached_input_tokens",
            "output_tokens",
            "reasoning_tokens",
            "image_units",
            "audio_units",
            "file_processing_units",
            "tool_calls",
            "agent_steps",
        ):
            value = getattr(self, field_name)
            # bool is an int subclass; a True here would silently mean 1.
            if not isinstance(value, int) or isinstance(value, bool):
                raise UsageContractError(f"{field_name} must be an int, not {type(value).__name__}")
            if value < 0:
                raise UsageContractError(f"{field_name} must not be negative")
            # Postgres BIGINT ceiling. A value beyond it cannot be stored, and
            # silently wrapping it would understate what somebody owes.
            if value > 9_223_372_036_854_775_807:
                raise UsageContractError(f"{field_name} exceeds the storable range")

    @property
    def total_input_tokens(self) -> int:
        """Derived, never stored — storing it would let the parts disagree."""
        return self.cached_input_tokens + self.uncached_input_tokens

    @property
    def is_empty(self) -> bool:
        return not any(
            (
                self.cached_input_tokens,
                self.uncached_input_tokens,
                self.output_tokens,
                self.reasoning_tokens,
                self.image_units,
                self.audio_units,
                self.file_processing_units,
                self.tool_calls,
                self.agent_steps,
            )
        )


__all__ = [
    "ALLOWANCE_CONSUMING_STATES",
    "CONCURRENCY_HOLDING_STATES",
    "LEGAL_TRANSITIONS",
    "REQUEST_CONSUMING_STATES",
    "SEPARATE_PRODUCT_WORKLOADS",
    "IllegalTransitionError",
    "LedgerEventType",
    "ProviderUsage",
    "ReservationState",
    "UsageContractError",
    "UsageRefusalCode",
    "UsageRefused",
    "UsageSource",
    "Workload",
    "next_state",
    "parse_workload",
]
