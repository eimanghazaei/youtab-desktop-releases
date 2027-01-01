"""``ExecutorProtocol`` + IO shapes for Phase 7.U Layer 1.

A model-agnostic execution contract: callers hand an executor an
:class:`ExecutionRequest` carrying a :class:`~app.cognitive.model_router.models.ModelIdentity`
plus the conversation messages, and receive either a single
:class:`ExecutionResult` (non-streaming) or an async iterator of
:class:`TokenFrame` (streaming).

Cap 2 scope ships **one** concrete executor: :class:`~.ollama.OllamaExecutor`
(local, OpenAI-compatible, streaming via SSE). The registry seam is
designed so future executors slot in without touching this protocol or
the registry public API.

Future executor slots (DOCUMENTATION ONLY — NOT implemented in Cap 2):

* **Gemma 4** (Google DeepMind, April 2026 release; Apache 2.0;
  open-weight). **Runs through the EXISTING** :class:`~.ollama.OllamaExecutor`
  — only a future model_identity registry entry is needed, NOT a new
  executor class. Properties relevant to deployment:

  - **License**: Apache 2.0 → full commercial freedom.
  - **Cost model**: no per-token charge; pure local inference cost.
  - **Privacy posture**: nothing leaves local hardware → safe for
    sensitive data (phishing fixtures, PII review, internal-only
    code review). The cognitive substrate uses this property when
    routing PII-flagged or sovereignty-locked tasks.

* **DeepSeek V4 Flash** — cloud API. Needs a **NEW** executor class
  (DeepSeekExecutor) because it is not Ollama-compatible. Out of Cap 2.

* **OpenAI (gpt-4o, gpt-5)** — cloud API. Needs a **NEW** executor
  class (OpenAIExecutor) with bearer-token auth, rate-limit retry, and
  the canonical /v1/chat/completions wire shape. Out of Cap 2.

The critical distinction: local open-weight models run through the
existing OllamaExecutor by registering a new ``(provider, variant)``
key; cloud APIs need their own executor class. اثبات نه ادعا — this
distinction is recorded in code so future authors do not conflate the
two paths.

OWASP coverage at this layer:

* **A03 Injection / input validation.** Every IO shape is type-strict
  Pydantic; ``temperature`` is bounded [0.0, 2.0]; ``max_tokens`` is
  bounded [1, 32768]; ``messages`` retains a high emergency count cap,
  while the real request projection is token-budgeted before validation.
* **A05 Security Misconfiguration.** Concrete executors MUST source
  endpoint URLs from environment (never hardcoded with credentials
  inline) and MUST NOT echo URLs/headers/keys into error messages.
* **A09 Logging Failures.** Concrete executors MUST NOT log request
  bodies (could contain prompts → PII leak). Error logs include only
  HTTP status + provider name + variant name; never the response body.
* **A08 Software/Data Integrity.** Every wire payload + frame carries
  ``schema_version="1.0"`` per ROADMAP §13 ADD-2 lock.
"""

from __future__ import annotations

import json
from jsonschema import Draft202012Validator, SchemaError
from collections.abc import AsyncIterator, Mapping
from enum import StrEnum
from typing import Literal, NamedTuple, Protocol, runtime_checkable

from app.cognitive.model_router.models import ModelIdentity
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictBool, model_validator

from ..context_budget import budget_messages, recommended_output_tokens
from ..schemas import SCHEMA_VERSION, ChatMessageOut, ReasoningEffort, ToolCall
from ..limits import MAX_MESSAGE_CONTENT_LENGTH

MAX_EXECUTOR_OUTPUT_LENGTH = 200_000

#: Per-counter sanity ceiling for a single call's token usage.
#:
#: No real single call approaches this: the largest published context windows
#: are ~2M tokens and the largest single-response budgets ~128K, so 1e9 leaves a
#: ~500x margin over anything legitimate while rejecting an overflow-sized or
#: abusive counter before it can be believed as a measurement. It is deliberately
#: NOT a product quota (those are per-engine, in the registry) — only a bound on
#: what can be trusted as a real integer token count.
_MAX_TOKEN_COUNT: int = 1_000_000_000

#: Recognized top-level scalar counter keys, across provider dialects. Every one
#: that is PRESENT is validated before any value is trusted (see
#: :func:`_validate_usage_candidate`); ``prompt_tokens``/``input_tokens`` and
#: ``completion_tokens``/``output_tokens`` are aliases for the same quantity.
_SCALAR_COUNTER_KEYS: tuple[str, ...] = (
    "prompt_tokens",
    "input_tokens",
    "completion_tokens",
    "output_tokens",
    "total_tokens",
    "reasoning_tokens",
    "prompt_cache_hit_tokens",
)


class UsageRecordOutcome(StrEnum):
    """Verdict of one :meth:`UsageSnapshot.record_provider_usage` call.

    A typed result rather than a bare bool, so the executor seam can tell an
    honest ABSENCE of usage from a MALFORMED payload from a CONFLICTING
    re-report and surface each without exposing any user data. Truthiness is
    preserved for backwards compatibility (see :meth:`__bool__`).

    * ``ACCEPTED``  — a complete, valid measurement was validated and stored now.
    * ``DUPLICATE`` — identical to the stored measurement; an idempotent no-op.
    * ``ABSENT``    — no usable counters present; the snapshot was left untouched.
    * ``INVALID``   — a present counter was malformed or the total impossible; the
      WHOLE payload was rejected and the snapshot left untouched (never a coerced
      measured-looking zero).
    * ``CONFLICT``  — a DIFFERENT measurement was already stored; the first is
      kept and the contradicting re-report refused rather than silently applied.
    """

    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    ABSENT = "absent"
    INVALID = "invalid"
    CONFLICT = "conflict"

    @property
    def recorded(self) -> bool:
        """Whether the snapshot now holds a provider measurement for this turn."""
        return self in (UsageRecordOutcome.ACCEPTED, UsageRecordOutcome.DUPLICATE)

    def __bool__(self) -> bool:
        # The method used to return a bool meaning "was it usable". Keeping
        # ACCEPTED/DUPLICATE truthy and every non-recording verdict falsy means
        # an existing ``if record_provider_usage(...)`` reads unchanged.
        return self.recorded


class _Invalid:
    """Sentinel: a counter field was PRESENT but is not a real token count."""

    __slots__ = ()


_INVALID = _Invalid()


def _counter(value: object) -> int | None | _Invalid:
    """Classify one raw counter value.

    Returns the integer when it is a real non-negative count within bound;
    ``None`` when the field is absent (JSON ``null`` is treated as absent — a
    common "not provided" encoding); and an :class:`_Invalid` sentinel when the
    field is present but cannot be a token count. ``bool`` is rejected
    explicitly: Python makes it an ``int`` subclass, so ``True``/``False`` would
    otherwise slip through as 1/0.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return _INVALID
    if isinstance(value, int) and 0 <= value <= _MAX_TOKEN_COUNT:
        return value
    return _INVALID


def _nested_counter(usage: Mapping[str, object], outer: str, inner: str) -> int | None | _Invalid:
    """Classify a counter nested one level down (OpenAI ``*_details`` blocks).

    A missing block is absent; a present block that is not itself a mapping is
    malformed (the whole payload will be rejected), mirroring the strictness
    applied to the scalar counters.
    """
    block = usage.get(outer)
    if block is None:
        return None
    if not isinstance(block, Mapping):
        return _INVALID
    return _counter(block.get(inner))


def _as_int(value: int | None) -> int:
    return 0 if value is None else value


class _Candidate(NamedTuple):
    """A fully-validated provider-usage payload, ready to commit atomically.

    ``prompt`` and ``completion`` are ``None`` when the field (and its alias) was
    ABSENT, kept distinct from an explicit ``0`` so the caller never stores a
    fabricated measured-zero for a counter the provider did not report.
    """

    prompt: int | None
    completion: int | None
    reasoning: int
    cached: int
    total: int | None


def _validate_usage_candidate(usage: Mapping[str, object]) -> _Candidate | None:
    """Validate a provider ``usage`` mapping ATOMICALLY.

    Returns a fully-validated :class:`_Candidate`, or ``None`` when ANY present
    recognized counter (scalar or nested) is malformed. The complete payload is
    validated before a single value is trusted, so a valid sibling counter can
    never be applied while an invalid one is quietly coerced to a
    measured-looking zero — the integrity gap this repair closes.
    """
    resolved: dict[str, int] = {}
    for key in _SCALAR_COUNTER_KEYS:
        got = _counter(usage.get(key))
        if isinstance(got, _Invalid):
            return None
        if got is not None:
            resolved[key] = got

    nested_reasoning = _nested_counter(usage, "completion_tokens_details", "reasoning_tokens")
    if isinstance(nested_reasoning, _Invalid):
        return None
    nested_cached = _nested_counter(usage, "prompt_tokens_details", "cached_tokens")
    if isinstance(nested_cached, _Invalid):
        return None

    # Aliases name the SAME quantity, so two present-but-contradictory names are
    # an internally inconsistent payload — reject it rather than silently
    # selecting one value and recording it as a measurement. (Equal aliases are
    # merely redundant and fine.)
    if (
        "prompt_tokens" in resolved
        and "input_tokens" in resolved
        and resolved["prompt_tokens"] != resolved["input_tokens"]
    ):
        return None
    if (
        "completion_tokens" in resolved
        and "output_tokens" in resolved
        and resolved["completion_tokens"] != resolved["output_tokens"]
    ):
        return None

    # Resolve to the canonical field when present, else the alias, else None
    # (ABSENT — the caller distinguishes this from an explicit 0).
    prompt = (
        resolved["prompt_tokens"] if "prompt_tokens" in resolved else resolved.get("input_tokens")
    )
    completion = (
        resolved["completion_tokens"]
        if "completion_tokens" in resolved
        else resolved.get("output_tokens")
    )
    # Reasoning/cache may be reported top-level OR nested in a ``*_details`` block
    # (OpenAI nests reasoning under completion_tokens_details and the cache hit
    # under prompt_tokens_details, with NO top-level field; DeepSeek reports the
    # cache hit top-level only). They name the same quantity, so when BOTH are
    # PRESENT and disagree — including 0 vs a non-zero — the payload is
    # inconsistent and rejected (presence-based, symmetric with the prompt/
    # completion alias rule above). No real provider sends both, so a legitimate
    # single-location report (top-level absent, or nested absent) is unaffected.
    top_reasoning = resolved.get("reasoning_tokens", 0)
    nested_r = _as_int(nested_reasoning)
    if (
        "reasoning_tokens" in resolved
        and nested_reasoning is not None
        and top_reasoning != nested_r
    ):
        return None
    reasoning = top_reasoning or nested_r

    top_cached = resolved.get("prompt_cache_hit_tokens", 0)
    nested_c = _as_int(nested_cached)
    if (
        "prompt_cache_hit_tokens" in resolved
        and nested_cached is not None
        and top_cached != nested_c
    ):
        return None
    cached = top_cached or nested_c
    total = resolved.get("total_tokens")
    return _Candidate(
        prompt=prompt, completion=completion, reasoning=reasoning, cached=cached, total=total
    )


class UsageSnapshot:
    """Token usage for ONE engine call — the object the caller keeps.

    Why this exists — the gap it closes:

    The executor never read the provider's ``usage`` object and never asked for
    one, so nothing in the platform knew what a request cost. Worse, the only
    record of a call was the persisted assistant row, and that row is written
    ONLY on a clean finish (``done=True`` plus non-empty content). Every failed,
    empty, reasoning-starved or client-cancelled turn was billed in full by the
    provider and left no trace at all — which is how a metered engine can run up
    a bill that the database cannot explain.

    So the caller allocates one of these, hands it in on the
    :class:`ExecutionRequest`, and reads it back in a ``finally``. It is
    deliberately MUTABLE and deliberately NOT a Pydantic model: it is not a wire
    shape, it never reaches a user surface, and the executor must be able to
    write into it from inside an ``except`` block on an object the caller
    already holds.

    ``reported`` is the honesty bit. When the provider tells us the real
    numbers it is ``True``; when the call died before the usage chunk arrived,
    the caller may still fill in an estimate and leave it ``False``, so a ledger
    reader can tell a measurement from a guess. Recording nothing at all was the
    behaviour that produced the missing million.

    OWASP A09: counts only. No prompt text, no filenames, no credentials.
    """

    __slots__ = (
        "cached_prompt_tokens",
        "completion_tokens",
        "estimated",
        "prompt_tokens",
        "reasoning_tokens",
        "reported",
    )

    def __init__(self) -> None:
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.reasoning_tokens: int = 0
        self.cached_prompt_tokens: int = 0
        self.reported: bool = False
        self.estimated: bool = False

    @property
    def total_tokens(self) -> int:
        """A derived, internal-only sum of the stored components.

        NOTE — this is NOT the provider's ``total_tokens``. Every supported
        OpenAI-compatible provider defines its total as exactly
        ``prompt + completion``, with reasoning tokens reported INSIDE
        ``completion_tokens`` (see :meth:`record_provider_usage`, which now
        enforces both). This sum adds ``reasoning_tokens`` on top of
        ``completion_tokens``, following the platform's separate-additive
        reasoning model (:class:`~app.usage.contracts.ProviderUsage`, the ledger
        and pricing all treat reasoning as a distinct category), so for a
        reasoning model it OVERSTATES the provider total by the reasoning count.
        It is retained unchanged because it is consumed only by tests, never by
        billing, metrics or the ledger; reconciling the additive internal model
        with the providers' subset reality is a billing-semantics change tracked
        separately from this integrity repair.
        """
        return self.prompt_tokens + self.completion_tokens + self.reasoning_tokens

    def record_provider_usage(self, usage: object) -> UsageRecordOutcome:
        """Absorb a provider ``usage`` object — ATOMICALLY and STRICTLY.

        Canonical contract (the same for every provider on the shared adapter;
        provider dialect differences are absorbed as field ALIASES, never as
        different validity rules):

        * **Field validity.** Every recognized counter that is PRESENT — scalar
          or nested — must be a real non-negative integer within
          :data:`_MAX_TOKEN_COUNT`. ``bool`` is rejected (Python makes it an
          ``int`` subclass). A present-but-malformed counter (negative, float,
          string, boolean, over-bound, or a wrong-typed ``*_details`` block)
          rejects the WHOLE payload: validation is atomic, so a valid sibling is
          never applied while an invalid one is coerced to a measured-looking
          zero. JSON ``null`` for a field is treated as ABSENT, not malformed.
          Two present reports of the SAME counter that disagree are an
          inconsistent payload and rejected (presence-based, including 0 vs a
          non-zero): the field aliases ``prompt_tokens``/``input_tokens`` and
          ``completion_tokens``/``output_tokens``, and a counter given both
          top-level and nested in a ``*_details`` block (reasoning, cache hit).
          Equal reports are merely redundant and fine; a counter present in only
          one location is used as-is.
        * **What must be present.** BOTH prompt and completion must be PRESENT
          (each via its field or alias) for a complete measurement — every
          OpenAI-compatible provider reports both, and storing 0 for an absent
          one would fabricate a measured value the provider never gave. A payload
          missing either, or present-but-zero on both, is
          :attr:`~UsageRecordOutcome.ABSENT` (a no-op), so the caller's estimate
          path records an honest estimate rather than a fabricated measured zero.
          Zero IS a valid value for a *present* counter (e.g. an empty completion
          alongside a real prompt is ACCEPTED with ``completion_tokens == 0``).
        * **Consistency.** Three provider-agnostic invariants, each rejecting the
          payload rather than silently clamping it into a measurement:
          ``total_tokens`` (when present) must EQUAL ``prompt + completion`` —
          every supported OpenAI-compatible provider (OpenAI, DeepSeek, Moonshot)
          defines the total as exactly those two components, with reasoning
          tokens reported INSIDE ``completion_tokens`` (itemized under
          ``completion_tokens_details``) rather than added on top, so a total
          that is either less OR greater is an internally inconsistent payload;
          ``reasoning_tokens`` may not EXCEED ``completion`` (reasoning is a
          subset of the generated completion); and cached prompt tokens may not
          EXCEED ``prompt`` (the cache count is a subset of the prompt total).
          The provider's own ``total_tokens`` is validated for consistency but
          not stored (see the :attr:`total_tokens` property note).
        * **Idempotency / immutability.** Once a measurement is stored
          (``reported``), an identical re-report is
          :attr:`~UsageRecordOutcome.DUPLICATE` (no double count); a DIFFERENT
          one is :attr:`~UsageRecordOutcome.CONFLICT` and the first is KEPT
          (fail-closed) — a later malformed or contradicting chunk can never
          corrupt an accepted measurement. A valid measurement DOES replace a
          prior estimate; :meth:`record_estimate` never overwrites a measurement.

        The snapshot is mutated only on :attr:`~UsageRecordOutcome.ACCEPTED`, and
        only after the complete candidate has passed validation.
        """
        if usage is None:
            return UsageRecordOutcome.ABSENT
        if not isinstance(usage, Mapping):
            # A present usage field that is not even a mapping is malformed, not
            # merely absent — surface it rather than swallow it silently.
            return UsageRecordOutcome.INVALID

        candidate = _validate_usage_candidate(usage)
        if candidate is None:
            return UsageRecordOutcome.INVALID

        if candidate.prompt is None or candidate.completion is None:
            # An incomplete measurement: a real one reports BOTH prompt and
            # completion (every OpenAI-compatible provider does). Storing 0 for
            # the absent one would fabricate a measured value the provider never
            # gave, so leave the snapshot untouched for the honest estimate path.
            return UsageRecordOutcome.ABSENT

        prompt, completion = candidate.prompt, candidate.completion
        if prompt == 0 and completion == 0:
            # Both present but zero: a non-measurement (nothing was processed).
            # Treated as ABSENT rather than a measured 0/0, for the same reason.
            return UsageRecordOutcome.ABSENT

        if candidate.total is not None and candidate.total != prompt + completion:
            # Every supported OpenAI-compatible provider (OpenAI, DeepSeek,
            # Moonshot) defines total_tokens as EXACTLY prompt + completion:
            # reasoning tokens are reported inside completion_tokens (itemized in
            # completion_tokens_details), never added on top, so a legitimate
            # total is always the sum of exactly those two components (verified
            # against each provider's published contract; see the PR). A total
            # that differs — LESS (arithmetically impossible) or GREATER (would
            # imply an additive category no supported provider reports) — is an
            # internally inconsistent payload, not a measurement, and is rejected
            # rather than trusted. A payload with no total is accepted; the total
            # is optional, and only its consistency is enforced when present.
            return UsageRecordOutcome.INVALID

        if candidate.reasoning > completion:
            # Reasoning tokens are a SUBSET of completion tokens — the hidden
            # part of the same generated output — so a reasoning count above
            # completion is internally impossible, and is rejected like an
            # inconsistent total or an over-large cache split rather than coerced
            # into a measurement.
            return UsageRecordOutcome.INVALID

        if candidate.cached > prompt:
            # Cached prompt tokens are a SUBSET of prompt tokens, so a cache count
            # above the prompt total is internally impossible. Silently clamping
            # it (the old min()) would coerce an inconsistent split into a
            # measurement — reject the payload instead, like an impossible total.
            return UsageRecordOutcome.INVALID
        cached = candidate.cached

        if self.reported:
            stored = (
                self.prompt_tokens,
                self.completion_tokens,
                self.reasoning_tokens,
                self.cached_prompt_tokens,
            )
            if stored == (prompt, completion, candidate.reasoning, cached):
                return UsageRecordOutcome.DUPLICATE
            return UsageRecordOutcome.CONFLICT

        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.reasoning_tokens = candidate.reasoning
        self.cached_prompt_tokens = cached
        self.reported = True
        self.estimated = False
        return UsageRecordOutcome.ACCEPTED

    def record_estimate(self, *, prompt_tokens: int, completion_tokens: int) -> None:
        """Fill in a caller-computed estimate. Never overwrites real numbers."""
        if self.reported:
            return
        self.prompt_tokens = max(0, prompt_tokens)
        self.completion_tokens = max(0, completion_tokens)
        self.estimated = True

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return (
            f"UsageSnapshot(prompt={self.prompt_tokens}, "
            f"completion={self.completion_tokens}, "
            f"reasoning={self.reasoning_tokens}, "
            f"cached={self.cached_prompt_tokens}, "
            f"reported={self.reported}, estimated={self.estimated})"
        )


class ToolFunctionDefinition(BaseModel):
    """Function signature offered to the model; it never grants execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(..., min_length=1, max_length=128)
    description: str | None = None
    parameters: dict[str, JsonValue]
    strict: bool | None = None


class ToolDefinition(BaseModel):
    """OpenAI-compatible function definition passed through the executor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["function"] = "function"
    function: ToolFunctionDefinition


class ToolSelectionFunction(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str = Field(min_length=1, max_length=128)


class NamedToolChoice(BaseModel):
    """A client restriction on proposals, never an execution grant."""
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["function"] = "function"
    function: ToolSelectionFunction


ToolChoice = Literal["auto", "none", "required"] | NamedToolChoice


class TextFormat(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["text"]


class JsonObjectFormat(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["json_object"]


class JsonSchemaDefinition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str = Field(min_length=1, max_length=128)
    description: str | None = Field(default=None, max_length=MAX_MESSAGE_CONTENT_LENGTH)
    strict: StrictBool = True
    schema_body: dict[str, JsonValue] = Field(alias="schema")

    @model_validator(mode="after")
    def _validate_offline_schema(self):
        schema = self.schema_body
        if len(json.dumps(schema, allow_nan=False)) > MAX_MESSAGE_CONTENT_LENGTH:
            raise ValueError("response schema exceeds transport limit")
        if schema.get("$schema") not in (None, "https://json-schema.org/draft/2020-12/schema"):
            raise ValueError("response schema requires Draft2020-12")
        pending = [schema]
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                for key in ("$ref", "$dynamicRef"):
                    if key in item and (not isinstance(item[key], str) or not item[key].startswith("#")):
                        raise ValueError("external schema references are unsupported")
                # Traverse subschemas, not example/default/enum data.
                for key in ("$defs", "definitions", "properties", "patternProperties", "dependentSchemas"):
                    if isinstance(item.get(key), dict):
                        pending.extend(item[key].values())
                for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
                    if isinstance(item.get(key), list):
                        pending.extend(item[key])
                for key in ("items", "additionalProperties", "unevaluatedProperties", "propertyNames",
                            "if", "then", "else", "not", "contains", "unevaluatedItems", "contentSchema"):
                    if isinstance(item.get(key), dict):
                        pending.append(item[key])
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise ValueError("invalid response schema") from exc
        return self


class JsonSchemaFormat(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["json_schema"]
    json_schema: JsonSchemaDefinition


ResponseFormat = TextFormat | JsonObjectFormat | JsonSchemaFormat


def validate_tool_choice(tools: list[ToolDefinition], choice: ToolChoice | None) -> None:
    offered = {tool.function.name for tool in tools}
    if len(offered) != len(tools):
        raise ValueError("tool definitions must have unique names")
    if choice == "required" and not tools:
        raise ValueError("required tool_choice needs tools")
    if isinstance(choice, NamedToolChoice) and choice.function.name not in offered:
        raise ValueError("selected tool must be offered")


class ToolCallFunctionDelta(BaseModel):
    """Partial function fields from one provider stream chunk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str | None = Field(default=None, max_length=128)
    arguments: str | None = None


class ToolCallDelta(BaseModel):
    """Indexed proposal fragment; a caller must assemble it before use."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(..., ge=0)
    id: str | None = Field(default=None, max_length=128)
    type: Literal["function"] | None = None
    function: ToolCallFunctionDelta | None = None


class ExecutionRequest(BaseModel):
    """Input to :meth:`ExecutorProtocol.execute` / :meth:`stream`.

    Before the request becomes valid, the complete persisted history is reduced
    by the token-aware Context Budgeter. Persisted history is never changed;
    only the model-visible request projection is.
    """

    # ``arbitrary_types_allowed`` exists solely for :class:`UsageSnapshot`
    # below, which is a plain mutable object on purpose (see its docstring).
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    schema_version: Literal["1.0"] = Field(default=SCHEMA_VERSION)
    model_identity: ModelIdentity
    # 200 is an emergency transport/memory ceiling, not a plan quota.
    # No max_length. It was 200 — the executor-seam twin of the context
    # budgeter's old _EMERGENCY_MESSAGE_CEILING, and lifting only one of the two
    # would have changed nothing. min_length stays: a request with no messages is
    # structurally meaningless, which is a shape rule rather than a ceiling.
    messages: list[ChatMessageOut] = Field(..., min_length=1)
    tools: list[ToolDefinition] = Field(default_factory=list)
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: StrictBool | None = None
    response_format: ResponseFormat | None = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    # No `le`. It was 32768: a round number in a Pydantic field, not a property
    # of any provider. The real output bound is per-engine and belongs to the
    # engine registry; asserting a second, smaller, invented one here meant an
    # Owner who bought a larger model could not use it. `ge=1` stays — asking for
    # zero output tokens is a malformed request, not a small one.
    max_tokens: int = Field(default=2048, ge=1)
    reasoning_effort: ReasoningEffort = Field(default="none")
    #: The tenant's entitled per-request active context, resolved by the caller.
    #: ``None`` means it could not be resolved and the engine's own capacity is
    #: the only bound. It is an INPUT to budgeting, not a ceiling declared here:
    #: this class cannot reach a database, which is why the ladder it replaces
    #: was compiled in the first place.
    active_context_tokens: int | None = Field(default=None, ge=1)
    # Out-parameter, not input. ``frozen=True`` stops the FIELD being rebound;
    # the object it points at is meant to be written into, which is what lets the
    # executor report usage from inside an except block on something the caller
    # still holds after the call has failed. ``exclude=True`` keeps it out of
    # every serialisation, so it cannot reach a wire surface.
    usage: UsageSnapshot | None = Field(default=None, exclude=True, repr=False)

    @model_validator(mode="after")
    def _validate_tool_selection(self):
        validate_tool_choice(self.tools, self.tool_choice)
        return self

    @model_validator(mode="before")
    @classmethod
    def _apply_token_aware_context_budget(cls, raw):
        """Budget every executor request at the final provider-neutral seam."""

        if isinstance(raw, cls) or not isinstance(raw, dict):
            return raw

        data = dict(raw)
        raw_messages = data.get("messages")
        raw_identity = data.get("model_identity")
        if not raw_messages or raw_identity is None:
            return data

        identity = (
            raw_identity
            if isinstance(raw_identity, ModelIdentity)
            else ModelIdentity.model_validate(raw_identity)
        )
        messages = [
            (item if isinstance(item, ChatMessageOut) else ChatMessageOut.model_validate(item))
            for item in raw_messages
        ]
        tools = [
            (item if isinstance(item, ToolDefinition) else ToolDefinition.model_validate(item))
            for item in data.get("tools") or []
        ]

        if "max_tokens" not in data:
            data["max_tokens"] = recommended_output_tokens(messages)

        entitled = data.get("active_context_tokens")
        budgeted = budget_messages(
            model_identity=identity,
            messages=messages,
            reserved_output_tokens=int(data["max_tokens"]),
            reasoning_effort=str(data.get("reasoning_effort", "none")),
            active_context_tokens=int(entitled) if entitled else None,
            tools=[tool.model_dump(exclude_none=True) for tool in tools],
        )
        data["model_identity"] = identity
        data["messages"] = list(budgeted.messages)
        data["tools"] = tools
        return data


class TokenFrame(BaseModel):
    """One streamed token frame from :meth:`ExecutorProtocol.stream`.

    ``done=True`` is the terminal frame; ``delta`` may be empty on the
    terminal frame (some providers send a separate stop event with no
    content payload).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal["1.0"] = Field(default=SCHEMA_VERSION)
    delta: str = Field(default="", max_length=4096)
    tool_call_deltas: list[ToolCallDelta] = Field(default_factory=list)
    done: bool = False
    finish_reason: str | None = Field(default=None, max_length=32)
    # EPHEMERAL progress, never part of the answer. A long agentic turn is silent
    # for minutes, which reads as a hung page, so an executor may report what it
    # is doing right now ("Reading example.com", "Running code"). The SSE writer
    # sends these as their own ``activity`` event and does NOT accumulate them
    # into the persisted assistant message: a live trace belongs on screen while
    # it happens, not in the saved transcript forever. One short line, replaced
    # in place by the client — not a transcript.
    #
    # Additive and optional, so every existing executor and every frame built
    # without it behaves exactly as before.
    activity: str | None = Field(default=None, max_length=160)
    # Files a delegated run produced (id + name + kind + size), delivered as their
    # own ``artifacts`` SSE event. Structured rather than a Markdown link because
    # downloading one needs the caller's bearer token, so a plain link would 401;
    # the client fetches it and hands the user a file.
    #
    # Also excluded from the persisted answer: Layer-1 chat storage is text-only,
    # so the manifest cannot be stored on the message row. The reply text names
    # the files; live download works while the turn's page is open.
    artifacts: dict | None = Field(default=None)
    # A delegated run that outlived the chat turn. The turn has a wall-clock
    # budget; the run has its own, longer one. When the turn's budget runs out
    # first the work is NOT abandoned — this frame hands the client the run's
    # identity so it can keep following it and deliver the result and files when
    # they land. Carries no content of its own, so it is never part of the
    # persisted answer.
    pending_run: dict | None = Field(default=None)


class ExecutionResult(BaseModel):
    """Output of :meth:`ExecutorProtocol.execute` (non-streaming)."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal["1.0"] = Field(default=SCHEMA_VERSION)
    content: str = Field(..., max_length=MAX_EXECUTOR_OUTPUT_LENGTH)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    model_identity: ModelIdentity
    finish_reason: str = Field(..., min_length=1, max_length=32)


class ExecutorRuntimeError(RuntimeError):
    """An executor invocation failed.

    OWASP A09: carries ONLY the HTTP status code (when applicable) +
    provider name. Never carries response body or endpoint URL.
    """

    def __init__(
        self,
        *,
        provider: str,
        variant: str,
        http_status: int | None = None,
        kind: str = "executor_error",
    ) -> None:
        self.provider = provider
        self.variant = variant
        self.http_status = http_status
        self.kind = kind
        msg = f"executor_runtime_error provider={provider} variant={variant} kind={kind}"
        if http_status is not None:
            msg += f" status={http_status}"
        super().__init__(msg)


@runtime_checkable
class ExecutorProtocol(Protocol):
    """Model-agnostic execution contract."""

    async def execute(self, request: ExecutionRequest) -> ExecutionResult:
        """Run the model to completion and return the full result."""
        ...

    def stream(self, request: ExecutionRequest) -> AsyncIterator[TokenFrame]:
        """Stream the model output frame-by-frame."""
        ...


__all__ = [
    "ExecutionRequest",
    "ExecutionResult",
    "ExecutorProtocol",
    "ExecutorRuntimeError",
    "TokenFrame",
    "ToolCallDelta",
    "ToolCallFunctionDelta",
    "ToolDefinition",
    "ToolFunctionDefinition",
    "UsageRecordOutcome",
    "UsageSnapshot",
]
