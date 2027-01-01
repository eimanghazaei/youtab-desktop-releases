"""Which Engine serves each cognitive purpose — as data the Owner edits.

Why this file exists
--------------------
Production ``GET /health`` reported ``{"provider": "youtab", ...}`` and that
field is ``AI_PROVIDER``. ``app.core.router.get_provider`` read the same
variable through an ``if provider == "..."`` chain and ended in an
unconditional ``return YoutabProvider()`` — an in-process object that returns
``f"Youtab Core processed: {message}"`` and performs no inference at all. Every
caller of that function was therefore served canned text under HTTP 200:
ReAct, Plan-and-Solve, ``/v1/inference/run``, ``/v1/chat``, ``MemoryBus.reflect``
and ``LLMImportanceScorer.score``.

Two separate defects produced that, and both are addressed here:

1. **A name chain instead of a registry.** ``if provider == "ollama"`` is a
   second, private inventory of the fleet. It cannot know whether an engine is
   authorized, evaluated, credentialed or admitted, so it routed on a string.
2. **A default that was a stub.** ``os.getenv("AI_PROVIDER", "youtab")`` turns
   *unconfigured* into *configured to fake it*, and a declared-but-empty
   variable arrives as ``""``, which the chain also swallowed.

So the decision moves out of the environment and into a document the Owner
writes, exactly like :mod:`app.youtab_chat.routing_policy`: persisted,
versioned, atomically written, and re-read on every call so a change takes
effect without a redeploy. The value it holds is a **registry engine id**, not
a provider name — identity still comes from WP-06 and admission still comes
from the append-only activation journal. This file adds no fleet facts and no
authority; it only says *which admitted engine each purpose should ask*.

How it differs from the chat routing policy, deliberately
--------------------------------------------------------
:func:`app.youtab_chat.routing_policy.load_policy` falls back to a working
ladder when its file is unreadable, because a routing policy that can fail
closed into "no engine may answer" would take chat down over a bad edit.

This module does the opposite on a malformed file: it raises. The asymmetry is
the whole lesson of the defect being fixed. Chat has a ladder of real engines
to fall back to; these paths had a *stub*, and falling back to it produced
plausible sentences that nobody could tell from an answer. A 503 that says
"not configured" is recoverable. An invented answer stored in long-term memory,
or returned as an agent's reasoning, is not.

An **absent** file is not an error — it means nothing has been assigned yet, and
the caller then has exactly one remaining compatibility source (the legacy
``AI_PROVIDER`` variable, validated against the registry and the journal by
:mod:`app.core.router`). A **malformed** file is an error, because the Owner
did write something and we must not guess what.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

log = logging.getLogger(__name__)


class CognitivePurpose(StrEnum):
    """The non-chat cognitive paths that used to read ``AI_PROVIDER``.

    One member per production caller of ``get_provider``, so an Owner can point
    agent reasoning at one engine and memory maintenance at another without
    either decision being implied by the other. They were a single global before
    and that is why a stub could serve all four at once.
    """

    AGENT_REASONING = "agent_reasoning"
    """ReAct and Plan-and-Solve — ``/v1/agents/run``."""

    INFERENCE = "inference"
    """The legacy metered chat/inference surface — ``/v1/chat``,
    ``/v1/inference/run``."""

    MEMORY_REFLECTION = "memory_reflection"
    """``MemoryBus.reflect`` — ``/v1/memory/reflect``. Its output is WRITTEN to
    long-term memory, which is why a stub answer here is the most expensive of
    the four: it outlives the request."""

    MEMORY_IMPORTANCE = "memory_importance"
    """``LLMImportanceScorer.score`` — decides what is worth remembering."""

    # ---- ADR-0048 canonical cognitive purposes ----------------------------
    # These are the Superadmin-facing purposes ADR-0048 enumerates. ``inference``
    # above is the fifth; the four legacy members are the existing non-chat
    # runtime callers and are kept because production code resolves them by name.
    # Each purpose resolves to an admitted Engine through a TYPED CAPABILITY
    # lookup (see :mod:`app.core.engine_selection_resolve`); provider identity is
    # a property of the admitted Engine, never a branch a business path takes.

    REASONING = "reasoning"
    """Deliberate step-by-step reasoning. Carries the cognition policy's
    reasoning-effort setting; distinct from ``agent_reasoning`` (the ReAct/
    Plan-and-Solve loop) so an Owner can tune one without moving the other."""

    EMBEDDING = "embedding"
    """Vector embedding. Requires an Engine whose capability manifest declares
    the ``embedding`` modality — a text-only chat Engine is refused for it."""

    RERANKER = "reranker"
    """Cross-encoder reranking. Requires an Engine declaring a ``reranker``
    native extension; a plain generative Engine cannot serve it."""

    MULTIMODAL = "multimodal"
    """Image / audio / video perception. Requires a non-text modality; a
    text-only Engine on this purpose reproduces the "answers as though nothing
    were attached" production failure."""

    VOICE = "voice"
    """Speech in or out. Requires the ``audio`` modality."""

    VERIFICATION = "verification"
    """Independent verification of a claim or a goal's completion — the
    Verifier/Evidence path (ADR-0053/0056). A distinct purpose so an Owner can
    point verification at a different, independently-operated Engine than the
    one that produced the work, which is the whole point of an independent
    check: the verifier must not be the same Engine grading its own output.
    Reasons over text, so it requires the ``text`` modality. Unassigned by
    default and fail-closed — there is no default verification Engine, and
    ADR-0056 keeps the runtime evidence authority refusing until an
    independently-operated one is wired; assigning an Engine here is what a
    future real authority resolves through ``get_provider``."""

    MEMORY_CLAIM_EXTRACTION = "memory_claim_extraction"
    """Optional, untrusted extraction of structured claims from a source Memory
    (ADR-0068). A distinct purpose so an Owner can point extraction at a
    different Engine than reasoning/inference, and so ordinary Memory writes and
    deterministic Recall never trigger it. Reasons over text, so it requires the
    ``text`` modality. Unassigned by default and fail-closed: with no admitted
    Engine ``get_provider`` raises ``EngineNotExecutable`` and the claim worker
    simply leaves the source Memory unextracted — the Engine is never Memory's
    authority, only an advisory proposer whose output is validated and
    authorized before anything becomes a claim."""


#: Registry engine ids look like ``ollama.qwen3_5_9b``. Matched here so a
#: malformed value is refused at load time rather than at dispatch time, and so
#: the failure names a shape rather than echoing arbitrary caller text.
_ENGINE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._:-]{2,127}$")

_PATH_ENV = "ENGINE_SELECTION_POLICY_PATH"
_GOVERNANCE_DIR = Path("/app/var/governance")
_FILE_NAME = "engine_selection.v1.json"


class EngineSelectionError(ValueError):
    """A selection policy was refused, or a purpose has no assigned Engine.

    Carries a shape or a purpose name, never a caller-supplied value: the value
    that reaches this error is by definition unvalidated text and may be
    anything, including a credential pasted into the wrong field.
    """


def _resolve_path() -> Path:
    """Where the policy lives — durable by default, same as the journal.

    Anything under the application package is in the image layer, so a console
    write there is discarded by the next ``up -d --build``. That already
    happened to the activation journal once: every attestation vanished on a
    rebuild and an admitted engine silently became unroutable. This assignment
    is exactly as easy to lose, so it uses the same governance directory and the
    same override convention as
    :mod:`app.youtab_chat.routing_policy`.

    Falls back to the package directory when the governance directory is absent
    or read-only — tests, a bare checkout, a non-container run. Harmless,
    because an absent file means "nothing assigned", which fails closed.
    """
    override = os.environ.get(_PATH_ENV, "").strip()
    if override:
        return Path(override)
    if _GOVERNANCE_DIR.is_dir() and os.access(_GOVERNANCE_DIR, os.W_OK):
        return _GOVERNANCE_DIR / _FILE_NAME
    return Path(__file__).resolve().parent / _FILE_NAME


ENGINE_SELECTION_POLICY_PATH: Path = _resolve_path()


#: An embedding-space identity is a versioned label, not an engine id. Kept
#: lenient (recall compatibility is the Owner's assertion) but non-blank, so a
#: cleared field cannot read as "same space".
_EMBEDDING_SPACE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")


class ReasoningEffort(StrEnum):
    """How hard the reasoning purpose should think — a typed policy field.

    ADR-0048: reasoning settings travel as typed policy fields, so changing them
    is a policy revision rather than a code edit. Modelled as an enum, not a free
    string, so a typo is refused at write time rather than shipped as a silent
    no-op the runtime cannot interpret.
    """

    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PolicyVersion(BaseModel):
    """One immutable entry in the policy's own version history.

    ADR-0048: each change writes a new immutable version with the actor,
    timestamp, and prior-version reference, and the active version is selected
    explicitly rather than mutated in place. These records ACCUMULATE inside the
    single selection document — never a second file, because a switch is pinned
    to write exactly one file (``tests/core/test_engine_switch_preserves_state``).
    A record, once appended, is never rewritten; rollback appends a NEW record
    whose ``snapshot`` equals a prior one and whose ``rolled_back_from`` names it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    version_id: str
    created_at: datetime
    actor: str
    prior_version_ref: str | None = None
    #: Set only on a rollback: the id of the version whose body was restored.
    rolled_back_from: str | None = None
    #: The body fields as of this version (assignments + fallbacks + cognition +
    #: policy_version/revision). A plain JSON snapshot rather than a nested policy
    #: so the version record cannot itself carry a history and recurse.
    snapshot: dict[str, Any] = Field(default_factory=dict)


class EngineSelectionPolicy(BaseModel):
    """Purpose -> registry engine id. One optional assignment per purpose.

    Modelled as named fields rather than a mapping so ``extra="forbid"`` refuses
    an unknown purpose at parse time. A typo'd key in a hand-edited governance
    file would otherwise read as "unassigned" and be indistinguishable from a
    deliberate omission.

    ``None`` means *not assigned*. It does not mean "use a default": there is no
    default engine, and inventing one is the defect this file exists to close.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0.0"
    #: Monotonic, computed by :func:`save_selection_policy`. Two operators
    #: inventing versions in a form field is how you get a collision that reads
    #: as a stale write.
    policy_version: str = "1.0.0"
    revision: int = Field(default=1, ge=1)

    agent_reasoning_engine_id: str | None = None
    inference_engine_id: str | None = None
    memory_reflection_engine_id: str | None = None
    memory_importance_engine_id: str | None = None
    reasoning_engine_id: str | None = None
    embedding_engine_id: str | None = None
    reranker_engine_id: str | None = None
    multimodal_engine_id: str | None = None
    voice_engine_id: str | None = None
    verification_engine_id: str | None = None
    memory_claim_extraction_engine_id: str | None = None

    #: Ordered fallback engine ids per purpose, keyed by purpose value. Position
    #: 0 is tried first; a fallback is APPLIED only when it is itself admitted
    #: (enforced at resolution, not stored here — see
    #: :mod:`app.core.engine_selection_resolve`).
    fallbacks: dict[str, tuple[str, ...]] = Field(default_factory=dict)

    #: Cognition policy — typed, versioned, provider-neutral.
    reasoning_effort: ReasoningEffort | None = None
    #: The embedding-space identity in force. Versioned so a change to it is an
    #: explicit, visible recall-compatibility boundary rather than a silent one.
    embedding_space_id: str | None = None

    #: The id of the version this document is (the head of ``history``). ``None``
    #: only for the unconfigured default. Router ignores it; it exists so
    #: rollback and readback can name the active version explicitly.
    active_version_id: str | None = None
    #: Immutable version history, accumulated in THIS file. Empty for the
    #: unconfigured default and after a hand-written legacy file with no history.
    history: tuple[PolicyVersion, ...] = ()

    @field_validator(
        "agent_reasoning_engine_id",
        "inference_engine_id",
        "memory_reflection_engine_id",
        "memory_importance_engine_id",
        "reasoning_engine_id",
        "embedding_engine_id",
        "reranker_engine_id",
        "multimodal_engine_id",
        "voice_engine_id",
        "verification_engine_id",
        "memory_claim_extraction_engine_id",
        mode="before",
    )
    @classmethod
    def _engine_id_is_well_formed(cls, value: Any) -> Any:
        """A blank assignment is a refusal, never a silent "unassigned".

        Treating ``""`` as unassigned would let a cleared form field fall
        through to the legacy environment variable — a silent substitution of
        one engine for another, which is the class of behaviour that produced
        the stub in the first place. ``null`` is the way to unassign.
        """
        if value is None:
            return None
        if not isinstance(value, str):
            raise EngineSelectionError("an Engine assignment must be a string or null")
        if not value.strip():
            raise EngineSelectionError(
                "an Engine assignment may not be blank — use null to unassign"
            )
        stripped = value.strip()
        if not _ENGINE_ID_PATTERN.match(stripped):
            raise EngineSelectionError(
                "an Engine assignment must be a registry engine id "
                "(lowercase, dot/underscore/dash separated)"
            )
        return stripped

    @field_validator("embedding_space_id", mode="before")
    @classmethod
    def _embedding_space_is_well_formed(cls, value: Any) -> Any:
        """A blank embedding-space id is a refusal, never "the same space"."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise EngineSelectionError("an embedding-space id must be a string or null")
        stripped = value.strip()
        if not stripped:
            raise EngineSelectionError(
                "an embedding-space id may not be blank — use null to clear it"
            )
        if not _EMBEDDING_SPACE_PATTERN.match(stripped):
            raise EngineSelectionError("an embedding-space id has an invalid shape")
        return stripped

    @field_validator("fallbacks", mode="before")
    @classmethod
    def _fallbacks_are_well_formed(cls, value: Any) -> Any:
        """Keys must be real purposes; ids must be well-formed and non-blank.

        Normalises to a dict of tuples with a deterministic key order so two
        revisions diff cleanly. Admission is NOT checked here — a fallback is
        applied only when admitted, and that is a resolution-time fact that would
        take the policy down on a bad registry read if it lived on the load path.
        """
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise EngineSelectionError("fallbacks must be a mapping of purpose to engine ids")
        legal = {p.value for p in CognitivePurpose}
        out: dict[str, tuple[str, ...]] = {}
        for key in sorted(value):
            if key not in legal:
                raise EngineSelectionError("a fallback purpose key is not a known purpose")
            ids = value[key]
            if isinstance(ids, str) or not isinstance(ids, list | tuple):
                raise EngineSelectionError("a fallback must be a list of engine ids")
            cleaned: list[str] = []
            for item in ids:
                if not isinstance(item, str) or not item.strip():
                    raise EngineSelectionError(
                        "a fallback engine id may not be blank — omit it instead"
                    )
                stripped = item.strip()
                if not _ENGINE_ID_PATTERN.match(stripped):
                    raise EngineSelectionError("a fallback engine id has an invalid shape")
                if stripped not in cleaned:
                    cleaned.append(stripped)
            if cleaned:
                out[key] = tuple(cleaned)
        return out

    def engine_id_for(self, purpose: CognitivePurpose) -> str | None:
        """The engine id assigned to ``purpose``, or ``None`` when unassigned."""
        return getattr(self, f"{purpose.value}_engine_id")

    def fallbacks_for(self, purpose: CognitivePurpose) -> tuple[str, ...]:
        """The ordered fallback engine ids for ``purpose``, or an empty tuple."""
        return tuple(self.fallbacks.get(purpose.value, ()))

    def with_assignment(
        self, purpose: CognitivePurpose, engine_id: str | None
    ) -> EngineSelectionPolicy:
        """A copy with one purpose reassigned. Revision is advanced on save.

        Re-validates rather than using ``model_copy(update=...)``, which in
        Pydantic v2 assigns without running field validators. A console write
        path built on ``model_copy`` would accept a blank or malformed engine id
        that direct construction refuses — a validation hole that only opens on
        the path an operator actually uses.
        """
        data = self.model_dump()
        data[f"{purpose.value}_engine_id"] = engine_id
        try:
            return type(self).model_validate(data)
        except EngineSelectionError:
            raise
        except Exception as error:
            raise EngineSelectionError(
                f"the assignment for {purpose.value} violates the policy contract"
            ) from error

    def with_fallback(
        self, purpose: CognitivePurpose, engine_ids: list[str] | tuple[str, ...]
    ) -> EngineSelectionPolicy:
        """A copy with ``purpose``'s ordered fallback list replaced.

        An empty list clears the fallback for that purpose. Re-validates through
        the contract, so a blank or malformed id is refused on the path an
        operator actually uses — the same reason :meth:`with_assignment` does.
        """
        data = self.model_dump()
        table = dict(data.get("fallbacks") or {})
        if engine_ids:
            table[purpose.value] = tuple(engine_ids)
        else:
            table.pop(purpose.value, None)
        data["fallbacks"] = table
        try:
            return type(self).model_validate(data)
        except EngineSelectionError:
            raise
        except Exception as error:
            raise EngineSelectionError(
                f"the fallback list for {purpose.value} violates the policy contract"
            ) from error

    def with_cognition(
        self,
        *,
        reasoning_effort: ReasoningEffort | str | None,
        embedding_space_id: str | None,
    ) -> EngineSelectionPolicy:
        """A copy with the cognition policy (reasoning effort + embedding space).

        Both are set explicitly — passing ``None`` clears the field, which is a
        deliberate revision, not a partial update that leaves a stale value.
        """
        data = self.model_dump()
        data["reasoning_effort"] = reasoning_effort
        data["embedding_space_id"] = embedding_space_id
        try:
            return type(self).model_validate(data)
        except EngineSelectionError:
            raise
        except Exception as error:
            raise EngineSelectionError(
                "the cognition policy violates the policy contract"
            ) from error


#: Names of the assignment-carrying fields — everything an operator sets, plus
#: ``schema_version``. NOT the computed meta (``policy_version``/``revision``) or
#: the version envelope (``active_version_id``/``history``): those are owned by
#: :func:`save_selection_policy`, which is why a caller passing a fresh policy
#: (history defaulted to empty) cannot erase the accumulated history.
BODY_FIELD_NAMES: tuple[str, ...] = (
    "schema_version",
    "agent_reasoning_engine_id",
    "inference_engine_id",
    "memory_reflection_engine_id",
    "memory_importance_engine_id",
    "reasoning_engine_id",
    "embedding_engine_id",
    "reranker_engine_id",
    "multimodal_engine_id",
    "voice_engine_id",
    "verification_engine_id",
    "memory_claim_extraction_engine_id",
    "fallbacks",
    "reasoning_effort",
    "embedding_space_id",
)


#: Nothing assigned. Returned when the file is absent, and it is NOT a working
#: configuration — every purpose resolved against it fails closed.
UNCONFIGURED_POLICY: EngineSelectionPolicy = EngineSelectionPolicy()


def _write_atomically(path: Path, payload: bytes) -> None:
    handle, temp_name = tempfile.mkstemp(
        dir=path.parent, prefix=".engine-selection-", suffix=".tmp"
    )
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


def load_selection_policy(*, path: Path | None = None) -> EngineSelectionPolicy:
    """The assignments in force, re-read on every call.

    Not cached. An Owner who reassigns a purpose expects the next request to use
    the new engine, and a process-lifetime cache would make the console look
    broken for however long it took somebody to restart the container. The read
    is one small file; these paths already touch the registry and the activation
    journal on the same request.

    Raises :class:`EngineSelectionError` when the file exists but cannot be
    parsed or violates the contract. See the module docstring for why this does
    not fall back the way the chat routing policy does.
    """
    target = path or ENGINE_SELECTION_POLICY_PATH
    if not target.exists():
        return UNCONFIGURED_POLICY
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        log.error(
            "engine_selection outcome=policy_unreadable error=%s",
            type(error).__name__,
        )
        raise EngineSelectionError(
            "the Engine selection policy exists but could not be read"
        ) from error
    try:
        return EngineSelectionPolicy.model_validate(raw)
    except Exception as error:
        log.error(
            "engine_selection outcome=policy_invalid error=%s",
            type(error).__name__,
        )
        raise EngineSelectionError(
            "the Engine selection policy exists but violates its contract"
        ) from error


def save_selection_policy(
    policy: EngineSelectionPolicy,
    *,
    path: Path | None = None,
    actor: str = "system",
    rolled_back_from: str | None = None,
) -> EngineSelectionPolicy:
    """Write a new policy version, advancing the revision and the patch version.

    Writes ONE file and nothing else. Reassigning an engine must not touch
    memory, the activation journal, agent records or workflow state — see
    ``tests/core/test_engine_switch_preserves_state.py``, which asserts exactly
    that against a governance directory holding all of them. The version history
    lives INSIDE this document for the same reason: a switch is pinned to write
    exactly one file, so a second journal is not an option.

    Each call appends a new immutable :class:`PolicyVersion` (its own id, the
    ``actor``, a timestamp, and a reference to the version it supersedes) and
    points ``active_version_id`` at it. Prior versions are never rewritten. The
    ``policy`` argument supplies only the assignment body — ``history`` is always
    read from disk, so a caller passing a fresh policy cannot erase it.
    """
    target = path or ENGINE_SELECTION_POLICY_PATH
    try:
        current = load_selection_policy(path=target)
    except EngineSelectionError:
        # A save over an unreadable file is how an operator RECOVERS from one.
        # Refusing here would make a bad edit unfixable from the console.
        current = UNCONFIGURED_POLICY
    major, minor, patch = (int(part) for part in current.policy_version.split("."))
    new_policy_version = f"{major}.{minor}.{patch + 1}"
    new_revision = current.revision + 1

    body = {name: getattr(policy, name) for name in BODY_FIELD_NAMES}
    body_only = type(policy)(**body, policy_version=new_policy_version, revision=new_revision)
    snapshot = body_only.model_dump(mode="json", exclude={"history", "active_version_id"})

    record = PolicyVersion(
        version_id=uuid.uuid4().hex,
        created_at=datetime.now(UTC),
        actor=actor,
        prior_version_ref=current.active_version_id,
        rolled_back_from=rolled_back_from,
        snapshot=snapshot,
    )
    advanced = body_only.model_copy(
        update={
            "active_version_id": record.version_id,
            "history": (*current.history, record),
        }
    )
    document: dict[str, Any] = advanced.model_dump(mode="json")
    target.parent.mkdir(parents=True, exist_ok=True)
    _write_atomically(
        target,
        (json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(),
    )
    return advanced


__all__ = [
    "BODY_FIELD_NAMES",
    "ENGINE_SELECTION_POLICY_PATH",
    "UNCONFIGURED_POLICY",
    "CognitivePurpose",
    "EngineSelectionError",
    "EngineSelectionPolicy",
    "PolicyVersion",
    "ReasoningEffort",
    "load_selection_policy",
    "save_selection_policy",
]
