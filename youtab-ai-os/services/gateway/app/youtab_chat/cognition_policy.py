"""How hard the platform is allowed to think — as data the Owner edits.

Owner mandate §7: a cognitive ceiling that lives in a compiled constant cannot
be changed by the person who owns the product. Until now the visible-reasoning
level was fixed in two places at once::

    # schemas.py
    def _pin_reasoning_effort(cls, value): return "none"   # never rejects
    # endpoint.py
    FORCED_REASONING_EFFORT: ReasoningEffort = "none"      # ignores the payload

Both were justified by cost, and the cost was real: on an OpenAI-compatible
endpoint the hidden reasoning phase draws from the same completion budget as the
answer, so a level above ``"none"`` could spend a premium engine's whole budget
and return nothing. But the remedy compiled a judgement about spend into the
cognition layer, where nobody could see it and nobody could change it. A user
could not ask for more deliberation, and the Owner could not grant it, because
granting it meant a code change, a review, a merge and a deploy.

So the level moves here.

What is a policy decision and what is not
-----------------------------------------
Only the DEFAULT and the SELECTABLE SET live in this file. The four level names
do not: ``ReasoningEffort`` is the provider wire contract, and inventing a fifth
member would not make any engine deliberate harder. Nor does the executor's
budget arithmetic — giving the visible answer room after the hidden phase is a
fact about how the endpoint streams, not an opinion about how hard to think.

Unset means NO artificial ceiling
---------------------------------
:attr:`CognitionPolicy.selectable_reasoning_efforts` defaults to ``None``, and
``None`` is not a number and not a shipped default — it means *this system
asserts no artificial limit here*, so every level the wire contract defines is
selectable. It is deliberately not a large sentinel: substituting a big constant
for "no limit" leaves a ceiling that will one day be hit and be unexplainable.

An operator may still narrow the set — during a cost incident, say. That is
legitimate configuration and the opposite of a compiled ceiling: it is a
deliberate act, at runtime, by an authenticated Superadmin, recorded with a
version bump and an audit line, and reversible in one click.

:attr:`CognitionPolicy.default_reasoning_effort` is NOT a ceiling either. It is
the answer to "the caller expressed no preference", and it ships as ``"none"`` —
byte-identical to the behaviour this module replaces, so a deployment that never
opens the console gets slower or dearer in exactly no way.

Deny-by-default on read
-----------------------
A missing or unreadable file yields :data:`DEFAULT_POLICY`. A cognition policy
that could fail closed into "no reasoning may happen" is worse than one that
ignores a bad edit and says so in the log, which is the same trade
:mod:`app.youtab_chat.routing_policy` makes for the routing ladder.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .schemas import ReasoningEffort

log = logging.getLogger(__name__)

#: Every level the wire contract defines, derived from the Literal rather than
#: retyped, so a member added to the contract is selectable here without a
#: second edit that somebody would forget.
ALL_REASONING_EFFORTS: tuple[ReasoningEffort, ...] = tuple(get_args(ReasoningEffort))


def _resolve_path() -> Path:
    """Where the policy lives — durable by default, same as the routing ladder.

    Anything under the application package is in the image layer, so a console
    write there is discarded by the next ``up -d --build``. That already
    happened once to the engine activation journal: every attestation vanished
    on a rebuild. ``/app/var/governance`` is a named volume in production
    (``docker-compose.production.yml`` mounts ``gateway_governance`` there), so
    it survives.

    Falls back to the package directory when the governance directory is absent
    or read-only — tests, a bare checkout, a non-container run. Harmless,
    because no file means :data:`DEFAULT_POLICY`, which is the shipped
    behaviour.
    """
    override = os.environ.get("COGNITION_POLICY_PATH", "").strip()
    if override:
        return Path(override)
    governance = Path("/app/var/governance")
    if governance.is_dir() and os.access(governance, os.W_OK):
        return governance / "cognition_policy.v1.json"
    return Path(__file__).resolve().parent / "cognition.v1.json"


COGNITION_POLICY_PATH: Path = _resolve_path()


class CognitionPolicyError(ValueError):
    """A proposed policy was refused. Carries level names only, never content."""


class CognitionPolicy(BaseModel):
    """How much deliberation a turn may ask for, and what it gets by default."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0.0"
    #: Monotonic, computed by the writer. Two operators inventing versions in a
    #: form field is how you get a collision that reads as a stale write.
    policy_version: str = "1.0.0"
    revision: int = Field(default=1, ge=1)

    #: What a turn that names no level gets. Not a ceiling — the answer to "the
    #: caller expressed no preference". Ships as ``"none"``, which is what the
    #: platform already did, so nothing changes until somebody chooses.
    default_reasoning_effort: ReasoningEffort = "none"

    #: Which levels a caller may select. ``None`` means every level the wire
    #: contract defines: NO artificial ceiling. A tuple narrows it, and is the
    #: only way a level is ever refused.
    selectable_reasoning_efforts: tuple[ReasoningEffort, ...] | None = None

    @model_validator(mode="after")
    def _the_default_must_be_selectable(self) -> CognitionPolicy:
        """A default nobody may select is a policy that refuses every turn.

        Reachable only through an explicit narrowing, which is exactly when a
        mistake is most likely: an operator restricting the set during a cost
        incident and forgetting that the default still points outside it would
        make every request fall back to a level the same policy forbids.
        """
        if self.selectable_reasoning_efforts is None:
            return self
        if not self.selectable_reasoning_efforts:
            raise CognitionPolicyError(
                "selectable_reasoning_efforts may not be empty — leave it unset to "
                "allow every level, which is the no-artificial-ceiling default"
            )
        if len(set(self.selectable_reasoning_efforts)) != len(self.selectable_reasoning_efforts):
            raise CognitionPolicyError(
                "a reasoning level may appear only once in the selectable set"
            )
        if self.default_reasoning_effort not in self.selectable_reasoning_efforts:
            raise CognitionPolicyError(
                f"default_reasoning_effort {self.default_reasoning_effort!r} is not in the "
                "selectable set, so every turn would fall back to a level this policy refuses"
            )
        return self

    def selectable(self) -> tuple[ReasoningEffort, ...]:
        """The levels a caller may ask for, resolved.

        ``None`` resolves to every level the contract defines. Callers get a
        concrete tuple so no consumer has to re-derive what absence means.
        """
        if self.selectable_reasoning_efforts is None:
            return ALL_REASONING_EFFORTS
        return tuple(self.selectable_reasoning_efforts)

    def resolve_reasoning_effort(self, requested: ReasoningEffort | None) -> ReasoningEffort:
        """The level this turn runs at.

        ``requested is None`` means the caller expressed no preference — not
        that it asked for ``"none"``. The coercion this module replaces
        destroyed that distinction, which is why a client could not tell whether
        its choice had been honoured or discarded.

        A level outside an explicitly narrowed set falls back to the default and
        is logged rather than raising. A 422 would break every already-deployed
        client the moment an operator narrowed the set, and this path is
        unreachable while the set is unset — which is the shipped state.
        """
        if requested is None:
            return self.default_reasoning_effort
        allowed = self.selectable()
        if requested in allowed:
            return requested
        log.warning(
            "cognition_policy outcome=level_not_selectable requested=%r applied=%r version=%s",
            requested,
            self.default_reasoning_effort,
            self.policy_version,
        )
        return self.default_reasoning_effort


DEFAULT_POLICY: CognitionPolicy = CognitionPolicy()


def _write_atomically(path: Path, payload: bytes) -> None:
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".cognition-", suffix=".tmp")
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


def load_policy(*, path: Path | None = None) -> CognitionPolicy:
    """The policy in force, re-read on every call.

    Not cached, for the reason the routing ladder is not cached: an Owner who
    changes a setting expects the NEXT message to honour it, and a
    process-lifetime cache would make the console look broken for however long
    it took somebody to restart the container. The read is one small file on a
    path that already consults the registry and the activation journal.
    """
    target = path or COGNITION_POLICY_PATH
    if not target.exists():
        return DEFAULT_POLICY
    try:
        return CognitionPolicy.model_validate(json.loads(target.read_text(encoding="utf-8")))
    except Exception as error:  # unreadable, malformed, or contract-violating
        # Loud, and then the shipped behaviour. Note what is NOT done here: the
        # fallback is the shipped record whose ceiling field is unset, never a
        # compiled number, so a corrupt file cannot quietly reinstate a ceiling.
        log.error(
            "cognition_policy outcome=unreadable_falling_back_to_default error=%s",
            type(error).__name__,
        )
        return DEFAULT_POLICY


def save_policy(policy: CognitionPolicy, *, path: Path | None = None) -> CognitionPolicy:
    """Write a new policy, advancing the revision and the version."""
    target = path or COGNITION_POLICY_PATH
    current = load_policy(path=target)
    major, minor, patch = (int(part) for part in current.policy_version.split("."))
    advanced = policy.model_copy(
        update={
            "revision": current.revision + 1,
            "policy_version": f"{major}.{minor}.{patch + 1}",
        }
    )
    document: dict[str, Any] = advanced.model_dump(mode="json")
    _write_atomically(
        target,
        (json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(),
    )
    return advanced


__all__ = [
    "ALL_REASONING_EFFORTS",
    "COGNITION_POLICY_PATH",
    "DEFAULT_POLICY",
    "CognitionPolicy",
    "CognitionPolicyError",
    "load_policy",
    "save_policy",
]
