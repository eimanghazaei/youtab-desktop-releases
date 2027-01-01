"""Which request goes to which tier, in what order — as data the Owner edits.

The Owner's question, verbatim: *naghshe model ke chandomin darkhast behesh
bere* — what is this model's role, and which request goes to it? Until now the
answer was a tuple literal in :mod:`app.youtab_chat.capability_routing`::

    TEXT_LADDER = (TIER_ECO, TIER_AMOUR, TIER_ALPHA)

Correct, and unreachable. Changing the order of the ladder — the single most
consequential routing decision the platform makes, the one that decides whether
an ordinary greeting costs nothing or costs money — required a code change, a
review, a merge and a deploy. Meanwhile the console could add an engine, name
it, activate it and bind it to a tier, and still had no way to say *when* that
tier should answer.

So the order moves here.

What is a policy decision and what is not
-----------------------------------------
Only ORDER and ASSIGNMENT live in this file. The classifier does not: whether a
turn is very heavy is a judgement about evidence — message size, a fenced code
block — and exposing thresholds as a form field would invite tuning the one knob
that spends money by trial and error. The Owner says which tier is first,
second and last; the classifier says how hard the turn is; nobody edits both at
once.

Deny-by-default on read
-----------------------
A missing or unreadable file yields :data:`DEFAULT_POLICY`, which is exactly the
tuple the code used to hold. A deployment that never opens the console behaves
byte-for-byte as it did before this module existed, and a corrupted file falls
back to a working ladder rather than taking chat down — a routing policy that
can fail closed into "no engine may answer" is worse than one that ignores a bad
edit and says so in the log.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

log = logging.getLogger(__name__)


def _resolve_path() -> Path:
    """Where the policy lives — durable by default, same as the journal.

    Anything under the application package is in the image layer, so a console
    write there is discarded by the next ``up -d --build``. That already
    happened once to the activation journal: every attestation vanished on a
    rebuild and an admitted engine silently became unroutable. The routing order
    is exactly as easy to lose and exactly as annoying to re-enter, so it uses
    the same governance directory and the same override convention.

    Falls back to the package directory when the governance directory is absent
    or read-only — tests, a bare checkout, a non-container run. Harmless,
    because no file means :data:`DEFAULT_POLICY`, which is the shipped ladder.
    """
    override = os.environ.get("ROUTING_POLICY_PATH", "").strip()
    if override:
        return Path(override)
    governance = Path("/app/var/governance")
    if governance.is_dir() and os.access(governance, os.W_OK):
        return governance / "routing_policy.v1.json"
    return Path(__file__).resolve().parent / "routing.v1.json"


ROUTING_POLICY_PATH: Path = _resolve_path()

#: The shipped ladder, cheapest rung first. Duplicated from
#: ``capability_routing`` deliberately: this module must not import that one
#: (it imports this one), and the strings are product names the Owner owns.
_DEFAULT_TEXT_LADDER: tuple[str, ...] = ("Eco v.01", "Amour v0.3", "Alpha v0.6")
_DEFAULT_IMAGE_TIER = "Homa"
#: Equal to the image tier, deliberately. This was a second, stronger vision
#: tier ("Shahin") until the vendor behind it was decommissioned and no engine
#: published that name any more. A default naming a tier nothing publishes is a
#: default the Owner cannot save back — it would fail the console's own
#: "does an engine publish this?" check — so the shipped value is one that
#: exists. Set them to different tiers again the moment a second vision engine
#: is named, and heavy image turns start taking it.
_DEFAULT_HEAVY_IMAGE_TIER = "Homa"
_DEFAULT_DOCUMENT_TIER = "Pirouz v2.0"


class RoutingPolicyError(ValueError):
    """A proposed policy was refused. Carries branded names only, never engines."""


class RoutingPolicy(BaseModel):
    """The order requests climb, and which tier takes the special turns."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0.0"
    #: Monotonic, computed by the writer. Two operators inventing versions in a
    #: form field is how you get a collision that reads as a stale write.
    policy_version: str = "1.0.0"
    revision: int = Field(default=1, ge=1)

    #: Position 1 answers first. When it cannot serve, position 2, and so on.
    #: This IS the Owner's "which request number goes to which model".
    text_ladder: tuple[str, ...] = Field(default=_DEFAULT_TEXT_LADDER, min_length=1, max_length=8)
    #: A turn carrying a picture. Capability still governs: a tier whose engine
    #: declares no image modality is skipped no matter what this says, because
    #: sight is a fact about the engine and not a policy.
    image_tier: str = Field(default=_DEFAULT_IMAGE_TIER, min_length=1, max_length=64)
    #: The stronger vision tier, used only when an image turn is ALSO heavy.
    #: May equal ``image_tier``; then every image turn takes the same tier.
    heavy_image_tier: str = Field(default=_DEFAULT_HEAVY_IMAGE_TIER, min_length=1, max_length=64)
    #: File work. Deliberately outside the text ladder and outside every other
    #: tier's fallback chain — the Owner's rule is that it reads and writes
    #: files and does not answer chat.
    document_tier: str = Field(default=_DEFAULT_DOCUMENT_TIER, min_length=1, max_length=64)

    @model_validator(mode="after")
    def _the_ladder_is_a_ladder(self) -> RoutingPolicy:
        if len(set(self.text_ladder)) != len(self.text_ladder):
            raise RoutingPolicyError(
                "a tier may appear at only one position in the ladder — a repeat "
                "makes the second occurrence unreachable"
            )
        if self.document_tier in self.text_ladder:
            raise RoutingPolicyError(
                f"{self.document_tier} is the document tier and must stay out of the "
                "text ladder, or ordinary conversation will reach it"
            )
        for name in (*self.text_ladder, self.image_tier, self.heavy_image_tier, self.document_tier):
            if not name.strip():
                raise RoutingPolicyError("a tier name may not be blank")
        return self

    def position_of(self, tier: str) -> int | None:
        """1-based rung, or ``None`` when the tier is not on the text ladder.

        The number the console shows next to each tier, and the direct answer to
        "which request goes to this one".
        """
        try:
            return self.text_ladder.index(tier) + 1
        except ValueError:
            return None

    def fallback_chain(self, wanted: str) -> tuple[str, ...]:
        """Where ``wanted`` may fall when it cannot serve, in order.

        Derived from the ladder rather than stored as a second table, because
        two orderings that must agree are two orderings that will not. The rule
        is one sentence: try the tier that was asked for, then walk the rest of
        the ladder from the cheapest rung, skipping the one already tried.

        A tier that is not on the ladder — image and document tiers — falls only
        to itself. Nothing may spill from a special turn into the text ladder:
        an image turn that fell to a text tier is the original blind-engine bug,
        and a document turn that fell into chat is the premium engine answering
        a question about a file.
        """
        if wanted not in self.text_ladder:
            if wanted == self.image_tier and self.heavy_image_tier != self.image_tier:
                return (wanted, self.heavy_image_tier)
            if wanted == self.heavy_image_tier and self.image_tier != self.heavy_image_tier:
                return (wanted, self.image_tier)
            return (wanted,)
        return (wanted, *(tier for tier in self.text_ladder if tier != wanted))


DEFAULT_POLICY: RoutingPolicy = RoutingPolicy()


def _write_atomically(path: Path, payload: bytes) -> None:
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".routing-", suffix=".tmp")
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


def load_policy(*, path: Path | None = None) -> RoutingPolicy:
    """The policy in force, re-read on every call.

    Not cached. An Owner who reorders the ladder expects the next message to
    follow the new order, and a process-lifetime cache would make the console
    look broken for however long it took somebody to restart the container.
    The read is one small file; routing already touches the registry and the
    activation journal on the same path.
    """
    target = path or ROUTING_POLICY_PATH
    if not target.exists():
        return DEFAULT_POLICY
    try:
        return RoutingPolicy.model_validate(json.loads(target.read_text(encoding="utf-8")))
    except Exception as error:  # unreadable, malformed, or contract-violating
        # Deny-by-default would mean no engine may answer, which is a worse
        # outcome than an ignored edit. Loud, and then the shipped ladder.
        log.error(
            "routing_policy outcome=unreadable_falling_back_to_default error=%s",
            type(error).__name__,
        )
        return DEFAULT_POLICY


def save_policy(policy: RoutingPolicy, *, path: Path | None = None) -> RoutingPolicy:
    """Write a new policy, advancing the revision and the version."""
    target = path or ROUTING_POLICY_PATH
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
    "DEFAULT_POLICY",
    "ROUTING_POLICY_PATH",
    "RoutingPolicy",
    "RoutingPolicyError",
    "load_policy",
    "save_policy",
]
