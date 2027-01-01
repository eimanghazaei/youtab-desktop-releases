"""Governed engine activation — the Owner-authorized state-transition path.

Why this is a journal and not a second registry
-----------------------------------------------
``registry.v1.json`` is an immutable, code-only **inventory**. The WP-06
security gate ``test_existing_facts_are_not_silently_authorized_or_activated``
asserts that EVERY provider and engine in that artifact reads
``legacy_unverified`` / ``unverified`` / ``unknown``, forever. That is not an
obstacle to work around: it is the control that stops a file edit from
silently claiming an engine is authorized, credentialed or admitted.

So governed state cannot live in the registry — but it must live somewhere.
This module is that somewhere, and it is deliberately NOT a second registry:

* it stores **no engine identity** — no provider, model, variant, capability
  or executor binding. Every one of those still comes from WP-06, which
  remains the single authoritative source of what an engine *is*.
* it stores only **transitions** — (engine_id, state, value, actor, time,
  evidence_ref) — i.e. what the Owner has attested about an engine WP-06
  already defines. An engine_id absent from WP-06 is rejected outright.
* it is **append-only**. Revocation is a new record, never a deletion, so the
  audit trail cannot be rewritten.

Seven independent states, never one boolean
-------------------------------------------
A single "enable" toggle that implies credentials are installed and
evaluation passed is precisely the collapse this design forbids. Each state
is attested separately, and :func:`is_routable` is a *derived* conjunction of
all seven — never a stored flag. Turning an engine on cannot invent the other
six facts.

OWASP: A01 (Owner-only, server-side validated, deny by default), A09 (records
carry an evidence *reference*, never a credential value — screened on every
caller-supplied field, in :meth:`EngineActivationService.plan`, so a front end
cannot be the only thing enforcing it).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Final

from .contracts import OWNER_IDENTITY
from .registry import get_engine_registry

log = logging.getLogger(__name__)


class GovernanceState(StrEnum):
    """The seven states that must remain independently represented."""

    OWNER_AUTHORIZATION = "owner_authorization"
    CREDENTIAL_INSTALLATION = "credential_installation"
    EVALUATION = "evaluation"
    RUNTIME_ACTIVATION = "runtime_activation"
    ROUTE_ELIGIBILITY = "route_eligibility"
    PRODUCTION_ADMISSION = "production_admission"
    ENABLED = "enabled"


# Ordering: a state may only be attested once its prerequisites are. This is
# what stops "enable" from being usable as a shortcut past evaluation.
_PREREQUISITES: Final[dict[GovernanceState, tuple[GovernanceState, ...]]] = {
    GovernanceState.OWNER_AUTHORIZATION: (),
    GovernanceState.CREDENTIAL_INSTALLATION: (GovernanceState.OWNER_AUTHORIZATION,),
    GovernanceState.EVALUATION: (
        GovernanceState.OWNER_AUTHORIZATION,
        GovernanceState.CREDENTIAL_INSTALLATION,
    ),
    GovernanceState.RUNTIME_ACTIVATION: (
        GovernanceState.CREDENTIAL_INSTALLATION,
        GovernanceState.EVALUATION,
    ),
    GovernanceState.ROUTE_ELIGIBILITY: (GovernanceState.RUNTIME_ACTIVATION,),
    GovernanceState.PRODUCTION_ADMISSION: (
        GovernanceState.EVALUATION,
        GovernanceState.RUNTIME_ACTIVATION,
        GovernanceState.ROUTE_ELIGIBILITY,
    ),
    GovernanceState.ENABLED: (GovernanceState.PRODUCTION_ADMISSION,),
}


def prerequisites(state: GovernanceState) -> tuple[GovernanceState, ...]:
    """The states that must already be attested before ``state`` may be.

    Exposed so a front end can *show* an operator the chain it is standing in
    rather than paraphrase it. A copy of this table anywhere else would be a
    second opinion about the order, which is precisely the thing that must not
    exist.
    """
    return _PREREQUISITES[state]


def states_are_routable(states: Mapping[GovernanceState, bool]) -> bool:
    """The conjunction, written once.

    :meth:`EngineActivationService.is_routable` folds the journal and calls
    this; a front end previewing a transition projects the fold and calls the
    same function. Two implementations of "all seven" is one implementation too
    many — the disagreement would be invisible and would decide who serves
    production traffic.
    """
    return all(states[s] for s in GovernanceState)


# A09. The journal records a *pointer* to evidence; these are the shapes that
# mean somebody pasted the evidence itself. Defined here rather than inline in
# the write path because a reader — an operator printing the journal — needs the
# same rule to know what it must not echo back.
_CREDENTIAL_TOKENS: Final[tuple[str, ...]] = ("api_key=", "bearer ", "secret=")


def embeds_credential(evidence_ref: str) -> bool:
    """True when a reference carries what it should only be pointing at."""
    lowered = evidence_ref.lower()
    return any(token in lowered for token in _CREDENTIAL_TOKENS)


_JOURNAL_ENV: Final[str] = "ENGINE_ACTIVATION_JOURNAL"

# Durable default, OUTSIDE the image tree. The previous default sat next to the
# source under app/core/, i.e. inside the container filesystem, so every
# `docker compose up -d --build` discarded the journal and an engine that had
# passed all seven governance states silently became unroutable again. In
# production this path is a mounted volume (see docker-compose.production.yml).
_DEFAULT_JOURNAL: Final[Path] = Path("/app/var/governance/engine_activation_journal.jsonl")

# Any path under the application package is ephemeral: it lives in the image
# layer, not on a volume. Used to warn loudly rather than lose an audit trail
# quietly.
_IMAGE_TREE: Final[Path] = Path(__file__).resolve().parents[1]


class ActivationError(RuntimeError):
    """A governed transition was refused. Carries no credential material."""


@dataclass(frozen=True)
class TransitionRecord:
    """One attested transition. Immutable; revocation appends a new record."""

    engine_id: str
    state: GovernanceState
    value: bool
    actor: str
    recorded_at: str
    evidence_ref: str
    reason: str = ""

    def to_json(self) -> str:
        d = {
            "engine_id": self.engine_id,
            "state": self.state.value,
            "value": self.value,
            "actor": self.actor,
            "recorded_at": self.recorded_at,
            "evidence_ref": self.evidence_ref,
            "reason": self.reason,
        }
        return json.dumps(d, sort_keys=True)


@dataclass
class EngineActivationService:
    """Owner-authorized, auditable, reversible transitions over WP-06 engines."""

    journal_path: Path = field(
        default_factory=lambda: Path(os.environ.get(_JOURNAL_ENV, _DEFAULT_JOURNAL))
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        """Warn if the journal would live in ephemeral image storage.

        Not fatal: tests and local runs legitimately point at a temp path, and
        refusing to start would turn a durability problem into an outage. But
        losing the audit trail must never be silent, so a production
        misconfiguration is announced on the first use.
        """
        try:
            resolved = self.journal_path.resolve()
            if resolved.is_relative_to(_IMAGE_TREE):
                log.warning(
                    "engine_activation journal_path is inside the image tree and "
                    "will NOT survive a rebuild — set %s to a mounted volume path",
                    _JOURNAL_ENV,
                )
        except (OSError, ValueError):  # pragma: no cover - defensive only
            pass

    def is_durable(self) -> bool:
        """True when the journal lives outside the image tree.

        Exposed so a smoke test can assert durability rather than infer it from
        a path string.
        """
        try:
            return not self.journal_path.resolve().is_relative_to(_IMAGE_TREE)
        except (OSError, ValueError):  # pragma: no cover
            return False

    # ---- reads ---------------------------------------------------------

    def _known_engine_ids(self) -> set[str]:
        """Identity comes from WP-06 only — never from the journal."""
        return {e.engine_id for e in get_engine_registry().snapshot.engines}

    def knows_engine(self, engine_id: str) -> bool:
        """Whether WP-06 defines this engine. The journal cannot add one.

        Public so a read-only front end refuses an unknown id for the same
        reason, and by the same test, that a write does — otherwise ``show``
        would happily print seven denied states for an engine that does not
        exist and read as evidence about it.
        """
        return engine_id in self._known_engine_ids()

    def records(self) -> list[TransitionRecord]:
        if not self.journal_path.exists():
            return []
        out: list[TransitionRecord] = []
        for line in self.journal_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                out.append(
                    TransitionRecord(
                        engine_id=d["engine_id"],
                        state=GovernanceState(d["state"]),
                        value=bool(d["value"]),
                        actor=d["actor"],
                        recorded_at=d["recorded_at"],
                        evidence_ref=d.get("evidence_ref", ""),
                        reason=d.get("reason", ""),
                    )
                )
            except (ValueError, KeyError):
                # A corrupt line must not silently grant state. Skip it; the
                # fold below then treats the state as un-attested (deny).
                continue
        return out

    def effective_states(self, engine_id: str) -> dict[GovernanceState, bool]:
        """Fold the journal into the current attestation for one engine.

        Deny by default: any state never attested (or last revoked) is False.
        """
        states: dict[GovernanceState, bool] = dict.fromkeys(GovernanceState, False)
        for rec in self.records():
            if rec.engine_id == engine_id:
                states[rec.state] = rec.value
        return states

    def is_routable(self, engine_id: str) -> bool:
        """DERIVED, never stored: an engine is routable only when all seven hold."""
        return states_are_routable(self.effective_states(engine_id))

    def routable_engine_ids(self) -> set[str]:
        return {eid for eid in self._known_engine_ids() if self.is_routable(eid)}

    # ---- writes --------------------------------------------------------

    def plan(
        self,
        *,
        engine_id: str,
        state: GovernanceState,
        actor: str,
        evidence_ref: str,
        value: bool = True,
        reason: str = "",
    ) -> TransitionRecord:
        """Run every refusal and return the record a write WOULD append.

        THE authoritative guard. Split out of :meth:`record` so a front end can
        offer a dry run without owning a second copy of the rules — but the
        split runs the other way too: nothing a front end checks may live only
        there. A CLI-side rule is a rule a direct Python caller walks past, and
        ``record`` / ``revoke`` are importable from anywhere in the service.
        Every refusal below therefore holds for the API and the command alike,
        and the preview is the write's own check stopping one line short of the
        file.

        Between them these cover every field of :class:`TransitionRecord`:
        ``recorded_at`` is stamped here, ``state`` and ``value`` are an enum and
        a bool, ``engine_id`` and ``actor`` must equal a WP-06 identity and the
        Owner, and the two free-text fields are screened for credentials.
        """
        # A01: Owner identity must match exactly. Deny by default.
        if actor != OWNER_IDENTITY:
            raise ActivationError("transition refused: actor is not the Owner")
        # The message names no value on purpose. An engine_id reaches this line
        # precisely BECAUSE it is not a WP-06 identity, so it is unvalidated
        # caller text and may be anything — including a credential pasted into
        # the wrong argument. Echoing it back would put that string on a
        # terminal, in a shell history and in anything scraping stderr, which is
        # the one outcome this module exists to prevent.
        if not self.knows_engine(engine_id):
            raise ActivationError("transition refused: unknown engine_id (not defined by WP-06)")
        if not evidence_ref or not evidence_ref.strip():
            raise ActivationError("transition refused: evidence_ref is required")
        # A09: EVERY caller-supplied field that reaches the journal is screened,
        # not only the one with "evidence" in its name. `reason` is written
        # verbatim into an append-only file, so a credential landing there could
        # never be removed — the audit trail would have to be abandoned to
        # redact it. Screened here rather than at the front end because a front
        # end is a convenience and this is a control.
        for field_name, text in (("evidence_ref", evidence_ref), ("reason", reason)):
            if embeds_credential(text):
                raise ActivationError(
                    f"transition refused: {field_name} must not embed a credential"
                )

        if value:
            missing = [
                p.value for p in _PREREQUISITES[state] if not self.effective_states(engine_id)[p]
            ]
            if missing:
                raise ActivationError(
                    f"transition refused: {state.value} requires {', '.join(missing)} first"
                )

        return TransitionRecord(
            engine_id=engine_id,
            state=state,
            value=value,
            actor=actor,
            recorded_at=datetime.now(UTC).isoformat(),
            evidence_ref=evidence_ref,
            reason=reason,
        )

    def plan_revocation(
        self, *, engine_id: str, state: GovernanceState, actor: str, reason: str
    ) -> TransitionRecord:
        """The record :meth:`revoke` would append, without appending it."""
        return self.plan(
            engine_id=engine_id,
            state=state,
            actor=actor,
            evidence_ref=f"revocation/{state.value}",
            value=False,
            reason=reason or "revoked",
        )

    def _append(self, rec: TransitionRecord) -> TransitionRecord:
        """The only writer. Append-only by construction: open(..., "a")."""
        with self._lock:
            self.journal_path.parent.mkdir(parents=True, exist_ok=True)
            with self.journal_path.open("a", encoding="utf-8") as fh:
                fh.write(rec.to_json() + "\n")
        return rec

    def record(
        self,
        *,
        engine_id: str,
        state: GovernanceState,
        actor: str,
        evidence_ref: str,
        value: bool = True,
        reason: str = "",
    ) -> TransitionRecord:
        """Attest one state for one engine. Owner-only, validated, audited."""
        return self._append(
            self.plan(
                engine_id=engine_id,
                state=state,
                actor=actor,
                evidence_ref=evidence_ref,
                value=value,
                reason=reason,
            )
        )

    def revoke(
        self, *, engine_id: str, state: GovernanceState, actor: str, reason: str
    ) -> TransitionRecord:
        """Reverse an attestation by APPENDING a revocation, never deleting.

        Revocation has no prerequisites: withdrawing an attestation must
        always be possible, so an engine can be pulled from production
        immediately without first unwinding later states.
        """
        return self._append(
            self.plan_revocation(engine_id=engine_id, state=state, actor=actor, reason=reason)
        )


__all__ = [
    "ActivationError",
    "EngineActivationService",
    "GovernanceState",
    "TransitionRecord",
    "embeds_credential",
    "prerequisites",
    "states_are_routable",
]
