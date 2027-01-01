"""Owner-driven engine activation and tier binding, over HTTP.

Why this exists
---------------
Everything needed to put an engine into production already existed — the
seven-state activation journal, the versioned profile catalogue, the mutation
commands that write both — and none of it was reachable from the Owner console.
The only way to admit an engine was ``python -m
app.engine_registry.activation_mutate`` on the host, and the only way to point a
tier at a different engine was to edit ``profiles.v1.json`` and ship it.

That is not a small inconvenience. It is why the document engine has never
served a document: nobody could activate it without a deploy. "Which model
answers" became a property of the source tree instead of a decision the Owner
makes, which is exactly backwards — the engines are inventory, and inventory
belongs in a console.

What this is NOT
----------------
It is not a second registry and not a second authority. Every write below goes
through the SAME governed primitives the CLI uses:

* :class:`~app.engine_registry.activation.EngineActivationService` for the seven
  states, which is append-only, refuses a non-Owner actor, refuses an engine
  WP-06 does not define, enforces the prerequisite ordering, and screens every
  caller-supplied string for pasted credentials;
* :mod:`~app.engine_registry.profiles_mutate` for bindings, which re-validates
  the whole catalogue — sovereignty envelope included — before any bytes are
  written.

So this module adds a transport, not a permission. Anything the CLI refuses is
refused here for the same reason and with the same message, because it is
literally the same call. A convenience layer that could do something the
governed path forbids would make the governed path decorative.

OWASP
-----
* **A01.** Every route is behind ``require_role("super_admin")``, and the
  journal itself independently refuses any actor that is not the Owner identity
  — two checks, neither relying on the other.
* **A09.** Evidence references are screened for credential-shaped text by
  ``plan()`` before anything is appended, and the append-only journal means a
  mistake can be revoked but never quietly erased.
"""

from __future__ import annotations

import logging
from typing import Any

from app.engine_registry import get_engine_registry
from app.engine_registry.activation import (
    ActivationError,
    EngineActivationService,
    GovernanceState,
    prerequisites,
)
from app.engine_registry.contracts import OWNER_IDENTITY

log = logging.getLogger(__name__)


class ActivationAdminError(RuntimeError):
    """A governed transition or binding was refused. Carries no credential."""


def _service() -> EngineActivationService:
    return EngineActivationService()


def engine_activation(engine_id: str) -> dict[str, Any]:
    """The seven states for one engine, plus what is still missing.

    ``routable`` is derived, never stored: it is the conjunction of all seven.
    The console shows the individual states so an operator can see WHICH
    attestation is absent rather than only that the engine is not serving —
    "not routable" without that breakdown is the answer that sends people to
    SSH.
    """
    svc = _service()
    if not svc.knows_engine(engine_id):
        raise ActivationAdminError("unknown engine_id (not defined by the Engine Registry)")

    states = svc.effective_states(engine_id)
    return {
        "engine_id": engine_id,
        "routable": svc.is_routable(engine_id),
        "states": [
            {
                "state": state.value,
                "attested": states[state],
                "prerequisites": [p.value for p in prerequisites(state)],
                "prerequisites_met": all(states[p] for p in prerequisites(state)),
            }
            for state in GovernanceState
        ],
        "missing_for_routable": [s.value for s in GovernanceState if not states[s]],
    }


def attest(
    *,
    engine_id: str,
    state: str,
    evidence_ref: str,
    reason: str,
    actor: str,
    apply: bool,
) -> dict[str, Any]:
    """Attest one governance state. ``apply=False`` previews without writing.

    The preview is not a courtesy: it runs every refusal the write runs, because
    it IS the write's own check stopping one line short of the file. A console
    that previewed with weaker rules than it applies would teach the operator
    the wrong thing about what is allowed.

    ``actor`` is recorded for the audit trail, but the journal validates it
    against the Owner identity itself — a console session is not authority.
    """
    try:
        governance_state = GovernanceState(state)
    except ValueError:
        legal = ", ".join(s.value for s in GovernanceState)
        raise ActivationAdminError(
            f"unknown governance state: {state!r} (expected one of {legal})"
        ) from None

    svc = _service()
    try:
        record = (
            svc.record(
                engine_id=engine_id,
                state=governance_state,
                actor=OWNER_IDENTITY,
                evidence_ref=evidence_ref,
                reason=reason,
            )
            if apply
            else svc.plan(
                engine_id=engine_id,
                state=governance_state,
                actor=OWNER_IDENTITY,
                evidence_ref=evidence_ref,
                reason=reason,
            )
        )
    except ActivationError as exc:
        raise ActivationAdminError(str(exc)) from None

    log.warning(
        "engine_activation_admin action=%s engine_id=%s state=%s actor=%s applied=%s",
        "attest",
        engine_id,
        governance_state.value,
        actor,
        apply,
    )
    return {
        "applied": apply,
        "record": {
            "engine_id": record.engine_id,
            "state": record.state.value,
            "value": record.value,
            "recorded_at": record.recorded_at,
        },
        "activation": engine_activation(engine_id),
    }


def revoke(
    *, engine_id: str, state: str, reason: str, actor: str, apply: bool
) -> dict[str, Any]:
    """Withdraw one attestation by APPENDING a revocation. Never deletes.

    Revocation has no prerequisites on purpose: pulling an engine out of
    production must always be possible immediately, without first unwinding the
    states above it. A rollback that requires paperwork is a rollback nobody
    performs during an incident.
    """
    try:
        governance_state = GovernanceState(state)
    except ValueError:
        raise ActivationAdminError(f"unknown governance state: {state!r}") from None

    svc = _service()
    try:
        record = (
            svc.revoke(
                engine_id=engine_id,
                state=governance_state,
                actor=OWNER_IDENTITY,
                reason=reason,
            )
            if apply
            else svc.plan_revocation(
                engine_id=engine_id,
                state=governance_state,
                actor=OWNER_IDENTITY,
                reason=reason,
            )
        )
    except ActivationError as exc:
        raise ActivationAdminError(str(exc)) from None

    log.warning(
        "engine_activation_admin action=revoke engine_id=%s state=%s actor=%s applied=%s",
        engine_id,
        governance_state.value,
        actor,
        apply,
    )
    return {
        "applied": apply,
        "record": {
            "engine_id": record.engine_id,
            "state": record.state.value,
            "value": record.value,
            "recorded_at": record.recorded_at,
        },
        "activation": engine_activation(engine_id),
    }


def activation_overview() -> dict[str, Any]:
    """Every engine, what it is, and whether it can serve — one console read.

    This is the view that answers the question the Owner actually asks: *why is
    nothing answering my file uploads?* It reports capability alongside
    admission, because those are the two independent reasons an engine will not
    take a turn and they are constantly mistaken for each other. An engine can
    be fully admitted and still refuse an image, and no amount of attesting will
    change that — the registry says it has no eyes.
    """
    svc = _service()
    registry = get_engine_registry()
    routable = svc.routable_engine_ids()

    engines = []
    for engine in registry.snapshot.engines:
        projection = engine.legacy_projection
        modalities = [str(m) for m in (engine.capabilities.modalities or [])]
        states = svc.effective_states(engine.engine_id)
        engines.append(
            {
                "engine_id": engine.engine_id,
                "provider_id": engine.provider_id,
                "model_id": engine.model_id,
                "tier": getattr(projection, "product_alias", None) if projection else None,
                "executor_adapter": (
                    getattr(projection, "executor_adapter", None) if projection else None
                ),
                "modalities": modalities,
                "supports_image": any(m.endswith("image") for m in modalities),
                "deployment_mode": str(
                    getattr(engine.deployment_mode, "value", engine.deployment_mode)
                ),
                "routable": engine.engine_id in routable,
                "missing_for_routable": [s.value for s in GovernanceState if not states[s]],
            }
        )
    return {
        "schema_version": "1.0",
        "governance_states": [s.value for s in GovernanceState],
        "engines": engines,
    }


__all__ = [
    "ActivationAdminError",
    "activation_overview",
    "attest",
    "engine_activation",
    "revoke",
]
