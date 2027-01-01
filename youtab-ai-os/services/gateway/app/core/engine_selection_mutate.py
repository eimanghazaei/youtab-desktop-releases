"""Command-line front end for the Owner's Engine selection policy.

The fourth of the family. :mod:`app.engine_registry.mutate` governs the
Registry, :mod:`app.engine_registry.profiles_mutate` the binding catalogue and
:mod:`app.engine_registry.activation_mutate` the activation journal — each
because hand-editing the file underneath it is an unreviewable operation. The
selection policy shipped without one, so the only way to say which Engine serves
agent reasoning was to write ``/app/var/governance/engine_selection.v1.json`` by
hand inside the container, or to point ``ENGINE_SELECTION_POLICY_PATH``
somewhere else and write it there.

That is the same problem the three siblings exist to solve, and here it is worse
in one specific way: an assignment is accepted by the file's own contract as
long as it *looks* like an engine id. ``ollama.qwen3_5_9c`` — one character
wrong — is a well-formed value, a successful hand edit, and a purpose that
returns 503 at the next request with nothing anywhere saying why. The contract
cannot catch that, because it deliberately knows nothing about the fleet: it is
read on the request path, and a policy that could fail to load because the
Registry was mid-write would take those paths down to protect a typo.

So the fleet check lives here, and it is not a paraphrase
--------------------------------------------------------
The three gates below are :func:`app.core.router.resolve_assignable_engine` —
the function ``get_provider`` itself calls, not a second copy of its rules:

1. the **Registry** defines the engine id (identity, from WP-06);
2. the **activation journal** admits it (``routable_engine_ids()``, the derived
   conjunction of all seven governance states — ``enabled`` in
   ``registry.v1.json`` is not consulted and claims nothing);
3. the **model gateway** has an executor bound for its provider/variant.

An assignment this command accepts is therefore one ``get_provider`` will
resolve, and an assignment it refuses is one that would have failed at the next
request instead of at the keyboard.

Deliberately absent
-------------------
**Any write to the activation journal.** Admission is a separate, audited
decision with its own command, and a selection command that could admit an
engine in passing would let "point inference at this engine" quietly mean
"put this engine into production". Refusing gate 2 tells the operator to go run
``activation_mutate`` — which is one more step and the correct number of steps.

**Any delete path at all.** ``unassign`` writes ``null``, which is the
contract's own way to say *not assigned*; it does not remove the file. Clearing
a field to the empty string is refused by the contract for the same reason —
see ``_engine_id_is_well_formed`` — because a blank that read as "unassigned"
would fall through to the legacy ``AI_PROVIDER`` variable and substitute one
engine for another without telling anybody.

**Any ``--actor``.** The selection policy is the Owner's document and records no
actor; an impersonation flag would be a capability offered for no reason. The
HTTP surface logs the authenticated Owner, which is where an identity is
actually known.

Refusals name a shape, never the value
--------------------------------------
No message below echoes the engine id it refused. That follows the contract's
own stance (:class:`~app.core.engine_selection.EngineSelectionError`): the value
is unvalidated text at the point it is refused and may be anything, including a
credential pasted into the wrong field, and this command prints to a terminal
that ends up in a scrollback buffer and a screenshot (OWASP A09).

Output contract: stdout is the JSON report and nothing else, so it pipes into
``jq``; stderr is the narration an operator reads.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from app.core import engine_selection
from app.core.engine_selection import (
    BODY_FIELD_NAMES,
    UNCONFIGURED_POLICY,
    CognitivePurpose,
    EngineSelectionError,
    EngineSelectionPolicy,
    ReasoningEffort,
    load_selection_policy,
    save_selection_policy,
)
from app.core.engine_selection_resolve import (
    SelectionResolutionError,
    capability_label,
    effective_configuration,
    engine_availability,
    engine_satisfies,
    resolution_detail,
    resolve_effective,
)
from app.core.router import (
    ProviderConfigurationError,
    assignable_engine_ids,
    resolve_assignable_engine,
    resolve_engine_id,
)
from pydantic import ValidationError

#: What each refusal token from the resolution path means to an operator who has
#: to fix it. Held here rather than in ``router.py`` because a reason token is a
#: stable machine fact and this is prose about what to do next; both front ends
#: read this map so the panel and the terminal say the same sentence.
REFUSAL_DETAIL: dict[str, str] = {
    "assigned_engine_not_in_registry": (
        "the Engine Registry does not define that engine id. Register the engine "
        "first — an id WP-06 has never heard of cannot be admitted or dispatched."
    ),
    "assigned_engine_not_admitted": (
        "that engine is defined but NOT admitted: the activation journal's seven "
        "governance states do not all hold for it. Attest the missing states with "
        "`python -m app.engine_registry.activation_mutate` first. Assigning it "
        "here would not admit it; it would only make this purpose fail later."
    ),
    "assigned_engine_has_no_executor": (
        "that engine is admitted, but the model gateway has no executor bound for "
        "its provider/variant, so a request would fail at dispatch. Bind an "
        "executor before pointing a cognitive purpose at it."
    ),
    "activation_journal_unreadable": (
        "the activation journal could not be read, so admission cannot be "
        "checked. Refusing rather than assuming — an engine whose admission we "
        "could not read is exactly the case that must not be waved through."
    ),
    "selection_policy_invalid": (
        "the selection policy file exists but violates its contract. A write "
        "here is how you recover from that: it replaces the document wholesale."
    ),
    "no_engine_assigned": (
        "nothing is assigned for this purpose and AI_PROVIDER is not set, so the "
        "purpose is refused at every request."
    ),
    "legacy_provider_empty": (
        "nothing is assigned and AI_PROVIDER is declared but empty, which is a "
        "misconfiguration rather than a default."
    ),
    "legacy_provider_unknown": (
        "nothing is assigned and AI_PROVIDER names a provider the Registry does " "not define."
    ),
    "legacy_provider_has_no_admitted_engine": (
        "nothing is assigned and AI_PROVIDER names a provider with no admitted, "
        "bound engine behind it."
    ),
    "legacy_provider_ambiguous": (
        "nothing is assigned and AI_PROVIDER names a provider with more than one "
        "admitted, bound engine, which is not a decision. Assign one here."
    ),
}


class SelectionCommandError(RuntimeError):
    """A selection could not be prepared. Never carries the refused value."""


def _detail(reason: str) -> str:
    """The operator-facing sentence for a reason token, or the token itself."""
    return REFUSAL_DETAIL.get(reason, reason)


def _contract_refusal(error: EngineSelectionError) -> str:
    """The field validator's own sentence, not the wrapper's summary.

    ``with_assignment`` re-validates through Pydantic, and Pydantic wraps a
    field validator's ``ValueError`` — which
    :class:`~app.core.engine_selection.EngineSelectionError` is — in a
    ``ValidationError``. Its own ``except EngineSelectionError: raise`` branch
    is therefore never reached, and what surfaces is "the assignment for
    inference violates the policy contract": true, and it names nothing to fix.
    The sentence worth reading ("may not be blank — use null to unassign") is
    chained underneath.

    Same extraction, and the same reason for it, as
    ``app.admin.routing_service.set_policy``. Done here rather than in the
    contract because the contract is read on the request path and its refusals
    are for logs; this is the layer where a person is present.
    """
    cause = error.__cause__
    if isinstance(cause, ValidationError):
        reasons = [
            str(item.get("msg", "")).removeprefix("Value error, ") for item in cause.errors()
        ]
        if joined := "; ".join(reason for reason in reasons if reason):
            return joined
    return str(error)


def _refusal(error: Exception) -> str:
    return f"refused: {error}"


def parse_purpose(value: str) -> CognitivePurpose:
    """A :class:`CognitivePurpose`, or a refusal that lists the legal four.

    Echoing the four is worth the line: the values are snake_case field stems
    (``memory_reflection``), not the prose names a person would guess, and the
    contract's ``extra="forbid"`` means a near-miss is a hard refusal rather
    than a silently ignored key.
    """
    try:
        return CognitivePurpose(value)
    except ValueError:
        legal = ", ".join(p.value for p in CognitivePurpose)
        raise SelectionCommandError(f"unknown purpose — it must be one of: {legal}") from None


# ---------------------------------------------------------------------------
# Read.
# ---------------------------------------------------------------------------


def _current_policy() -> tuple[EngineSelectionPolicy, bool]:
    """The policy in force and whether it could be read.

    An unreadable policy is reported rather than raised, because this command is
    the way OUT of a bad hand edit — ``save_selection_policy`` writes over one
    deliberately — and a reader that refused to open would leave the operator
    with nothing but the editor that caused the problem.
    """
    try:
        return load_selection_policy(), True
    except EngineSelectionError:
        return UNCONFIGURED_POLICY, False


def _purpose_state(purpose: CognitivePurpose, policy: EngineSelectionPolicy) -> dict[str, Any]:
    """What this purpose does at the NEXT request, not what the file says.

    The two differ in exactly the case that matters. A purpose can hold a
    perfectly well-formed assignment and still be refused because the engine was
    never admitted, and an unassigned purpose can be quietly served by the
    legacy ``AI_PROVIDER`` variable. Both are computed here by calling the
    resolution path's own functions rather than by re-reading the document.
    """
    assigned = policy.engine_id_for(purpose)
    state: dict[str, Any] = {
        "purpose": purpose.value,
        "assigned_engine_id": assigned,
        "effective_engine_id": None,
        # The ordered fallback list, and the capability this purpose requires of
        # any engine bound to it — both shown so the console can render a purpose
        # completely from one read.
        "fallbacks": list(policy.fallbacks_for(purpose)),
        "capability_required": capability_label(purpose),
        # Where the answer comes from. "legacy_environment" is the one an Owner
        # most needs to see: the purpose works, and it works for a reason that
        # is not written in their policy.
        "source": "policy" if assigned else "unassigned",
        "servable": False,
        "refusal": None,
        "detail": None,
    }

    try:
        effective = resolve_engine_id(purpose)
    except ProviderConfigurationError as error:
        state["refusal"] = error.reason
        state["detail"] = _detail(error.reason)
        return state

    state["effective_engine_id"] = effective
    if assigned is None:
        state["source"] = "legacy_environment"

    try:
        resolve_assignable_engine(effective, purpose=purpose)
    except ProviderConfigurationError as error:
        state["refusal"] = error.reason
        state["detail"] = _detail(error.reason)
        return state

    state["servable"] = True
    return state


def describe_selection() -> dict[str, Any]:
    """Every purpose, what serves it today, and everything it could be given.

    ``assignable_engines`` is the picker. It is presentation only — the write
    path re-checks whatever comes back through the same
    :func:`~app.core.router.resolve_assignable_engine` — so a stale entry here
    can only produce an option that is refused at the click, never a saved
    assignment that fails at a request.
    """
    policy, readable = _current_policy()

    picker: list[dict[str, Any]] = []
    picker_refusal: str | None = None
    try:
        candidates = assignable_engine_ids()
    except ProviderConfigurationError as error:
        # An empty dropdown and an unanswerable question look identical on
        # screen and are not the same fact, so the reason is carried out.
        candidates = []
        picker_refusal = error.reason
    if candidates:
        from app.engine_registry import get_engine_registry

        by_id = {engine.engine_id: engine for engine in get_engine_registry().snapshot.engines}
        for engine_id in candidates:
            engine = by_id.get(engine_id)
            if engine is None:  # pragma: no cover - the id came from this snapshot
                continue
            projection = engine.legacy_projection
            picker.append(
                {
                    "engine_id": engine_id,
                    "provider_id": engine.provider_id,
                    "variant": engine.variant,
                    "family": str(engine.family),
                    # The provider's OWN model name, which is what goes on the
                    # wire. Worth showing beside the engine id: two engine ids
                    # can wrap the same upstream model at different versions.
                    "model_id": engine.model_id,
                    # The public tier name, when the engine has one. Null here
                    # is normal and is not a defect: an engine with no product
                    # alias is unreachable from chat routing and still a
                    # perfectly legal target for a cognitive purpose.
                    "product_alias": getattr(projection, "product_alias", None)
                    if projection
                    else None,
                }
            )

    return {
        "policy_path": str(engine_selection.ENGINE_SELECTION_POLICY_PATH),
        # False means the file exists and is broken. The console's own write is
        # the repair, so this is a prompt rather than a dead end.
        "policy_readable": readable,
        "policy_version": policy.policy_version,
        "revision": policy.revision,
        "active_version_id": policy.active_version_id,
        "version_count": len(policy.history),
        # Cognition policy — typed, versioned fields the Owner tunes without a
        # code edit (ADR-0048).
        "reasoning_effort": policy.reasoning_effort.value if policy.reasoning_effort else None,
        "embedding_space_id": policy.embedding_space_id,
        "purposes": [_purpose_state(purpose, policy) for purpose in CognitivePurpose],
        "assignable_engines": picker,
        "assignable_engine_ids": [entry["engine_id"] for entry in picker],
        "assignable_unavailable": picker_refusal,
        "assignable_unavailable_detail": _detail(picker_refusal) if picker_refusal else None,
    }


# ---------------------------------------------------------------------------
# Write.
# ---------------------------------------------------------------------------


def run_assignment(
    *,
    purpose: CognitivePurpose,
    engine_id: str | None,
    apply: bool,
    actor: str = "unknown",
) -> dict[str, Any]:
    """Point one purpose at one Engine — or unassign it. Preview unless ``apply``.

    Order matters and is: shape, then fleet, then capability, then write.

    The shape check is
    :meth:`~app.core.engine_selection.EngineSelectionPolicy.with_assignment`,
    which re-validates rather than assigning through ``model_copy`` — so a blank
    or malformed id is refused on the path an operator actually uses, not only
    on direct construction. The fleet check is the request path's own
    :func:`~app.core.router.resolve_assignable_engine` (identity, admission,
    executor). The capability check is
    :func:`~app.core.engine_selection_resolve.engine_satisfies` — a TYPED lookup
    over the engine's capability manifest, no provider-name branch — so an engine
    that is admitted and bound but cannot serve the purpose (a text-only engine
    on the embedding purpose) is refused at the click rather than at the request.
    Only then does anything reach the disk, and what reaches it is
    :func:`~app.core.engine_selection.save_selection_policy`, which appends a new
    immutable version, advances the revision, and writes atomically.
    """
    current, readable = _current_policy()
    before = current.engine_id_for(purpose)

    try:
        proposed = current.with_assignment(purpose, engine_id)
    except EngineSelectionError as error:
        raise SelectionCommandError(_contract_refusal(error)) from None

    # Read back off the validated document rather than trusting the argument:
    # the contract strips surrounding whitespace, so this is the value that
    # would actually be stored and therefore the one worth reporting.
    after = proposed.engine_id_for(purpose)

    if after is not None:
        try:
            engine = resolve_assignable_engine(after, purpose=purpose)
        except ProviderConfigurationError as error:
            raise SelectionCommandError(_detail(error.reason)) from None
        if not engine_satisfies(purpose, engine.capabilities):
            # Admitted and bound, but the wrong kind of engine for this purpose.
            # Named as a capability, never the engine id, for the same A09 reason
            # the rest of this module refuses to echo the value.
            raise SelectionCommandError(
                f"that engine is admitted and bound but cannot serve this purpose: "
                f"it does not declare {capability_label(purpose)}."
            ) from None

    report: dict[str, Any] = {
        "action": "assign" if after is not None else "unassign",
        "purpose": purpose.value,
        "engine_id_before": before,
        "engine_id_after": after,
        "policy_version": current.policy_version,
        "revision": current.revision,
        "version_id": current.active_version_id,
        "applied": False,
        # A write over an unreadable file is a repair, and it replaces the whole
        # document — including whatever the other purposes said. That is a
        # consequence an operator must be told about, not one to discover.
        "recovered_unreadable_policy": not readable,
        # Unassigning does not stop the purpose; it hands it back to the legacy
        # variable, which resolves through the Registry and the journal but is
        # not written down anywhere the Owner is looking.
        "falls_back_to_legacy_environment": after is None,
        "unchanged": before == after,
    }
    if not apply:
        return report

    try:
        written = save_selection_policy(proposed, actor=actor)
    except OSError as error:
        # An unwritable governance directory is an operational failure, not a
        # governance one, but it should read as a refusal rather than a crash.
        raise SelectionCommandError(f"the selection policy is not writable: {error}") from None

    report["applied"] = True
    report["policy_version"] = written.policy_version
    report["revision"] = written.revision
    report["version_id"] = written.active_version_id
    return report


# ---------------------------------------------------------------------------
# Ordered fallback, cognition policy, version history and rollback.
#
# All are the same governed write path as run_assignment — shape, then fleet,
# then capability, then an atomic, versioned save. None touches the activation
# journal, and none mutates a prior version in place.
# ---------------------------------------------------------------------------


def run_fallback(
    *,
    purpose: CognitivePurpose,
    engine_ids: list[str],
    apply: bool,
    actor: str = "unknown",
) -> dict[str, Any]:
    """Set the ordered fallback list for one purpose. Preview unless ``apply``.

    Every fallback is checked through the SAME gates the primary is — identity,
    admission, executor, capability — so a fallback that could never serve is
    refused at the click. Whether a stored fallback is APPLIED is still decided at
    resolution, where its live admission is re-checked (a fallback is applied only
    when admitted). An empty list clears the fallback for the purpose.
    """
    current, readable = _current_policy()
    before = list(current.fallbacks_for(purpose))

    try:
        proposed = current.with_fallback(purpose, engine_ids)
    except EngineSelectionError as error:
        raise SelectionCommandError(_contract_refusal(error)) from None

    after = list(proposed.fallbacks_for(purpose))

    for candidate in after:
        try:
            engine = resolve_assignable_engine(candidate, purpose=purpose)
        except ProviderConfigurationError as error:
            raise SelectionCommandError(_detail(error.reason)) from None
        if not engine_satisfies(purpose, engine.capabilities):
            raise SelectionCommandError(
                f"a fallback engine cannot serve this purpose: it does not declare "
                f"{capability_label(purpose)}."
            ) from None

    report: dict[str, Any] = {
        "action": "set_fallback",
        "purpose": purpose.value,
        "fallbacks_before": before,
        "fallbacks_after": after,
        "policy_version": current.policy_version,
        "revision": current.revision,
        "version_id": current.active_version_id,
        "applied": False,
        "recovered_unreadable_policy": not readable,
        "unchanged": before == after,
    }
    if not apply:
        return report

    try:
        written = save_selection_policy(proposed, actor=actor)
    except OSError as error:
        raise SelectionCommandError(f"the selection policy is not writable: {error}") from None

    report["applied"] = True
    report["policy_version"] = written.policy_version
    report["revision"] = written.revision
    report["version_id"] = written.active_version_id
    return report


def parse_reasoning_effort(value: str | None) -> ReasoningEffort | None:
    """A :class:`ReasoningEffort`, ``None`` to clear, or a refusal listing legal."""
    if value is None:
        return None
    try:
        return ReasoningEffort(value)
    except ValueError:
        legal = ", ".join(e.value for e in ReasoningEffort)
        raise SelectionCommandError(
            f"unknown reasoning effort — it must be one of: {legal}, or null to clear"
        ) from None


def run_cognition(
    *,
    reasoning_effort: str | None,
    embedding_space_id: str | None,
    apply: bool,
    actor: str = "unknown",
) -> dict[str, Any]:
    """Set the cognition policy (reasoning effort + embedding space). Preview by default."""
    current, readable = _current_policy()
    effort = parse_reasoning_effort(reasoning_effort)

    try:
        proposed = current.with_cognition(
            reasoning_effort=effort, embedding_space_id=embedding_space_id
        )
    except EngineSelectionError as error:
        raise SelectionCommandError(_contract_refusal(error)) from None

    report: dict[str, Any] = {
        "action": "set_cognition",
        "reasoning_effort_before": (
            current.reasoning_effort.value if current.reasoning_effort else None
        ),
        "reasoning_effort_after": (
            proposed.reasoning_effort.value if proposed.reasoning_effort else None
        ),
        "embedding_space_id_before": current.embedding_space_id,
        "embedding_space_id_after": proposed.embedding_space_id,
        "policy_version": current.policy_version,
        "revision": current.revision,
        "version_id": current.active_version_id,
        "applied": False,
        "recovered_unreadable_policy": not readable,
    }
    if not apply:
        return report

    try:
        written = save_selection_policy(proposed, actor=actor)
    except OSError as error:
        raise SelectionCommandError(f"the selection policy is not writable: {error}") from None

    report["applied"] = True
    report["policy_version"] = written.policy_version
    report["revision"] = written.revision
    report["version_id"] = written.active_version_id
    return report


def _restore_body(snapshot: dict[str, Any]) -> EngineSelectionPolicy:
    """Rebuild a policy body from a version snapshot's assignment fields only."""
    body = {name: snapshot[name] for name in BODY_FIELD_NAMES if name in snapshot}
    return EngineSelectionPolicy.model_validate(body)


def _assert_reactivatable(body: EngineSelectionPolicy) -> None:
    """Refuse a rollback whose assigned purposes no longer resolve (ND-12).

    A version can only be reactivated when each purpose it binds still resolves to
    an admitted, capable, bound engine — its primary, or an admitted fallback. A
    de-admitted version cannot be brought back to life as a silent refusal.
    """
    for purpose in CognitivePurpose:
        if body.engine_id_for(purpose) is None and not body.fallbacks_for(purpose):
            continue
        try:
            resolve_effective(purpose, policy=body)
        except SelectionResolutionError as error:
            raise SelectionCommandError(
                f"this version cannot be reactivated: purpose {purpose.value} no longer "
                f"resolves ({resolution_detail(error.reason)})"
            ) from None


def run_rollback(
    *,
    target_version_id: str,
    apply: bool,
    actor: str = "unknown",
) -> dict[str, Any]:
    """Reactivate a prior version by writing a NEW version that restores its body.

    Never mutates history. The rollback is a fresh immutable version whose body
    equals the target's, referencing the target through ``rolled_back_from``. A
    version whose assignments are no longer admitted cannot be reactivated (ND-12).
    """
    current, readable = _current_policy()
    if not readable:
        raise SelectionCommandError(
            "the selection policy is unreadable, so its version history cannot be "
            "read — repair it with an assignment before rolling back"
        )

    target = next((v for v in current.history if v.version_id == target_version_id), None)
    if target is None:
        raise SelectionCommandError("no policy version has that id")
    if target.version_id == current.active_version_id:
        raise SelectionCommandError("that version is already active")

    restored = _restore_body(target.snapshot)
    _assert_reactivatable(restored)

    report: dict[str, Any] = {
        "action": "rollback",
        "target_version_id": target_version_id,
        "from_version_id": current.active_version_id,
        "policy_version": current.policy_version,
        "revision": current.revision,
        "applied": False,
    }
    if not apply:
        return report

    try:
        written = save_selection_policy(restored, actor=actor, rolled_back_from=target_version_id)
    except OSError as error:
        raise SelectionCommandError(f"the selection policy is not writable: {error}") from None

    report["applied"] = True
    report["new_version_id"] = written.active_version_id
    report["policy_version"] = written.policy_version
    report["revision"] = written.revision
    return report


def list_history() -> dict[str, Any]:
    """Every immutable version of the policy, oldest first, with provenance."""
    policy, readable = _current_policy()
    versions = [
        {
            "version_id": v.version_id,
            "created_at": v.created_at.isoformat(),
            "actor": v.actor,
            "prior_version_ref": v.prior_version_ref,
            "rolled_back_from": v.rolled_back_from,
            "is_active": v.version_id == policy.active_version_id,
            # A compact view of what each purpose pointed at in that version, so
            # an Owner can pick a rollback target without decoding a snapshot.
            "assignments": {
                purpose.value: v.snapshot.get(f"{purpose.value}_engine_id")
                for purpose in CognitivePurpose
                if v.snapshot.get(f"{purpose.value}_engine_id") is not None
            },
        }
        for v in policy.history
    ]
    return {
        "policy_readable": readable,
        "active_version_id": policy.active_version_id,
        "count": len(versions),
        "versions": versions,
    }


def describe_availability() -> dict[str, Any]:
    """Per-engine health/availability and per-purpose eligibility — a readback."""
    return engine_availability()


def describe_effective() -> dict[str, Any]:
    """What the runtime would resolve for every purpose right now — a readback."""
    return effective_configuration()


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="engine-selection",
        description=(
            "Assign the Engine that serves each cognitive purpose, or inspect "
            "what serves them today."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    purposes = [p.value for p in CognitivePurpose]

    sub.add_parser("show", help="what serves each purpose, and what could")

    assign = sub.add_parser("assign", help="point one purpose at one Engine")
    assign.add_argument("--purpose", required=True, choices=purposes)
    assign.add_argument(
        "--engine-id",
        required=True,
        help="a registry engine id that is admitted and has an executor bound",
    )
    assign.add_argument("--apply", action="store_true", help="commit the write")

    unassign = sub.add_parser("unassign", help="clear one purpose's assignment")
    unassign.add_argument("--purpose", required=True, choices=purposes)
    unassign.add_argument("--apply", action="store_true", help="commit the write")

    return parser


def _render_show(report: dict[str, Any]) -> str:
    """The read as an operator scans it, not as a machine parses it."""
    lines = [f"selection policy: {report['policy_path']}"]
    if not report["policy_readable"]:
        lines.append(
            "  the file exists and violates its contract — every purpose below is "
            "refused until it is rewritten. A write from this command repairs it."
        )
    else:
        lines.append(f"  version {report['policy_version']}, revision {report['revision']}")

    width = max(len(entry["purpose"]) for entry in report["purposes"])
    for entry in report["purposes"]:
        mark = "x" if entry["servable"] else " "
        target = entry["effective_engine_id"] or "(nothing)"
        suffix = "" if entry["source"] != "legacy_environment" else "  [via AI_PROVIDER]"
        lines.append(f"  [{mark}] {entry['purpose']:<{width}}  -> {target}{suffix}")
        if entry["detail"]:
            lines.append(f"        {entry['detail']}")

    if report["assignable_unavailable"]:
        lines.append(
            f"\nassignable engines could not be listed: {report['assignable_unavailable']}"
        )
    elif report["assignable_engine_ids"]:
        lines.append("\nassignable engines: " + ", ".join(report["assignable_engine_ids"]))
    else:
        lines.append(
            "\nno engine is currently assignable — nothing is both admitted by the "
            "activation journal and bound to an executor."
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "show":
        try:
            report = describe_selection()
        except SelectionCommandError as error:
            print(_refusal(error), file=sys.stderr)
            return 1
        print(json.dumps(report, indent=2))
        print(_render_show(report), file=sys.stderr)
        return 0

    try:
        purpose = parse_purpose(args.purpose)
        report = run_assignment(
            purpose=purpose,
            engine_id=getattr(args, "engine_id", None),
            apply=args.apply,
        )
    except SelectionCommandError as error:
        # One line, no traceback: the operator's mistake is theirs to fix.
        print(_refusal(error), file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2))
    if report["unchanged"]:
        print(f"{report['purpose']} already resolves this way — nothing changes.", file=sys.stderr)
    if report["recovered_unreadable_policy"]:
        print(
            "the existing policy could not be read, so this write REPLACES the whole "
            "document — any assignment the other purposes held is lost.",
            file=sys.stderr,
        )
    if report["falls_back_to_legacy_environment"]:
        print(
            f"{report['purpose']} is now unassigned and falls back to AI_PROVIDER, "
            "which is still resolved through the Registry and the activation journal.",
            file=sys.stderr,
        )
    if not report["applied"]:
        print("\ndry run — nothing written. Re-run with --apply to commit.", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "REFUSAL_DETAIL",
    "SelectionCommandError",
    "build_parser",
    "describe_availability",
    "describe_effective",
    "describe_selection",
    "list_history",
    "main",
    "parse_purpose",
    "parse_reasoning_effort",
    "run_assignment",
    "run_cognition",
    "run_fallback",
    "run_rollback",
]
