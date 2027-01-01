"""Command-line front end for governed engine activation.

The third of the same family, and the one with the most at stake. The Registry
command exists because hand-editing a canonical JSON file produces a diff in
which a rewritten neighbour is invisible; the profile command exists because the
binding catalogue has that same shape. Activation had no file to hand-edit and
so was overlooked — its only entry point was
:class:`~app.engine_registry.activation.EngineActivationService` as a Python
API, which in production meant an operator pasting::

    docker compose -f docker-compose.production.yml exec -T gateway-api python - <<'PY' ...

into a terminal. That is the same unreviewable-operation problem wearing
different clothes, and it applies here to :meth:`is_routable` — the conjunction
of all seven governance states, and the single fact that admits an engine to
production traffic. The most consequential operation in the system should not
be the one with no front end.

Nothing here decides anything, and nothing here is the only thing deciding it.
Every refusal — unknown engine, non-Owner actor, missing evidence, a credential
in any free-text field, an unmet prerequisite — belongs to ``activation.py`` and
is reached through its own
:meth:`~app.engine_registry.activation.EngineActivationService.plan`, so a dry
run is the write's own check stopping one line short of the file. That direction
matters: a check added here and nowhere else would be a check any direct Python
caller walks past, and would make this module a security boundary it is not
positioned to be. This module adds only what a front end must:

* a **dry run** as the default posture, matching its two siblings;
* the **prerequisite chain**, rendered — a refusal that says "requires
  evaluation first" is correct but not yet useful; an operator needs to see
  where in the seven-state ladder the engine actually stands;
* the **consequence**, computed — whether this transition is the one that makes
  the engine routable, and, for a revocation, which later attestations it
  leaves standing on nothing.

Deliberately absent: any delete path. The journal is append-only; a revocation
is a new record, so ``revoke`` is the whole of "undo" and there is nothing for a
``--force`` or a ``--prune`` to do except destroy an audit trail. Also absent:
any option that takes a credential. Attestation records a *reference* to
evidence — that a key is installed is a fact this command points at, never one
it carries, and never one it prints back. And absent by the same reasoning: any
``--actor``. The attesting identity is ``OWNER_IDENTITY``, set here and not
settable from a command line; an operator-facing impersonation flag would be a
real capability offered for no reason but to make a refusal easy to exercise,
and that refusal is exercised against the service API instead.

Output contract: stdout is the JSON report and nothing else, so it pipes into
``jq``; stderr is the narration an operator reads.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from app.engine_registry.activation import (
    ActivationError,
    EngineActivationService,
    GovernanceState,
    TransitionRecord,
    embeds_credential,
    prerequisites,
    states_are_routable,
)
from app.engine_registry.contracts import OWNER_IDENTITY

#: Substituted for any evidence reference that turns out to carry a credential.
#: ``plan`` refuses to write one, but the journal is append-only and older lines
#: predate that guard — a reader that echoed them would leak on exactly the
#: records the guard exists to catch.
REDACTED = "[redacted: evidence_ref embeds a credential]"


class ActivationCommandError(RuntimeError):
    """A command could not be prepared. Never carries credential material."""


def _safe(evidence_ref: str) -> str:
    """Print a reference, or the fact that it should not have been one."""
    return REDACTED if embeds_credential(evidence_ref) else evidence_ref


def _refusal(error: Exception) -> str:
    """One refusal, one prefix.

    ``ActivationError`` messages already open with "transition refused:", and
    the sibling commands open theirs with "refused:". Printing both stutters at
    the top of the one line an operator is trying to read.
    """
    return f"refused: {str(error).removeprefix('transition refused: ')}"


# ---------------------------------------------------------------------------
# The prerequisite chain.
# ---------------------------------------------------------------------------


def prerequisite_chain(
    states: Mapping[GovernanceState, bool], target: GovernanceState
) -> list[dict[str, Any]]:
    """Everything ``target`` transitively rests on, in attestation order.

    ``activation.py`` names only the states directly missing, which is the
    right refusal and the wrong explanation: told that ``enabled`` requires
    ``production_admission``, an operator attests that instead and is refused
    again, three states from the answer. The closure shows the whole ladder and
    where the engine is standing on it, so the next command is obvious rather
    than guessed.
    """

    ordered: list[GovernanceState] = []

    def walk(state: GovernanceState) -> None:
        for parent in prerequisites(state):
            walk(parent)
        if state not in ordered:
            ordered.append(state)

    for direct in prerequisites(target):
        walk(direct)

    immediate = set(prerequisites(target))
    return [
        {
            "state": state.value,
            "attested": bool(states[state]),
            "direct_prerequisite": state in immediate,
        }
        for state in ordered
    ]


def unsupported_states(states: Mapping[GovernanceState, bool]) -> list[str]:
    """Attested states whose own prerequisites no longer hold.

    Only a revocation can produce one — ``plan`` refuses to create one going
    forwards — and they are why a revocation report is not simply "one flag
    flipped". Revoking ``evaluation`` on a live engine leaves
    ``runtime_activation``, ``production_admission`` and ``enabled`` still
    attested but resting on a withdrawn fact, and an operator re-attesting
    ``evaluation`` later would restore routing without ever re-examining them.
    """
    return [
        state.value
        for state in GovernanceState
        if states[state] and not all(states[p] for p in prerequisites(state))
    ]


def render_chain(
    chain: Sequence[Mapping[str, Any]], *, target: GovernanceState, engine_id: str
) -> str:
    """The chain as an operator reads it, not as a machine parses it."""

    if not chain:
        return f"{target.value} has no prerequisites — it is the root of the chain."
    width = max(len(str(step["state"])) for step in chain)
    lines = [f"prerequisite chain for {target.value} on {engine_id}:"]
    for step in chain:
        notes = [] if step["attested"] else ["not attested"]
        if step["direct_prerequisite"]:
            notes.append("required directly")
        suffix = f"  ({', '.join(notes)})" if notes else ""
        mark = "x" if step["attested"] else " "
        lines.append(f"  [{mark}] {step['state']!s:<{width}}{suffix}".rstrip())
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Reports.
# ---------------------------------------------------------------------------


def _transition_report(
    *,
    entry: TransitionRecord,
    before: Mapping[GovernanceState, bool],
    records_before: int,
    applied: bool,
) -> dict[str, Any]:
    """What this transition is and what it does, from the validated record.

    Built from what ``plan``/``record`` returned rather than from the arguments
    the operator typed, so a dry run and a real run report the same thing and
    the only difference between them is whether the bytes land.
    """

    after = dict(before)
    after[entry.state] = entry.value
    routable_before = states_are_routable(before)
    routable_after = states_are_routable(after)
    return {
        "action": "attest" if entry.value else "revoke",
        "engine_id": entry.engine_id,
        "state": entry.state.value,
        "value": entry.value,
        "actor": entry.actor,
        "evidence_ref": _safe(entry.evidence_ref),
        "reason": _safe(entry.reason),
        "prerequisite_chain": prerequisite_chain(before, entry.state),
        "states_before": {s.value: before[s] for s in GovernanceState},
        "states_after": {s.value: after[s] for s in GovernanceState},
        "routable_before": routable_before,
        "routable_after": routable_after,
        # The consequence, named. This transition either admits an engine to
        # production traffic or pulls it, and that should not have to be
        # inferred by comparing two seven-key dictionaries.
        "admits_to_production": routable_after and not routable_before,
        "withdraws_from_production": routable_before and not routable_after,
        "attestations_left_unsupported": unsupported_states(after),
        "journal_records": [records_before, records_before + 1],
        "applied": applied,
    }


def run_transition(
    *,
    service: EngineActivationService,
    engine_id: str,
    state: GovernanceState,
    evidence_ref: str | None,
    reason: str,
    value: bool,
    apply: bool,
) -> dict[str, Any]:
    """Prepare, validate and optionally commit one attestation or revocation.

    ``plan`` and ``record`` take the same arguments and return the same record;
    which one runs is the entire difference between a preview and a write.

    There is no ``actor`` parameter. The Owner is who this command attests as,
    so passing an identity in would only create a way to attest as somebody
    else — and ``plan`` would refuse it anyway.
    """

    before = service.effective_states(engine_id)
    records_before = len(service.records())

    if value:
        run = service.record if apply else service.plan
        # Neither a missing reference nor a leaky one is checked here:
        # "evidence_ref is required" and "must not embed a credential" are
        # activation.py's refusals to make, and restating either would put a
        # second copy of a control somewhere it can drift.
        entry = run(
            engine_id=engine_id,
            state=state,
            actor=OWNER_IDENTITY,
            evidence_ref=evidence_ref or "",
            value=True,
            reason=reason,
        )
    else:
        revoke = service.revoke if apply else service.plan_revocation
        entry = revoke(engine_id=engine_id, state=state, actor=OWNER_IDENTITY, reason=reason)

    return _transition_report(
        entry=entry, before=before, records_before=records_before, applied=apply
    )


def run_show(*, service: EngineActivationService, engine_id: str) -> dict[str, Any]:
    """Fold the journal for one engine into its current standing.

    Read-only, and refuses an unknown engine for the same reason a write does:
    seven denied states printed for an id that WP-06 has never heard of read as
    a finding about that engine rather than a typo.
    """

    # Sanitized for the same reason ``plan`` sanitizes it: an id that is not a
    # WP-06 identity is unvalidated caller text, and ``show`` is the one
    # subcommand an operator points at things to find out what they are.
    if not service.knows_engine(engine_id):
        raise ActivationCommandError("unknown engine_id (not defined by WP-06)")

    states = service.effective_states(engine_id)
    history = [rec for rec in service.records() if rec.engine_id == engine_id]
    latest: dict[GovernanceState, TransitionRecord] = {}
    for rec in history:
        latest[rec.state] = rec

    detail: dict[str, Any] = {}
    for state in GovernanceState:
        rec = latest.get(state)
        detail[state.value] = {
            "attested": states[state],
            "prerequisites": [p.value for p in prerequisites(state)],
            "prerequisites_met": all(states[p] for p in prerequisites(state)),
            "last_transition": (
                {
                    "value": rec.value,
                    "actor": rec.actor,
                    "recorded_at": rec.recorded_at,
                    # Both free-text fields are redacted on the way OUT as well
                    # as refused on the way in. `plan` screens what it writes,
                    # but the journal is append-only and older lines predate the
                    # guard — a reader that trusted the file would leak on
                    # exactly the records the guard exists to catch.
                    "evidence_ref": _safe(rec.evidence_ref),
                    "reason": _safe(rec.reason),
                }
                if rec
                else None
            ),
        }

    return {
        "engine_id": engine_id,
        "journal_path": str(service.journal_path),
        "journal_is_durable": service.is_durable(),
        "routable": states_are_routable(states),
        "attested_count": [sum(1 for s in GovernanceState if states[s]), len(GovernanceState)],
        # What still stands between this engine and production traffic.
        "missing_for_routable": [s.value for s in GovernanceState if not states[s]],
        "attestations_left_unsupported": unsupported_states(states),
        "states": detail,
        "transitions_recorded": len(history),
    }


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def _service(journal: str | None) -> EngineActivationService:
    """Honour --journal, otherwise the service's own default and env var."""
    if journal:
        return EngineActivationService(journal_path=Path(journal))
    return EngineActivationService()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="engine-activation",
        description="Attest, revoke or inspect governed engine activation states.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--engine-id", required=True, help="an engine_id WP-06 already defines")
        p.add_argument("--journal", help="journal path (default: $ENGINE_ACTIVATION_JOURNAL)")

    states = [s.value for s in GovernanceState]

    attest = sub.add_parser("attest", help="attest one governance state")
    common(attest)
    attest.add_argument("--state", required=True, choices=states)
    # A reference to evidence, never the evidence. `plan` refuses anything that
    # looks like a pasted credential, and there is deliberately no flag here
    # that would take one in the first place.
    attest.add_argument(
        "--evidence-ref", required=True, help="pointer to evidence, e.g. deploy/ or probe/"
    )
    attest.add_argument("--reason", default="", help="why, for the audit trail")
    attest.add_argument("--apply", action="store_true", help="commit the append")

    revoke = sub.add_parser("revoke", help="withdraw one governance state")
    common(revoke)
    revoke.add_argument("--state", required=True, choices=states)
    # Required here though `activation.py` defaults it: a revocation is the
    # rollback path, and an audit trail that records only that somebody pulled
    # an engine is missing the half that matters.
    revoke.add_argument("--reason", required=True, help="why the attestation is withdrawn")
    revoke.add_argument("--apply", action="store_true", help="commit the append")

    show = sub.add_parser("show", help="fold the journal for one engine")
    common(show)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # No pre-flight screening of the arguments here, deliberately. `engine_id`
    # and `reason` are both refused by `plan` — the authoritative guard — and a
    # duplicate check at this level would be a second copy of a control that a
    # direct Python caller never runs, which is how the two drift.
    service = _service(args.journal)

    if args.command == "show":
        try:
            report = run_show(service=service, engine_id=args.engine_id)
        except ActivationCommandError as error:
            print(_refusal(error), file=sys.stderr)
            return 1
        print(json.dumps(report, indent=2))
        verdict = "routable" if report["routable"] else "NOT routable"
        attested, total = report["attested_count"]
        summary = f"{args.engine_id}: {verdict} — {attested}/{total} states attested"
        if report["missing_for_routable"]:
            summary += f"; missing: {', '.join(report['missing_for_routable'])}"
        print(summary, file=sys.stderr)
        return 0

    state = GovernanceState(args.state)
    value = args.command == "attest"

    try:
        report = run_transition(
            service=service,
            engine_id=args.engine_id,
            state=state,
            evidence_ref=getattr(args, "evidence_ref", None),
            reason=args.reason,
            value=value,
            apply=args.apply,
        )
    except ActivationError as error:
        # Every governed refusal lands here, as one line, with no traceback —
        # the operator's mistake is theirs to fix, not a stack to read.
        print(_refusal(error), file=sys.stderr)
        if service.knows_engine(args.engine_id):
            print(
                render_chain(
                    prerequisite_chain(service.effective_states(args.engine_id), state),
                    target=state,
                    engine_id=args.engine_id,
                ),
                file=sys.stderr,
            )
        return 1
    except OSError as error:
        # An unwritable journal is an operational failure, not a governance
        # one, but it should still read as a refusal rather than a crash.
        print(f"refused: journal is not writable: {error}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2))
    print(
        render_chain(report["prerequisite_chain"], target=state, engine_id=args.engine_id),
        file=sys.stderr,
    )
    if report["admits_to_production"]:
        print(
            f"\nthis transition makes {args.engine_id} ROUTABLE — all seven states hold.",
            file=sys.stderr,
        )
    if report["withdraws_from_production"]:
        print(
            f"\nthis transition pulls {args.engine_id} from production traffic.",
            file=sys.stderr,
        )
    if report["attestations_left_unsupported"]:
        print(
            "\nleft attested but resting on a withdrawn fact: "
            + ", ".join(report["attestations_left_unsupported"]),
            file=sys.stderr,
        )
    if not report["applied"]:
        print("\ndry run — nothing written. Re-run with --apply to commit.", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
