"""Owner console operations on which Engine serves each cognitive purpose.

The fourth Owner surface over the engine fleet, and the one that was missing.
The console can register an engine, name it, admit it through the seven
governance states and order the chat ladder — and still had no way to say which
Engine does the *non-chat* thinking: agent reasoning, the legacy inference
surface, memory reflection and importance scoring. Those four read
:mod:`app.core.engine_selection`, whose only writer was a text editor inside
the container.

Thin on purpose, exactly like :mod:`app.admin.routing_service`. It adds a
transport and an audit line, not a permission:

* the purpose must be one of four — :func:`~app.core.engine_selection_mutate.parse_purpose`;
* the assignment must be a well-formed engine id —
  :meth:`~app.core.engine_selection.EngineSelectionPolicy.with_assignment`;
* the engine must be defined, admitted and bound —
  :func:`~app.core.router.resolve_assignable_engine`, which is the same
  function ``get_provider`` calls, so this console cannot save an assignment
  that would be refused at the next request;
* the write is :func:`~app.core.engine_selection.save_selection_policy`, which
  advances the revision and the patch version and writes atomically.

Every one of those lives in a module a direct Python caller also goes through.
Nothing below is the only thing enforcing anything, which is the property that
keeps a convenience layer from becoming a way around the governed path.

Why the refusals do not name the engine id
------------------------------------------
They name what is wrong and what to do about it, never the value. The value is
unvalidated text at the point it is refused — it reaches here straight from a
form field and may be anything, including a credential pasted into the wrong
box — and this response body is rendered in a browser, logged, and screenshotted
(OWASP A09). The contract underneath takes the same line; see
:class:`~app.core.engine_selection.EngineSelectionError`.

Why there is no delete
----------------------
Unassigning writes ``null`` into the document. It does not remove the file, and
it emphatically does not touch the activation journal — admission is a separate
audited decision with its own Owner surface, and a selection route that could
admit an engine in passing would turn "point inference here" into "put this
engine into production".
"""

from __future__ import annotations

import logging
from typing import Any

from app.core.engine_selection_mutate import (
    SelectionCommandError,
    describe_availability,
    describe_effective,
    describe_selection,
    list_history,
    parse_purpose,
    run_assignment,
    run_cognition,
    run_fallback,
    run_rollback,
)

log = logging.getLogger(__name__)


class EngineSelectionAdminError(RuntimeError):
    """A proposed assignment was refused. Never carries the refused value."""


def get_selection() -> dict[str, Any]:
    """What serves each purpose today, and every Engine it could be given.

    Reports the *effective* engine per purpose rather than only the stored one,
    because the two come apart in the case that matters: an unassigned purpose
    is served by the legacy ``AI_PROVIDER`` variable, so the panel would show
    four empty fields for a system that is answering perfectly well, and the
    Owner would have no idea what to change.
    """
    return describe_selection()


def set_selection(
    *,
    purpose: str,
    engine_id: str | None,
    actor: str,
    apply: bool = False,
) -> dict[str, Any]:
    """Assign one purpose to one Engine, or unassign it. Preview by default.

    Refuses an engine the Registry does not define, one the activation journal
    does not admit, and one with no executor bound in the model gateway. That
    refusal is not pedantry: each of the three produces the identical outcome —
    a saved, green-looking setting and a 503 at the next request, with nothing
    on screen connecting the two.
    """
    try:
        parsed = parse_purpose(purpose)
        report = run_assignment(purpose=parsed, engine_id=engine_id, apply=apply, actor=actor)
    except SelectionCommandError as error:
        raise EngineSelectionAdminError(str(error)) from None

    if report["applied"]:
        # Warning rather than info, and it names the engine ids: by this point
        # both have passed the Registry, so they are fleet identities rather
        # than caller text, and an audit line that omitted them would record
        # only that somebody changed something.
        log.warning(
            "engine_selection_admin outcome=assignment_written purpose=%s from=%s to=%s "
            "version=%s revision=%s actor=%s",
            report["purpose"],
            report["engine_id_before"],
            report["engine_id_after"],
            report["policy_version"],
            report["revision"],
            actor,
        )
    return report


def set_fallback(
    *,
    purpose: str,
    engine_ids: list[str],
    actor: str,
    apply: bool = False,
) -> dict[str, Any]:
    """Set one purpose's ordered fallback list. Preview by default.

    Each fallback runs the same identity/admission/executor/capability gates the
    primary does, so a fallback that could never serve is refused here rather than
    discovered dark at a request. Whether a stored fallback is applied is decided
    at resolution, where its live admission is re-checked.
    """
    try:
        parsed = parse_purpose(purpose)
        report = run_fallback(purpose=parsed, engine_ids=engine_ids, apply=apply, actor=actor)
    except SelectionCommandError as error:
        raise EngineSelectionAdminError(str(error)) from None

    if report["applied"]:
        log.warning(
            "engine_selection_admin outcome=fallback_written purpose=%s before=%s after=%s "
            "version=%s revision=%s actor=%s",
            report["purpose"],
            report["fallbacks_before"],
            report["fallbacks_after"],
            report["policy_version"],
            report["revision"],
            actor,
        )
    return report


def set_cognition(
    *,
    reasoning_effort: str | None,
    embedding_space_id: str | None,
    actor: str,
    apply: bool = False,
) -> dict[str, Any]:
    """Set the cognition policy (reasoning effort + embedding space). Preview by default."""
    try:
        report = run_cognition(
            reasoning_effort=reasoning_effort,
            embedding_space_id=embedding_space_id,
            apply=apply,
            actor=actor,
        )
    except SelectionCommandError as error:
        raise EngineSelectionAdminError(str(error)) from None

    if report["applied"]:
        log.warning(
            "engine_selection_admin outcome=cognition_written reasoning_effort=%s "
            "embedding_space_id=%s version=%s revision=%s actor=%s",
            report["reasoning_effort_after"],
            report["embedding_space_id_after"],
            report["policy_version"],
            report["revision"],
            actor,
        )
    return report


def do_rollback(*, target_version_id: str, actor: str, apply: bool = False) -> dict[str, Any]:
    """Reactivate a prior policy version. Preview by default.

    Writes a NEW immutable version restoring the target's body; it never mutates
    history and it refuses a version whose assignments are no longer admitted.
    """
    try:
        report = run_rollback(target_version_id=target_version_id, apply=apply, actor=actor)
    except SelectionCommandError as error:
        raise EngineSelectionAdminError(str(error)) from None

    if report["applied"]:
        log.warning(
            "engine_selection_admin outcome=rollback_written target=%s new_version=%s "
            "version=%s revision=%s actor=%s",
            report["target_version_id"],
            report.get("new_version_id"),
            report["policy_version"],
            report["revision"],
            actor,
        )
    return report


def get_availability() -> dict[str, Any]:
    """Per-engine health/availability and per-purpose eligibility — a readback."""
    return describe_availability()


def get_effective_configuration() -> dict[str, Any]:
    """What the runtime would resolve for each purpose right now — a readback."""
    return describe_effective()


def get_history() -> dict[str, Any]:
    """The immutable version history of the cognitive policy — a readback."""
    return list_history()


__all__ = [
    "EngineSelectionAdminError",
    "do_rollback",
    "get_availability",
    "get_effective_configuration",
    "get_history",
    "get_selection",
    "set_cognition",
    "set_fallback",
    "set_selection",
]
