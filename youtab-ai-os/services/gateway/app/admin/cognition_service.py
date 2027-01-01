"""Owner console operations on how hard the platform may think.

Owner mandate §7 removed two compiled cognitive ceilings. Removing them is only
half the job: a limit that no longer exists in code but that nobody can set at
runtime has been deleted, not moved. This is the read and the write that make it
moved.

Thin on purpose, exactly like :mod:`app.admin.routing_service`.
:class:`~app.youtab_chat.cognition_policy.CognitionPolicy` already owns every
rule about what a legal policy is — the default must be selectable, the
selectable set may not be empty or repeat a level, an unknown level cannot enter
— and it enforces them at construction. This module adds the two things the
contract cannot supply: the vocabulary the console needs to render a picker, and
a preview.

Why the preview matters here specifically
-----------------------------------------
Raising the platform default is the single most expensive setting on this
surface. On an OpenAI-compatible endpoint the hidden reasoning phase draws from
the same completion budget as the answer, so moving the default from ``"none"``
to ``"high"`` changes the shape of every turn that does not name a level — which
is most of them. ``apply=False`` is the default so that reading the consequence
is not the same action as accepting it.
"""

from __future__ import annotations

import logging
from typing import Any

from app.core.limits_policy import effective_limits_payload

#: Modules that resolve a cognitive limit at import. The readback is only
#: complete once each has been imported, and nothing on the request path
#: necessarily imports the dormant substrates — so a readback that simply
#: reported "whatever happened to load" would under-report exactly the ceilings
#: hardest to discover, which is the failure this whole change is about.
_LIMIT_OWNING_MODULES: tuple[str, ...] = (
    "app.memory.limits",
    "app.memory.config",
    "app.cognitive.loop.limits",
    "app.cognitive.timeline.limits",
    "app.cognitive.concepts.limits",
    "app.cognitive.agents.limits",
    "app.youtab_chat.context_budget",
    "app.agents.strategies.react",
    "app.agents.strategies.plan_and_solve",
)


def _warm_limit_registry() -> list[str]:
    """Import every limit-owning module so the readback is complete.

    Returns the names that could not be imported rather than raising: a
    diagnostic surface must not 500 because an optional substrate is unavailable
    in this deployment, and the caller is told which ones are missing.
    """
    import importlib

    unavailable: list[str] = []
    for name in _LIMIT_OWNING_MODULES:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 — reported, never fatal
            log.warning(
                "cognition_admin outcome=limit_module_unavailable module=%s error=%s",
                name,
                type(exc).__name__,
            )
            unavailable.append(name)
    return unavailable


from app.youtab_chat.cognition_policy import (
    ALL_REASONING_EFFORTS,
    CognitionPolicy,
    CognitionPolicyError,
    load_policy,
    save_policy,
)
from pydantic import ValidationError

log = logging.getLogger(__name__)


class CognitionAdminError(RuntimeError):
    """A proposed cognition policy was refused. Level names only, never content."""


def get_policy() -> dict[str, Any]:
    """The policy in force, plus everything the console needs to edit it."""
    policy = load_policy()
    shipped = CognitionPolicy()
    _unavailable = _warm_limit_registry()

    return {
        "policy_version": policy.policy_version,
        "revision": policy.revision,
        "default_reasoning_effort": policy.default_reasoning_effort,
        # The stored value, so the console can distinguish "the Owner narrowed
        # this" from "every level is allowed". Flattening None to the full list
        # here would make an unset policy indistinguishable from one that
        # happens to enumerate all four, and the difference is what the mandate
        # is about.
        "selectable_reasoning_efforts": (
            list(policy.selectable_reasoning_efforts)
            if policy.selectable_reasoning_efforts is not None
            else None
        ),
        #: What the stored value RESOLVES to, so the panel can show the effect
        #: without reimplementing the absence rule in JavaScript.
        "effective_selectable": list(policy.selectable()),
        "narrowed": policy.selectable_reasoning_efforts is not None,
        # Everything that could legally be chosen, so the console renders a
        # picker rather than a free-text field. Derived from the wire contract.
        "available_reasoning_efforts": list(ALL_REASONING_EFFORTS),
        "defaults": {
            "default_reasoning_effort": shipped.default_reasoning_effort,
            # None, deliberately. "Reset" means REMOVE the ceiling, not restore
            # a number — there is no shipped number to restore to.
            "selectable_reasoning_efforts": shipped.selectable_reasoning_efforts,
        },
        #: The effective-configuration readback the mandate requires. Every
        #: cognitive ceiling this process resolved, what it resolved TO, and
        #: where the value came from — so an operator can answer "what are my
        #: limits right now" without reading the source of the running image.
        #:
        #: `source` is the load-bearing field. `declared_but_empty` means the
        #: variable reached the container carrying an empty string, which is the
        #: signature of a value dropped during a deploy edit and used to be
        #: indistinguishable from never having been set. `invalid_env_ignored`
        #: means somebody typed something unusable and the shipped default is in
        #: force. `unbounded_refused` means an operator asked to remove a ceiling
        #: whose consumers cannot yet accept absence — the remaining work, made
        #: visible instead of left as folklore.
        "effective_limits": effective_limits_payload(),
        "effective_limits_unavailable_modules": _unavailable,
    }


def set_policy(
    *,
    default_reasoning_effort: str,
    selectable_reasoning_efforts: list[str] | None,
    actor: str,
    apply: bool = False,
) -> dict[str, Any]:
    """Set the platform default, and optionally narrow what may be selected.

    ``selectable_reasoning_efforts=None`` is the no-artificial-ceiling state and
    is what the shipped policy carries. Passing a list narrows it, which is a
    deliberate operational act and the only way a level is ever refused.
    """
    try:
        proposed = CognitionPolicy(
            default_reasoning_effort=default_reasoning_effort,  # type: ignore[arg-type]
            selectable_reasoning_efforts=(
                tuple(selectable_reasoning_efforts)  # type: ignore[arg-type]
                if selectable_reasoning_efforts is not None
                else None
            ),
        )
    except ValidationError as error:
        # Pydantic wraps a validator's ValueError in a multi-line blob with a
        # docs URL, and that blob is what the panel would display. The
        # validator's own sentence — the one naming what to fix — is extracted.
        reasons = [
            str(item.get("msg", "")).removeprefix("Value error, ") for item in error.errors()
        ]
        raise CognitionAdminError("; ".join(r for r in reasons if r) or str(error)) from None
    except (CognitionPolicyError, ValueError) as error:
        raise CognitionAdminError(str(error)) from None

    before = load_policy()
    if not apply:
        return {
            "applied": False,
            "current": {
                "default_reasoning_effort": before.default_reasoning_effort,
                "effective_selectable": list(before.selectable()),
            },
            "proposed": {
                "default_reasoning_effort": proposed.default_reasoning_effort,
                "effective_selectable": list(proposed.selectable()),
            },
            "policy_version": before.policy_version,
        }

    written = save_policy(proposed)
    log.warning(
        "cognition_admin outcome=policy_updated default=%s selectable=%s "
        "narrowed=%s version=%s actor=%s",
        written.default_reasoning_effort,
        ",".join(written.selectable()),
        written.selectable_reasoning_efforts is not None,
        written.policy_version,
        actor,
    )
    return {
        "applied": True,
        "current": {
            "default_reasoning_effort": written.default_reasoning_effort,
            "effective_selectable": list(written.selectable()),
        },
        "proposed": {
            "default_reasoning_effort": written.default_reasoning_effort,
            "effective_selectable": list(written.selectable()),
        },
        "policy_version": written.policy_version,
    }


__all__ = ["CognitionAdminError", "get_policy", "set_policy"]
