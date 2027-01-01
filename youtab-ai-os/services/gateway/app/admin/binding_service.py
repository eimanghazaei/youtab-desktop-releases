"""Owner-driven tier bindings over HTTP: which engine answers as which tier.

The point of this module, stated plainly
----------------------------------------
``Amour v0.3`` is a product identity. Which engine answers to that name is a
*decision*, and until now that decision lived in ``profiles.v1.json`` — a file
in the source tree. Changing which model served a tier therefore required a
commit, a review, a build and a deploy, which is why the tier bindings drifted
out of date and why an engine could sit in the registry for weeks without ever
taking a request.

Inventory belongs in a console. This puts it there, without moving the
authority anywhere: every write goes through
:func:`app.engine_registry.profiles_mutate.run_mutation`, the same governed
compare-and-swap the CLI calls, which re-validates the entire catalogue against
the Engine Registry before a byte is written. A rebind onto an engine that does
not exist, or one that breaks the profile's sovereignty envelope, is refused
here exactly as it is refused there.

Binding is not offering
-----------------------
Attaching an engine to a tier does not put that tier in front of anyone. The
tier still has to be ENABLED, and its engine still has to pass all seven
governance states in the activation journal — see
:mod:`app.admin.activation_service`. Two separate decisions, two separate audit
lines. This module deliberately cannot admit an engine, and the activation
module deliberately cannot rebind one.

The catalogue version
---------------------
``run_mutation`` requires a strictly increasing catalogue version, so the
console computes the next patch version rather than asking an operator to
invent one. Requiring a human to type a semver in a form field is how you get
two people choosing the same one.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any

from app.engine_registry import get_engine_registry
from app.engine_registry.profiles import (
    PROFILES_PATH,
    LogicalProfileCatalogue,
    ProfileMutationAction,
    ProfileState,
)
from app.engine_registry.profiles_mutate import MutationCommandError, run_mutation

log = logging.getLogger(__name__)


class BindingAdminError(RuntimeError):
    """A binding change was refused. Carries no credential material."""


def _catalogue() -> LogicalProfileCatalogue:
    return LogicalProfileCatalogue.load(path=PROFILES_PATH)


def _next_version(current: str) -> str:
    """Bump the patch component. Monotonic by construction, not by convention."""
    parts = current.split(".")
    try:
        major, minor, patch = (int(p) for p in parts)
    except (ValueError, TypeError):
        raise BindingAdminError(f"catalogue version is not semver: {current!r}") from None
    return f"{major}.{minor}.{patch + 1}"


def list_bindings() -> dict[str, Any]:
    """Every tier, the engine behind it, and what else it could be bound to.

    ``candidate_engine_ids`` is the honest part. A console that offers every
    engine in the registry invites a rebind the governed path will refuse —
    sovereignty is checked at mutation time, so a local-only profile cannot
    take a cloud engine no matter what the dropdown shows. Filtering here means
    the form only ever offers choices that will actually be accepted.
    """
    catalogue = _catalogue()
    registry = get_engine_registry()

    engines_by_id = {e.engine_id: e for e in registry.snapshot.engines}
    out = []
    for profile in catalogue.snapshot.profiles:
        binding = profile.current_binding()
        primary = binding.primary_engine_id if binding else None
        engine = engines_by_id.get(primary) if primary else None

        candidates = []
        for candidate_id in engines_by_id:
            # Ask the catalogue itself whether the pairing is legal rather than
            # re-deriving the sovereignty rule here — a second copy of that rule
            # is a second opinion about what is permitted.
            # A refusal here is the ANSWER, not an error: it means this engine
            # is not a legal home for this identity (unknown, or outside its
            # sovereignty envelope). Nothing is logged because the loop runs
            # once per engine per page load and every rejection is expected.
            with contextlib.suppress(Exception):
                catalogue.apply_mutation(
                    _mutation(catalogue, profile.profile_id, candidate_id, ())
                )
                candidates.append(candidate_id)

        out.append(
            {
                "profile_id": profile.profile_id,
                "public_label": profile.public_label,
                "role": str(getattr(profile.role, "value", profile.role)),
                "state": str(getattr(profile.state, "value", profile.state)),
                "primary_engine_id": primary,
                "alternate_engine_ids": list(binding.alternate_engine_ids) if binding else [],
                "bound_model_id": engine.model_id if engine else None,
                "binding_version": profile.current_binding_version,
                "candidate_engine_ids": sorted(candidates),
            }
        )
    return {
        "schema_version": "1.0",
        "catalogue_version": catalogue.snapshot.catalogue_version,
        "revision": catalogue.snapshot.revision,
        "profiles": out,
    }


def _mutation(catalogue, profile_id: str, primary: str, alternates):
    from app.engine_registry.profiles_mutate import build_mutation

    return build_mutation(
        catalogue=catalogue,
        action=ProfileMutationAction.REBIND_PROFILE,
        next_version=_next_version(catalogue.snapshot.catalogue_version),
        audit_ref="console/probe",
        profile_id=profile_id,
        primary_engine_id=primary,
        alternate_engine_ids=alternates,
    )


def rebind(
    *,
    profile_id: str,
    primary_engine_id: str,
    alternate_engine_ids: list[str],
    actor: str,
    apply: bool,
) -> dict[str, Any]:
    """Point a tier at a different engine. ``apply=False`` previews the diff."""
    catalogue = _catalogue()
    try:
        result = run_mutation(
            path=PROFILES_PATH,
            action=ProfileMutationAction.REBIND_PROFILE,
            next_version=_next_version(catalogue.snapshot.catalogue_version),
            audit_ref=f"console/rebind/{actor}",
            profile_id=profile_id,
            primary_engine_id=primary_engine_id,
            alternate_engine_ids=tuple(alternate_engine_ids),
            state=None,
            apply=apply,
        )
    except MutationCommandError as exc:
        raise BindingAdminError(str(exc)) from None

    log.warning(
        "profile_binding_admin action=rebind profile_id=%s engine_id=%s actor=%s applied=%s",
        profile_id,
        primary_engine_id,
        actor,
        apply,
    )
    return result


def set_state(*, profile_id: str, state: str, actor: str, apply: bool) -> dict[str, Any]:
    """Enable or retire a tier. Separate from rebinding, deliberately.

    Attaching an engine and offering the tier to users are two decisions, and
    collapsing them is how a half-configured tier reaches production.
    """
    try:
        profile_state = ProfileState(state)
    except ValueError:
        legal = ", ".join(s.value for s in ProfileState)
        raise BindingAdminError(
            f"unknown profile state: {state!r} (expected one of {legal})"
        ) from None

    catalogue = _catalogue()
    try:
        result = run_mutation(
            path=PROFILES_PATH,
            action=ProfileMutationAction.SET_PROFILE_STATE,
            next_version=_next_version(catalogue.snapshot.catalogue_version),
            audit_ref=f"console/state/{actor}",
            profile_id=profile_id,
            primary_engine_id=None,
            alternate_engine_ids=(),
            state=profile_state,
            apply=apply,
        )
    except MutationCommandError as exc:
        raise BindingAdminError(str(exc)) from None

    log.warning(
        "profile_binding_admin action=set_state profile_id=%s state=%s actor=%s applied=%s",
        profile_id,
        profile_state.value,
        actor,
        apply,
    )
    return result


__all__ = ["BindingAdminError", "list_bindings", "rebind", "set_state"]
