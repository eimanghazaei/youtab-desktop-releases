"""Command-line front end for governed logical-profile binding changes.

The sibling of :mod:`app.engine_registry.mutate`, and for the same reason. The
Registry gained a mutation command because hand-editing a canonical JSON file
produces a diff in which a rewritten neighbour is invisible; the profile
catalogue has exactly that shape, so it inherits exactly that hazard. Binding a
new engine to ``Amour v0.3`` must not be an operation whose review consists of
scrolling past six hundred re-serialised lines.

Nothing here decides anything.
:meth:`LogicalProfileCatalogue.apply_mutation` already owns stale-revision
refusal, version monotonicity, digest chaining, ordering, contract validation
and the Registry cross-check, and it deliberately performs no write. This module
adds only what a file-editing tool must:

* a **semantic** before/after diff — which profile moved, from which engine to
  which, not which lines changed;
* an **atomic** replacement, reusing the Registry command's writer rather than
  reimplementing fsync ordering a second time and getting it subtly different;
* a **dry run** as the default posture.

Deliberately absent: any credential, endpoint or provider configuration. A
binding names an ``engine_id`` that the Engine Registry already describes. If
the engine is not there, this refuses — it cannot invent one, which is what
keeps the Registry the only inventory authority.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.engine_registry.contracts import OWNER_IDENTITY
from app.engine_registry.mutate import MutationCommandError, write_atomically
from app.engine_registry.profiles import (
    PROFILES_PATH,
    BindingContractError,
    LogicalProfile,
    LogicalProfileCatalogue,
    ProfileMutation,
    ProfileMutationAction,
    ProfileState,
    canonical_profiles_bytes,
)


def _binding_summary(profile: LogicalProfile) -> dict[str, Any]:
    """What a reviewer needs about one identity, with no line noise."""

    binding = profile.current_binding()
    return {
        "public_label": profile.public_label,
        "state": profile.state.value,
        "binding_version": profile.current_binding_version,
        "primary_engine_id": binding.primary_engine_id if binding else None,
        "alternate_engine_ids": list(binding.alternate_engine_ids) if binding else [],
    }


def semantic_diff(
    before: LogicalProfileCatalogue, after: LogicalProfileCatalogue
) -> dict[str, Any]:
    """Describe what changed in terms of identities and engines, not lines.

    ``public_identity_preserved`` is the claim this whole architecture rests
    on, so it is computed and reported rather than asserted in a commit
    message: a rebind that silently renamed a tier would show up here as a
    false, on every run, before the write happens.
    """

    before_p = {p.profile_id: p for p in before.snapshot.profiles}
    after_p = {p.profile_id: p for p in after.snapshot.profiles}
    changed = {
        pid: {
            "before": _binding_summary(before_p[pid]),
            "after": _binding_summary(after_p[pid]),
        }
        for pid in sorted(set(before_p) & set(after_p))
        if _binding_summary(before_p[pid]) != _binding_summary(after_p[pid])
    }
    return {
        "revision": [before.snapshot.revision, after.snapshot.revision],
        "catalogue_version": [
            before.snapshot.catalogue_version,
            after.snapshot.catalogue_version,
        ],
        "profiles_added": sorted(set(after_p) - set(before_p)),
        "profiles_removed": sorted(set(before_p) - set(after_p)),
        "profiles_changed": changed,
        # The invariant the contract exists to protect, checked rather than
        # promised: an engine may move, a public name may not.
        "public_identity_preserved": all(
            before_p[pid].public_label == after_p[pid].public_label
            and before_p[pid].display_name == after_p[pid].display_name
            and before_p[pid].display_version == after_p[pid].display_version
            for pid in set(before_p) & set(after_p)
        )
        and not set(before_p) - set(after_p),
        "registry_unchanged": True,
    }


def build_mutation(
    *,
    catalogue: LogicalProfileCatalogue,
    action: ProfileMutationAction,
    next_version: str,
    audit_ref: str,
    profile_id: str,
    primary_engine_id: str | None = None,
    alternate_engine_ids: Sequence[str] = (),
    state: ProfileState | None = None,
) -> ProfileMutation:
    """Assemble a mutation bound to the CURRENT revision.

    ``base_revision`` is read here rather than accepted as input, so a change
    prepared against a stale checkout is refused instead of silently
    overwriting somebody else's binding.
    """

    payload: dict[str, Any] = {
        "base_revision": catalogue.snapshot.revision,
        "next_catalogue_version": next_version,
        "action": action,
        "actor_identity": OWNER_IDENTITY,
        "authenticated": True,
        "authorized": True,
        "authorization_transition": "GovernanceMutation",
        "audit_ref": audit_ref,
        "profile_id": profile_id,
    }
    if primary_engine_id is not None:
        payload["primary_engine_id"] = primary_engine_id
    if alternate_engine_ids:
        payload["alternate_engine_ids"] = tuple(alternate_engine_ids)
    if state is not None:
        payload["state"] = state
    try:
        return ProfileMutation.model_validate(payload)
    except Exception as error:  # pydantic ValidationError and friends
        raise MutationCommandError(f"mutation is not valid: {error}") from error


def run_mutation(
    *,
    path: Path,
    action: ProfileMutationAction,
    next_version: str,
    audit_ref: str,
    profile_id: str,
    primary_engine_id: str | None,
    alternate_engine_ids: Sequence[str],
    state: ProfileState | None,
    apply: bool,
) -> dict[str, Any]:
    """Prepare, validate and optionally commit one binding change.

    Validation always runs before any write and the diff is produced from the
    validated result, so a dry run and a real run report the same thing and the
    only difference between them is whether the bytes land.
    """

    before = LogicalProfileCatalogue.load(path=path)
    mutation = build_mutation(
        catalogue=before,
        action=action,
        next_version=next_version,
        audit_ref=audit_ref,
        profile_id=profile_id,
        primary_engine_id=primary_engine_id,
        alternate_engine_ids=alternate_engine_ids,
        state=state,
    )
    try:
        after = before.apply_mutation(mutation)
    except BindingContractError as error:
        # Includes stale-revision, version-monotonicity, unknown-engine and
        # sovereignty refusals — every way a binding change can be wrong.
        raise MutationCommandError(str(error)) from error

    payload = canonical_profiles_bytes(after.snapshot)
    diff = semantic_diff(before, after)
    diff["applied"] = bool(apply)
    diff["bytes"] = len(payload)
    if apply:
        write_atomically(path, payload)
    return diff


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="profile-bindings",
        description="Apply one governed logical-profile binding change.",
    )
    parser.add_argument(
        "action",
        choices=[a.value for a in ProfileMutationAction],
        help="rebind_profile / rollback_profile / set_profile_state",
    )
    parser.add_argument("--profile-id", required=True)
    parser.add_argument("--next-version", required=True, help="semver, must increase")
    parser.add_argument("--audit-ref", required=True, help="evidence reference that exists")
    parser.add_argument("--primary-engine-id", help="rebind: the engine to bind")
    parser.add_argument(
        "--alternate-engine-id",
        action="append",
        default=[],
        help="rebind: an eligible alternative (repeatable)",
    )
    parser.add_argument(
        "--state",
        choices=[s.value for s in ProfileState],
        help="set_profile_state: whether the identity is offered",
    )
    parser.add_argument("--catalogue", default=str(PROFILES_PATH))
    # Dry run is the default, as with the Registry command: writing to the file
    # that names every public tier should require saying so.
    parser.add_argument("--apply", action="store_true", help="commit the write")
    args = parser.parse_args(argv)

    try:
        diff = run_mutation(
            path=Path(args.catalogue),
            action=ProfileMutationAction(args.action),
            next_version=args.next_version,
            audit_ref=args.audit_ref,
            profile_id=args.profile_id,
            primary_engine_id=args.primary_engine_id,
            alternate_engine_ids=args.alternate_engine_id,
            state=ProfileState(args.state) if args.state else None,
            apply=args.apply,
        )
    except MutationCommandError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1

    print(json.dumps(diff, indent=2))
    if not diff["applied"]:
        print("\ndry run — nothing written. Re-run with --apply to commit.", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
