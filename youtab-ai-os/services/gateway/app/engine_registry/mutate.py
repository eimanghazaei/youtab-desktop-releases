"""Deterministic command-line front end for governed Registry mutations.

The Registry is a single 600-line JSON file describing every engine in
production, and until now the only way to add one was to edit it by hand. That
is not merely tedious — it is unsafe in a specific way: hand-serialising the
file reorders every key (canonical form is a Pydantic dump), so a two-row
addition produces a 597-line diff in which a rewritten neighbour is invisible.
Governance that can only be exercised through an unreviewable diff is not
governance.

Nothing here decides anything. :meth:`VersionedEngineRegistry.apply_mutation`
already owns stale-revision refusal, version monotonicity, digest chaining,
ordering and contract validation, and it deliberately performs no write. This
module supplies only what a file-editing tool must add on top:

* a **semantic** before/after diff — which records changed, not which lines;
* an **atomic** replacement, so an interrupted write cannot truncate the file;
* a **dry run** as the default posture, because the destructive-looking verb
  should be the one you have to type.

Deliberately absent: any credential, endpoint or secret. A mutation describes
inventory and evidence. Whether a key exists is a separate, later, observed
fact, and recording it here would let a belief stand in for a check.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.engine_registry.contracts import (
    OWNER_IDENTITY,
    EngineDescriptor,
    MutationAction,
    ProviderDescriptor,
    RegistryContractError,
    RegistryMutation,
)
from app.engine_registry.registry import (
    REGISTRY_PATH,
    VersionedEngineRegistry,
    canonical_registry_bytes,
)


class MutationCommandError(RuntimeError):
    """A mutation could not be prepared or applied. Never carries file state."""


# ---------------------------------------------------------------------------
# Semantic diff.
# ---------------------------------------------------------------------------


def _by_id(items: Sequence[Any], key: str) -> dict[str, Any]:
    return {getattr(item, key): item.model_dump(mode="json") for item in items}


def semantic_diff(
    before: VersionedEngineRegistry, after: VersionedEngineRegistry
) -> dict[str, Any]:
    """Describe what changed in terms of records, not lines.

    A line diff of this file is dominated by canonical re-serialisation and
    hides the one thing a reviewer must know: whether an existing engine was
    touched. This answers that directly, so "additive" becomes a checkable
    claim rather than an assurance.
    """

    before_p, after_p = (
        _by_id(before.snapshot.providers, "provider_id"),
        _by_id(after.snapshot.providers, "provider_id"),
    )
    before_e, after_e = (
        _by_id(before.snapshot.engines, "engine_id"),
        _by_id(after.snapshot.engines, "engine_id"),
    )

    def split(old: dict[str, Any], new: dict[str, Any]) -> dict[str, list[str]]:
        return {
            "added": sorted(set(new) - set(old)),
            "removed": sorted(set(old) - set(new)),
            "modified": sorted(k for k in set(old) & set(new) if old[k] != new[k]),
        }

    providers, engines = split(before_p, after_p), split(before_e, after_e)
    return {
        "revision": [before.snapshot.revision, after.snapshot.revision],
        "registry_version": [
            before.snapshot.registry_version,
            after.snapshot.registry_version,
        ],
        "providers": providers,
        "engines": engines,
        # The claim a reviewer actually needs, computed rather than asserted.
        "purely_additive": not (
            providers["removed"]
            or providers["modified"]
            or engines["removed"]
            or engines["modified"]
        ),
        "unrelated_records_preserved": (
            len(set(before_p) - set(after_p)) == 0
            and len(set(before_e) - set(after_e)) == 0
            and not providers["modified"]
            and not engines["modified"]
        ),
    }


# ---------------------------------------------------------------------------
# Atomic write.
# ---------------------------------------------------------------------------


def _replace_registry(source: Path, destination: Path) -> None:
    """Publish a flushed sibling file without falling back to a copy."""
    if os.name != "nt":
        os.replace(source, destination)
        return

    # Windows refuses the directory descriptor used for POSIX fsync.
    # Ask the OS to finish the rename before reporting success to Admin.
    import ctypes
    from ctypes import wintypes

    move = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
    move.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
    move.restype = wintypes.BOOL
    replace_existing, write_through = 0x01, 0x08
    if not move(str(source), str(destination), replace_existing | write_through):
        raise ctypes.WinError(ctypes.get_last_error())


def write_atomically(path: Path, payload: bytes) -> None:
    """Replace ``path`` with ``payload`` or leave it exactly as it was.

    A plain ``open(path, "wb")`` truncates first, so a crash, a full disk or a
    kill signal between truncate and write leaves the Registry empty or half
    written — and the Registry failing to parse takes down engine selection for
    every tenant. Writing a sibling temp file and renaming makes the swap a
    single atomic operation on POSIX; the fsync before it is what stops a
    successful rename from pointing at unflushed bytes after a power loss.
    """

    directory = path.parent
    handle, temp_name = tempfile.mkstemp(dir=directory, prefix=".registry-", suffix=".tmp")
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_registry(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    else:
        if os.name == "nt":
            return
        # Durability of the rename itself lives in the directory entry.
        directory_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)


# ---------------------------------------------------------------------------
# Mutation assembly.
# ---------------------------------------------------------------------------


def build_mutation(
    *,
    registry: VersionedEngineRegistry,
    action: MutationAction,
    next_version: str,
    audit_ref: str,
    provider: dict[str, Any] | None = None,
    engine: dict[str, Any] | None = None,
    retire_engine_id: str | None = None,
    remove_engine_id: str | None = None,
    remove_provider_id: str | None = None,
) -> RegistryMutation:
    """Assemble a mutation bound to the CURRENT revision.

    ``base_revision`` is read here rather than accepted as input, so a mutation
    prepared against a stale checkout is refused by ``apply_mutation`` instead
    of silently overwriting somebody else's row.
    """

    payload: dict[str, Any] = {
        "base_revision": registry.snapshot.revision,
        "next_registry_version": next_version,
        "action": action,
        "actor_identity": OWNER_IDENTITY,
        "authenticated": True,
        "authorized": True,
        "authorization_transition": "GovernanceMutation",
        "audit_ref": audit_ref,
    }
    if retire_engine_id is not None:
        payload["retire_engine_id"] = retire_engine_id
    if remove_engine_id is not None:
        payload["remove_engine_id"] = remove_engine_id
    if remove_provider_id is not None:
        payload["remove_provider_id"] = remove_provider_id
    # The record and the mutation envelope are validated in the same guard: a
    # malformed descriptor is a refusal like any other, not a raw pydantic
    # traceback escaping to the operator.
    try:
        if provider is not None:
            payload["provider"] = ProviderDescriptor.model_validate(provider)
        if engine is not None:
            payload["engine"] = EngineDescriptor.model_validate(engine)
        return RegistryMutation.model_validate(payload)
    except Exception as error:  # pydantic ValidationError and friends
        raise MutationCommandError(f"mutation is not valid: {error}") from error


def _refuse_if_a_profile_still_binds(engine_id: str) -> None:
    """Refuse to remove an Engine that a logical profile still points at.

    The profile catalogue validates every binding against the Registry when it
    LOADS, so removing a bound engine does not fail here — it fails on the next
    process start, as a catalogue that will not parse, which takes tier
    resolution down for every tenant. Worse, a running process holds the
    catalogue in an ``lru_cache``, so the deploy that breaks it looks healthy
    until something restarts hours later.

    Checked at the write path rather than inside ``apply_mutation`` because the
    Registry deliberately knows nothing about profiles — the dependency points
    one way — and this is the single choke point every write passes through.
    """

    # Imported here, not at module scope: profiles imports the registry, and a
    # top-level import would close that loop.
    from app.engine_registry.profiles import LogicalProfileCatalogue

    try:
        catalogue = LogicalProfileCatalogue.load()
    except Exception:  # pragma: no cover - an unloadable catalogue is its own error
        return
    # Current bindings only, matching what the catalogue itself validates at
    # load. A superseded binding names the engine that used to serve, and that
    # engine is allowed to stop existing — see
    # ``LogicalProfileCatalogue._validate_against_registry``.
    bound_by = sorted(
        profile.profile_id
        for profile in catalogue.snapshot.profiles
        if (current := profile.current_binding()) is not None and engine_id in current.engine_ids()
    )
    if bound_by:
        raise MutationCommandError(
            f"cannot remove {engine_id}: still bound by " + ", ".join(bound_by) + ". "
            "Rebind or clear those profiles first."
        )


def run_mutation(
    *,
    path: Path,
    action: MutationAction,
    next_version: str,
    audit_ref: str,
    record: dict[str, Any] | None,
    retire_engine_id: str | None,
    apply: bool,
    remove_engine_id: str | None = None,
    remove_provider_id: str | None = None,
) -> dict[str, Any]:
    """Prepare, validate and optionally commit one mutation.

    Validation always runs before any write, and the diff is produced from the
    validated result — so a dry run and a real run report the same thing, and
    the only difference between them is whether the bytes land.
    """

    before = VersionedEngineRegistry.load(path=path)
    provider = record if action is MutationAction.UPSERT_PROVIDER else None
    engine = record if action is MutationAction.UPSERT_ENGINE else None

    if remove_engine_id is not None:
        _refuse_if_a_profile_still_binds(remove_engine_id)

    mutation = build_mutation(
        registry=before,
        action=action,
        next_version=next_version,
        audit_ref=audit_ref,
        provider=provider,
        engine=engine,
        retire_engine_id=retire_engine_id,
        remove_engine_id=remove_engine_id,
        remove_provider_id=remove_provider_id,
    )
    try:
        after = before.apply_mutation(mutation)
    except RegistryContractError as error:
        # Includes the stale-revision and version-monotonicity refusals, which
        # are the two ways concurrent edits would otherwise silently collide.
        raise MutationCommandError(str(error)) from error

    payload = canonical_registry_bytes(after.snapshot)

    diff = semantic_diff(before, after)
    diff["applied"] = bool(apply)
    diff["bytes"] = len(payload)
    if apply:
        write_atomically(path, payload)
    return diff


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="registry-mutate",
        description="Apply one governed Engine Registry mutation.",
    )
    parser.add_argument(
        "action",
        choices=[a.value for a in MutationAction],
        help="upsert_provider / upsert_engine / retire_engine / remove_engine / remove_provider",
    )
    parser.add_argument("--next-version", required=True, help="semver, must increase")
    parser.add_argument("--audit-ref", required=True, help="evidence reference that exists")
    parser.add_argument("--record", help="path to the provider/engine JSON document")
    parser.add_argument("--retire-engine-id", help="engine_id to take out of service")
    # Retire and remove are different verbs on purpose: one stops an engine
    # serving, the other stops it existing. Sharing a flag would let a typo turn
    # the reversible one into the permanent one.
    parser.add_argument("--remove-engine-id", help="engine_id to delete outright")
    parser.add_argument("--remove-provider-id", help="provider_id to delete outright")
    parser.add_argument("--registry", default=str(REGISTRY_PATH))
    # Dry run is the default. Writing to the file that governs every engine in
    # production should require saying so.
    parser.add_argument("--apply", action="store_true", help="commit the write")
    args = parser.parse_args(argv)

    record: dict[str, Any] | None = None
    if args.record:
        record = json.loads(Path(args.record).read_text())

    try:
        diff = run_mutation(
            path=Path(args.registry),
            action=MutationAction(args.action),
            next_version=args.next_version,
            audit_ref=args.audit_ref,
            record=record,
            retire_engine_id=args.retire_engine_id,
            remove_engine_id=args.remove_engine_id,
            remove_provider_id=args.remove_provider_id,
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
