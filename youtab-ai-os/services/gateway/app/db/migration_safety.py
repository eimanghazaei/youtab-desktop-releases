"""Pure migration planning helpers for legacy VoiceCall task links.

This module intentionally has no SQLAlchemy or application imports so its
ownership and reversibility rules remain unit-testable in minimal environments.
"""

from collections.abc import Mapping, Sequence
from typing import Any

_RESERVED_PROVENANCE_KEYS = frozenset(
    {
        "legacy_agent_call_task_id",
        "legacy_duplicate_canonical_call_id",
        "legacy_duplicate_detached_by_revision",
        "legacy_original_provenance_was_json_null",
    }
)


def _provenance(value: object) -> tuple[dict[str, Any], bool]:
    if value is None:
        return {}, True
    if not isinstance(value, dict):
        raise RuntimeError("legacy call provenance is not an object")
    return dict(value), False


def validate_no_reserved_migration_provenance(
    calls: Sequence[Mapping[str, Any]],
) -> None:
    """Reject reserved migration markers anywhere in the pre-upgrade table."""
    for call in calls:
        provenance, _ = _provenance(call.get("provenance"))
        if _RESERVED_PROVENANCE_KEYS.intersection(provenance):
            raise RuntimeError("reserved migration provenance key already exists")


def plan_legacy_duplicate_detachments(
    *,
    calls: Sequence[Mapping[str, Any]],
    task_id: str,
    task_owner: tuple[str | None, str | None] | None,
    revision: str,
) -> list[dict[str, Any]]:
    """Plan safe detachments for calls ordered newest-first."""
    validate_no_reserved_migration_provenance(calls)
    if len(calls) < 2:
        return []

    owners = {(call.get("tenant_id"), call.get("user_id")) for call in calls}
    if len(owners) != 1:
        raise RuntimeError("legacy call/task ownership mismatch across duplicate calls")
    if task_owner is not None and owners != {task_owner}:
        raise RuntimeError("legacy call/task ownership mismatch with agent task")

    canonical_call_id = calls[0].get("id")
    if not canonical_call_id:
        raise RuntimeError("legacy canonical call is missing its id")

    updates: list[dict[str, Any]] = []
    for call in calls[1:]:
        call_id = call.get("id")
        if not call_id:
            raise RuntimeError("legacy duplicate call is missing its id")
        provenance, was_json_null = _provenance(call.get("provenance"))
        provenance.update(
            {
                "legacy_agent_call_task_id": task_id,
                "legacy_duplicate_canonical_call_id": canonical_call_id,
                "legacy_duplicate_detached_by_revision": revision,
                "legacy_original_provenance_was_json_null": was_json_null,
            }
        )
        updates.append(
            {
                "id": call_id,
                "agent_call_task_id": None,
                "provenance": provenance,
            }
        )
    return updates


def plan_legacy_duplicate_restore(
    *,
    call: Mapping[str, Any],
    revision: str,
) -> dict[str, Any] | None:
    """Plan an exact downgrade restore for one revision-marked call."""
    provenance, _ = _provenance(call.get("provenance"))
    marker_revision = provenance.get("legacy_duplicate_detached_by_revision")
    if marker_revision != revision:
        return None
    if call.get("agent_call_task_id") is not None:
        raise RuntimeError("legacy duplicate call is no longer detached")

    task_id = provenance.get("legacy_agent_call_task_id")
    canonical_call_id = provenance.get("legacy_duplicate_canonical_call_id")
    was_json_null = provenance.get("legacy_original_provenance_was_json_null")
    if not task_id or not canonical_call_id or not isinstance(was_json_null, bool):
        raise RuntimeError("legacy duplicate marker is incomplete")

    restored_provenance = dict(provenance)
    for key in _RESERVED_PROVENANCE_KEYS:
        restored_provenance.pop(key)
    if was_json_null:
        if restored_provenance:
            raise RuntimeError("JSON-null legacy provenance contains unexpected data")
        original_provenance: dict[str, Any] | None = None
    else:
        original_provenance = restored_provenance
    return {
        "id": call.get("id"),
        "agent_call_task_id": task_id,
        "provenance": original_provenance,
    }
