"""Fail-closed comparison of a registered read with an independent authority.

The caller must obtain ``readback`` from a separately governed, customer-declared
database view or read source. This comparator neither fetches nor authorizes it.
"""

from __future__ import annotations

import json
from hashlib import sha256

from app.cognitive.agents.tool_registry import ReadSourceBinding, read_sources_share_credential
from app.cognitive.protocols.tenant_scope import TenantScope
from app.office.enums import WorkspaceCapability

from .schemas import StructuredBusinessRead


def compare_business_read_postcondition(
    scope: TenantScope,
    request: StructuredBusinessRead,
    source: ReadSourceBinding,
    primary: dict,
    readback_source: ReadSourceBinding,
    readback: dict,
) -> tuple[bool, str]:
    """Return a verdict, never an authorization or a completed Brain outcome."""
    workspace = scope.workspace
    if (
        workspace is None or scope.user_id is None
        or bool(scope.session_id) == bool(scope.customer_key_id)
        or workspace.tenant_id != scope.tenant_id or workspace.user_id != scope.user_id
        or WorkspaceCapability.READ_CONTENT not in workspace.capabilities
        or workspace.workspace_id != request.workspace_id
        or source.tenant_id != scope.tenant_id
        or not source.enabled or not readback_source.enabled
        or source.source_id != request.source_id
        or source.version != request.source_version
        or readback_source.version != request.source_version
        or (source.tenant_id, source.workspace_id) != (readback_source.tenant_id, readback_source.workspace_id)
        or source.workspace_id != request.workspace_id
        or source.source_id == readback_source.source_id
        or source.origin == readback_source.origin
        or read_sources_share_credential(source,readback_source)
    ):
        return False, "independent_readback_authority_unavailable"
    try:
        source.path_for(request.operation_id, request.entity_id)
        readback_source.path_for(request.operation_id, request.entity_id)
    except ValueError:
        return False, "read_operation_not_registered"
    subject = {
        "tenant_id": source.tenant_id,
        "workspace_id": request.workspace_id,
        "source_id": request.source_id,
        "source_version": request.source_version,
        "operation_id": request.operation_id,
        "entity_id": request.entity_id,
    }
    if not isinstance(readback, dict) or readback.get("subject") != subject:
        return False, "readback_subject_mismatch"
    if not isinstance(primary, dict) or primary.get("verified") is not False:
        return False, "primary_receipt_invalid"
    observation = primary.get("observation")
    if not isinstance(observation, dict) or set(observation) != {"rows", "missing_fields"}:
        return False, "primary_observation_invalid"
    try:
        digest = sha256(json.dumps(observation, sort_keys=True, default=str).encode()).hexdigest()
        rows = observation["rows"]
        missing = observation["missing_fields"]
        expected_missing = sorted({key for row in rows for key, value in row.items() if value is None})
    except (AttributeError, TypeError, ValueError):
        return False, "primary_observation_invalid"
    if (
        not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows)
        or not all(isinstance(field, str) for field in missing)
        or missing != expected_missing
        or primary.get("source_receipt_sha256") != digest
    ):
        return False, "primary_observation_invalid"
    if readback.get("observation") != observation:
        return False, "independent_readback_mismatch"
    return True, "independent_readback_matches"
