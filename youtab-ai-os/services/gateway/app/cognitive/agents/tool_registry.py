"""Phase 6.5.3 — ToolRegistry session helpers + implementation.

Mirrors the Phase 6.5.2 RoleRegistry pattern: session-bound writers
+ readers + lazy auto-seed + tenancy ironclad via
:func:`assert_role_tenant_match` (the same helper from 6.5.2 works
for tool registry rows since both share the agents substrate
tenancy invariant).

Lazy auto-seed: first :meth:`ToolRegistry.list_tools` call on an
empty tenant catalog inserts the 15 v1 canonical tools + emits ONE
``cognitive_role_auto_seeded`` audit (re-uses the existing kind
since auto-seed is the same conceptual event whether for roles or
tools). Phase 7.M admin surface adds tenant-specific extensions
later.
"""
from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_ROLE_AUTO_SEEDED,
    COGNITIVE_TOOL_REGISTERED,
)
from app.cognitive.agents.models import (
    ToolCategory,
    ToolRegistration,
    ToolRiskClass,
)
from app.cognitive.agents.seed_tools import build_canonical_seed_tools
from app.cognitive.agents.writer import assert_role_tenant_match
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.cognitive_agent_models import AgentToolRegistryRow
from app.memory.models import MemoryAudit
from app.office.enums import WorkspaceCapability
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy.orm import Session

if TYPE_CHECKING:
    pass


_SOURCE_ID = re.compile(r"^[a-z][a-z0-9._-]{2,63}$")
_CREDENTIAL_NAME = re.compile(r"^[A-Z][A-Z0-9_]{2,63}$")
_ENTITY_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")


class ReadSourceRefused(ValueError):  # noqa: N818 - existing public refusal type
    """A registered read source cannot be admitted; never includes secrets."""


class ReadOperation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    path_template: str = Field(min_length=1, max_length=256)

    @field_validator("path_template")
    @classmethod
    def _safe_path(cls, value: str) -> str:
        if (not value.startswith("/") or "//" in value or "\\" in value
                or any(part in {".", ".."} for part in value.split("/"))
                or not re.fullmatch(r"/[A-Za-z0-9._/{}-]+", value)
                or value.count("{entity_id}") > 1
                or "{" in value.replace("{entity_id}", "")
                or "}" in value.replace("{entity_id}", "")):
            raise ValueError("invalid_read_path")
        return value


class ReadSourceBinding(BaseModel):
    """Validated, secret-free source facts in the existing tenant tool catalog."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    source_id: str
    version: str = Field(min_length=1, max_length=64)
    tenant_id: str = Field(min_length=1, max_length=64)
    workspace_id: str = Field(min_length=1, max_length=128)
    origin: str
    credential_env: str | None = None
    public_reference: Literal["ecb_daily_xml", "ecb_usd_csv", "apple_nl_iphone17", "iculture_nl_iphone17"] | None = None
    readback_tool_name: str | None = None
    enabled: bool = False
    operations: dict[str, ReadOperation] = Field(min_length=1, max_length=32)

    @field_validator("source_id")
    @classmethod
    def _source_id(cls, value: str) -> str:
        if not _SOURCE_ID.fullmatch(value):
            raise ValueError("invalid_source_id")
        return value

    @field_validator("version")
    @classmethod
    def _version(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value):
            raise ValueError("invalid_source_version")
        return value

    @field_validator("credential_env")
    @classmethod
    def _credential_name(cls, value: str | None) -> str | None:
        if value is not None and not _CREDENTIAL_NAME.fullmatch(value):
            raise ValueError("credential_reference_must_be_env_name")
        return value

    @field_validator("origin")
    @classmethod
    def _https_origin(cls, value: str) -> str:
        try:
            url = urlsplit(value)
            port = url.port
        except ValueError:
            raise ValueError("invalid_source_origin") from None
        if (url.scheme != "https" or not url.hostname or url.username or url.password
                or url.path or url.query or url.fragment or value != f"https://{url.netloc}"
                or not re.fullmatch(r"[A-Za-z0-9.-]+", url.hostname)
                or (port is not None and port < 1)):
            raise ValueError("invalid_source_origin")
        return value

    @model_validator(mode="after")
    def _operations(self) -> ReadSourceBinding:
        if self.public_reference in {"apple_nl_iphone17", "iculture_nl_iphone17"}:
            from app.security.registered_read_worker import (
                APPLE_NL_IPHONE17_OPERATION, APPLE_NL_IPHONE17_ORIGIN, APPLE_NL_IPHONE17_PATH,
                APPLE_NL_PRICE_ORACLE_ORIGIN, APPLE_NL_PRICE_ORACLE_PATH,
            )

            origin, path = ((APPLE_NL_IPHONE17_ORIGIN, APPLE_NL_IPHONE17_PATH)
                            if self.public_reference == "apple_nl_iphone17" else
                            (APPLE_NL_PRICE_ORACLE_ORIGIN, APPLE_NL_PRICE_ORACLE_PATH))
            if (self.credential_env is not None or self.origin != origin
                    or set(self.operations) != {APPLE_NL_IPHONE17_OPERATION}
                    or self.operations[APPLE_NL_IPHONE17_OPERATION].path_template != path):
                raise ValueError("public_reference_requires_exact_official_apple_contract")
        elif self.public_reference is not None:
            origins = {"ecb_daily_xml":"https://www.ecb.europa.eu", "ecb_usd_csv":"https://data-api.ecb.europa.eu"}
            paths = {"ecb_daily_xml":"/stats/eurofxref/eurofxref-daily.xml", "ecb_usd_csv":"/service/data/EXR/D.USD.EUR.SP00.A"}
            if (self.credential_env is not None or self.origin != origins[self.public_reference]
                    or set(self.operations) != {"finance.ecb-latest"}
                    or self.operations["finance.ecb-latest"].path_template != paths[self.public_reference]):
                raise ValueError("public_reference_requires_exact_official_ECB_contract")
        elif self.credential_env is None:
            raise ValueError("authenticated_source_requires_credential_reference")
        if any(not _SOURCE_ID.fullmatch(name) for name in self.operations):
            raise ValueError("invalid_read_operation_id")
        if self.readback_tool_name is not None and not _SOURCE_ID.fullmatch(self.readback_tool_name):
            raise ValueError("invalid_readback_tool_name")
        return self

    def path_for(self, operation_id: str, entity_id: str | None) -> str:
        operation = self.operations.get(operation_id)
        if operation is None:
            raise ReadSourceRefused("operation_not_registered")
        needs_entity = "{entity_id}" in operation.path_template
        if needs_entity != (entity_id is not None) or (
            entity_id is not None and (
                entity_id in {".", ".."} or not _ENTITY_ID.fullmatch(entity_id)
            )
        ):
            raise ReadSourceRefused("invalid_entity_id")
        return operation.path_template.replace("{entity_id}", entity_id or "")


def read_sources_share_credential(first: ReadSourceBinding, second: ReadSourceBinding) -> bool:
    # Public data has no shared secret. Both contracts still enforce distinct official
    # origins/formats; ordinary authenticated sources retain their original check.
    if first.public_reference is not None and second.public_reference is not None:
        return first.public_reference == second.public_reference
    return first.credential_env == second.credential_env


def get_read_source_in_session(
    db: Session, *, scope: TenantScope, tool_name: str, version: str
) -> ReadSourceBinding:
    """Load fresh catalog authority before each read, including revocation."""
    tool = get_tool_in_session(db, scope=scope, tool_name=tool_name)
    if tool is None or tool.category is not ToolCategory.NETWORK:
        raise ReadSourceRefused("read_source_not_registered")
    try:
        source = ReadSourceBinding.model_validate(tool.metadata["read_source"])
    except (KeyError, ValueError, TypeError):
        raise ReadSourceRefused("read_source_metadata_invalid") from None
    workspace = scope.workspace
    if (workspace is None or scope.user_id is None
            or workspace.tenant_id != scope.tenant_id
            or workspace.user_id != scope.user_id
            or WorkspaceCapability.READ_CONTENT not in workspace.capabilities
            or (source.tenant_id, source.workspace_id) != (
                scope.tenant_id, workspace.workspace_id
            )):
        raise ReadSourceRefused("read_source_scope_refused")
    if not source.enabled or source.version != version:
        raise ReadSourceRefused("read_source_revoked_or_version_mismatch")
    if source.public_reference is None and not os.environ.get(source.credential_env):
        raise ReadSourceRefused("read_source_credential_unavailable")
    return source


def _row_to_tool(row: AgentToolRegistryRow) -> ToolRegistration:
    """Rehydrate ORM row to Pydantic ToolRegistration."""
    return ToolRegistration(
        tool_id=row.tool_id,
        tenant_id=row.tenant_id,
        tool_name=row.tool_name,
        category=ToolCategory(row.category),
        sandbox_default=row.sandbox_default,
        risk_class=ToolRiskClass(row.risk_class),
        description=row.description,
        metadata=dict(row.metadata_ or {}),
    )


# ---------------------------------------------------------------------------
# Write helpers.
# ---------------------------------------------------------------------------


def insert_tool_in_session(
    db: Session,
    *,
    scope: TenantScope,
    tool: ToolRegistration,
) -> None:
    """Insert one AgentToolRegistryRow + audit row in one session."""
    assert_role_tenant_match(scope.tenant_id, tool.tenant_id)
    if "read_source" in tool.metadata:
        if tool.category is not ToolCategory.NETWORK:
            raise ReadSourceRefused("read_source_requires_network_tool")
        try:
            source = ReadSourceBinding.model_validate(tool.metadata["read_source"])
        except (ValueError, TypeError):
            raise ReadSourceRefused("read_source_metadata_invalid") from None
        if source.tenant_id != scope.tenant_id:
            raise ReadSourceRefused("read_source_tenant_mismatch")

    db.add(
        AgentToolRegistryRow(
            tool_id=tool.tool_id,
            tenant_id=tool.tenant_id,
            tool_name=tool.tool_name,
            category=(
                tool.category.value
                if hasattr(tool.category, "value")
                else str(tool.category)
            ),
            sandbox_default=tool.sandbox_default,
            risk_class=(
                tool.risk_class.value
                if hasattr(tool.risk_class, "value")
                else str(tool.risk_class)
            ),
            description=tool.description,
            metadata_=dict(tool.metadata or {}),
        )
    )

    db.add(
        MemoryAudit(
            tenant_id=tool.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_TOOL_REGISTERED,
            target_kind="agent_tool_registry",
            target_id=tool.tool_id,
            details={
                "tenant_id": tool.tenant_id,
                "tool_id": tool.tool_id,
                "tool_name": tool.tool_name,
                "category": (
                    tool.category.value
                    if hasattr(tool.category, "value")
                    else str(tool.category)
                ),
                "risk_class": (
                    tool.risk_class.value
                    if hasattr(tool.risk_class, "value")
                    else str(tool.risk_class)
                ),
                "sandbox_default": tool.sandbox_default,
            },
        )
    )


def ensure_canonical_tool_seed_in_session(
    db: Session,
    *,
    scope: TenantScope,
) -> int:
    """Insert the 15 v1 canonical tool catalog rows on empty-tenant.

    Returns the number inserted (0 if already seeded; 15 first call).
    Emits ONE ``cognitive_role_auto_seeded`` audit (re-uses kind)
    on actual seed; idempotent on subsequent calls.
    """
    existing = (
        db.query(AgentToolRegistryRow)
        .filter(AgentToolRegistryRow.tenant_id == scope.tenant_id)
        .count()
    )
    if existing > 0:
        return 0

    seeds = build_canonical_seed_tools(scope.tenant_id)
    for tool in seeds:
        insert_tool_in_session(db, scope=scope, tool=tool)

    db.add(
        MemoryAudit(
            tenant_id=scope.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_ROLE_AUTO_SEEDED,
            target_kind="agent_tool_registry",
            target_id=f"{scope.tenant_id}:canonical_tool_seed",
            details={
                "tenant_id": scope.tenant_id,
                "seeded_tool_count": len(seeds),
            },
        )
    )
    return len(seeds)


# ---------------------------------------------------------------------------
# Read helpers.
# ---------------------------------------------------------------------------


def list_tools_in_session(
    db: Session,
    *,
    scope: TenantScope,
    category: ToolCategory | None = None,
) -> list[ToolRegistration]:
    """Read all tool catalog rows for the tenant (optionally filtered by category)."""
    from app.cognitive.agents.limits import MAX_TOOLS_PER_TENANT

    q = db.query(AgentToolRegistryRow).filter(
        AgentToolRegistryRow.tenant_id == scope.tenant_id
    )
    if category is not None:
        q = q.filter(AgentToolRegistryRow.category == category.value)
    q = q.order_by(AgentToolRegistryRow.tool_name).limit(
        MAX_TOOLS_PER_TENANT
    )
    return [_row_to_tool(r) for r in q.all()]


def list_contextual_file_reads(db: Session, *, tenant_id: str, user_id: str, session_id: str):
    """Project currently admitted upload reads from the tenant catalog."""
    import json

    from app.db.file_models import FileRecord
    from app.files.routes import _file_analysis_version, _parse_analysis_query
    from app.office.authorization import resolve_business_read_scope
    from app.office.errors import WorkspaceAccessDeniedError

    principal = TenantScope(tenant_id=tenant_id, user_id=user_id, session_id=session_id)
    entries = []
    for tool in list_tools_in_session(db, scope=principal, category=ToolCategory.NETWORK):
        try:
            binding = ReadSourceBinding.model_validate(tool.metadata["read_source"])
            if not binding.readback_tool_name or not binding.source_id.startswith("upload-"):
                continue
            entity = binding.source_id.removeprefix("upload-")
            record = db.get(FileRecord, entity)
            if (record is None or record.org_id != tenant_id or record.user_id != user_id
                    or record.analysis_workspace_id != binding.workspace_id
                    or not record.analysis_sha256 or not record.analysis_query
                    or _file_analysis_version(record, binding.workspace_id) != binding.version):
                continue
            workspace = resolve_business_read_scope(db, principal_user_id=user_id,
                                                    workspace_locator=binding.workspace_id)
            scope = TenantScope(tenant_id=tenant_id, user_id=user_id, session_id=session_id, workspace=workspace)
            primary = get_read_source_in_session(db, scope=scope, tool_name=tool.tool_name, version=binding.version)
            oracle = get_read_source_in_session(db, scope=scope, tool_name=binding.readback_tool_name,
                                                version=binding.version)
            if (oracle.origin == primary.origin or oracle.source_id == primary.source_id
                    or oracle.readback_tool_name or read_sources_share_credential(primary, oracle)):
                continue
            query = _parse_analysis_query(json.loads(record.analysis_query))
            operation = getattr(query, "operation", "dataset.top-groups")
            base = f"/v1/files/{entity}/analysis/{binding.workspace_id}/{binding.version}"
            if (primary.path_for(operation, entity) != base + "/primary"
                    or oracle.path_for(operation, entity) != base + "/readback"):
                continue
        except (KeyError, ValueError, WorkspaceAccessDeniedError):
            continue
        entries.append((tool.tool_name, primary, entity, operation, query))
    return entries


def get_tool_in_session(
    db: Session,
    *,
    scope: TenantScope,
    tool_name: str,
) -> ToolRegistration | None:
    """Read one tool catalog row by tool_name; tenant-scoped."""
    row = (
        db.query(AgentToolRegistryRow)
        .filter(
            AgentToolRegistryRow.tenant_id == scope.tenant_id,
            AgentToolRegistryRow.tool_name == tool_name,
        )
        .one_or_none()
    )
    return _row_to_tool(row) if row is not None else None


# ---------------------------------------------------------------------------
# ToolRegistryImpl — protocol production binding.
# ---------------------------------------------------------------------------


class ToolRegistryImpl:
    """Production ToolRegistry."""

    def register_tool(
        self,
        tool: ToolRegistration,
        scope: TenantScope,
    ) -> None:
        from app.db.database import SessionLocal

        with SessionLocal() as db:
            insert_tool_in_session(db, scope=scope, tool=tool)
            db.commit()

    def get_tool(
        self,
        tool_name: str,
        scope: TenantScope,
    ) -> ToolRegistration | None:
        from app.db.database import SessionLocal

        with SessionLocal() as db:
            return get_tool_in_session(db, scope=scope, tool_name=tool_name)

    def list_tools(
        self,
        scope: TenantScope,
        *,
        category: ToolCategory | None = None,
    ) -> list[ToolRegistration]:
        from app.db.database import SessionLocal

        with SessionLocal() as db:
            seeded_count = ensure_canonical_tool_seed_in_session(
                db, scope=scope
            )
            if seeded_count > 0:
                db.commit()
            return list_tools_in_session(db, scope=scope, category=category)


__all__ = [
    "ReadOperation",
    "ReadSourceBinding",
    "ReadSourceRefused",
    "ToolRegistryImpl",
    "ensure_canonical_tool_seed_in_session",
    "get_read_source_in_session",
    "get_tool_in_session",
    "insert_tool_in_session",
    "list_tools_in_session",
]
