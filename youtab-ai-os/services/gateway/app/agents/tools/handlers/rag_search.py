"""ADR-0047 — the ``rag.search`` handler (a real, safe canonical tool).

``rag.search`` is one of the 15 canonical seeds in the dormant registry
and one of the ``low`` risk-class, no-egress tools safe to bind first.
This handler is **not** a stub that returns canned text: its default
port runs :meth:`app.memory.bus.MemoryBus.recall` — the same retrieval
the ``research`` agent's ACL grants — inside the caller's tenant scope,
and returns real hits with real scores and provenance. Tests inject a
fake :class:`~app.agents.tools.base.RagSearchPort` so the identical
handler code runs without the vector store.

Input/output are Pydantic-validated; the handler never reaches the
network (retrieval is an internal DB/vector call) so its
:class:`~app.agents.tools.models.EgressPolicy` requires none.
"""

from __future__ import annotations

from typing import Any

from app.agents.tools.base import RagHit, RagSearchPort, ToolExecContext
from app.cognitive.protocols.tenant_scope import TenantScope
from pydantic import BaseModel, ConfigDict, Field

__all__ = ["RagSearchInput", "RagSearchOutput", "handle_rag_search"]


class RagSearchInput(BaseModel):
    """Validated arguments for ``rag.search``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(..., min_length=1, max_length=4096)
    limit: int = Field(default=8, ge=1, le=50)


class RagSearchOutput(BaseModel):
    """The tool's structured result."""

    model_config = ConfigDict(frozen=True)

    hits: list[dict[str, Any]]
    count: int


class _MemoryBusRagPort:
    """Default port — real retrieval via the memory bus.

    Imported lazily so ``app.agents.tools`` stays import-light for the
    pure-executor test subtree; the heavy memory stack is only touched
    when a real search actually runs.
    """

    async def search(self, *, scope: TenantScope, query: str, limit: int) -> list[RagHit]:
        from app.office.enums import WorkspaceKind
        if scope.workspace is not None and scope.workspace.workspace_kind is WorkspaceKind.ORGANIZATION:
            from starlette.concurrency import run_in_threadpool
            from app.rag.ingest import search_organization_sources
            return await run_in_threadpool(search_organization_sources,scope,query,limit)
        from app.memory.bus import get_memory_bus
        from app.memory.types import MemoryKind, MemoryScope, RecallQuery

        bus = get_memory_bus()
        result = await bus.recall(
            RecallQuery(
                scope=MemoryScope(
                    tenant_id=scope.tenant_id,
                    user_id=scope.user_id,
                    agent_id=scope.agent_id,
                    workspace=scope.workspace,
                ),
                query_text=query,
                kinds=[
                    MemoryKind.EPISODIC,
                    MemoryKind.SEMANTIC,
                    MemoryKind.REFLECTIVE,
                ],
                limit=limit,
            )
        )
        from starlette.concurrency import run_in_threadpool
        verified_sources = await run_in_threadpool(self._read_sources, scope, result.hits)
        return [RagHit(id=str(hit.id), score=float(hit.score),
            snippet=hit.content.strip().replace("\n", " ")[:200], kind=hit.kind.value,
            provenance={
                **{key: hit.provenance[key] for key in (
                    "surface", "source_file_id", "source_sha256", "source_workspace_id",
                    "source_version", "source_offset_start", "source_offset_end") if key in hit.provenance},
                **verified_sources[str(hit.id)],
                "source_ids": [str(hit.id)], "retrieval_only": True,
                "requires_source_readback": True})
            for hit in result.hits if str(hit.id) in verified_sources]

    @staticmethod
    def _read_sources(scope, hits):
        from app.db.database import SessionLocal
        from app.files.routes import validate_rag_source_readback
        from fastapi import HTTPException
        valid = {}
        with SessionLocal() as database:
            for hit in hits:
                # Legacy explicit text Memory has no original upload. Never
                # invent a source-readback receipt for it.
                if not any(key.startswith("source_file") for key in hit.provenance):
                    valid[str(hit.id)] = {}
                    continue
                try:
                    valid[str(hit.id)] = validate_rag_source_readback(database,
                        scope=scope, memory_id=hit.id, provenance=hit.provenance)
                except HTTPException as exc:
                    if exc.status_code not in {403,404,409}:raise
        return valid



def default_rag_port() -> RagSearchPort:
    return _MemoryBusRagPort()


async def handle_rag_search(ctx: ToolExecContext) -> dict[str, Any]:
    """Run a scoped retrieval and return validated, non-sensitive hits."""
    args = RagSearchInput.model_validate(dict(ctx.arguments))
    port = ctx.rag_port or default_rag_port()
    hits = await port.search(scope=ctx.scope, query=args.query, limit=args.limit)
    output = RagSearchOutput(
        hits=[
            {
                "id": h.id,
                "score": h.score,
                "snippet": h.snippet,
                "kind": h.kind,
                "provenance": dict(h.provenance),
            }
            for h in hits
        ],
        count=len(hits),
    )
    return output.model_dump()


def registered_document_query(database, *, scope, request):
    """Resolve a RAG query from the same authorized registered source version.

    Chat consumes the existing tool/source port; it does not interpret upload
    routes, document formats, stored JSON or Knowledge ownership itself.
    """
    from app.files.routes import _owned_file,_file_analysis_version,_analysis_scope,DocumentSearchQuery
    from app.cognitive.agents.tool_registry import ReadSourceRefused
    if scope.workspace is None:raise ReadSourceRefused("rag_workspace_required")
    user={"tenant_id":scope.tenant_id,"user_id":scope.user_id}
    if _analysis_scope(database,user,request.workspace_id)!=scope.workspace:
        raise ReadSourceRefused("rag_workspace_not_current")
    record=_owned_file(database,file_id=request.entity_id,user=user)
    if (record.analysis_workspace_id!=request.workspace_id or not record.approved_for_rag
            or _file_analysis_version(record,request.workspace_id)!=request.source_version):
        raise ReadSourceRefused("rag_source_binding_required")
    return DocumentSearchQuery.model_validate_json(record.analysis_query).query
