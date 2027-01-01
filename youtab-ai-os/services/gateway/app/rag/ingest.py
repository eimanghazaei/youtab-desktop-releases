"""Governed RAG ingestion.

PostgreSQL Memory is durable truth.  Vector and future graph stores are
rebuildable projections and therefore never receive request content directly.
"""

from __future__ import annotations

from uuid import uuid4
import re

from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.bus import MemoryBus, get_memory_bus
from app.memory.types import EventSource, MemoryEvent, MemoryKind, MemoryScope
from app.office.scope import WorkspaceScope


async def ingest_document(
    tenant_id: str,
    user_id: str,
    text: str,
    *,
    workspace: WorkspaceScope,
    bus: MemoryBus | None = None,
    source_reference: dict[str, str] | None = None,
) -> dict[str, object]:
    """Persist a document through the governed durable-Memory boundary.

    A document is deliberately one canonical record.  Provider-specific
    chunking belongs to a projection and must retain offsets back to this
    source; splitting here used to create independent Qdrant authorities that
    could neither be traced nor tombstoned as one document.
    """

    source_reference = dict(source_reference or {})
    if source_reference:
        allowed = {"source_file_id", "source_sha256", "source_workspace_id", "source_version"}
        if (set(source_reference) != allowed
                or source_reference["source_workspace_id"] != workspace.workspace_id
                or not re.fullmatch(r"[a-f0-9]{64}", source_reference["source_sha256"])
                or not re.fullmatch(r"[a-f0-9]{64}", source_reference["source_version"])
                or not re.fullmatch(r"[A-Za-z0-9-]{1,128}", source_reference["source_file_id"])):
            raise ValueError("RAG source reference does not match the authorized source")
    correlation_id = str(uuid4())
    event = MemoryEvent(
        scope=MemoryScope(
            tenant_id=tenant_id,
            user_id=user_id,
            workspace=workspace,
        ),
        authority=personal_write_authority(
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=None,
            operation=MemoryOperation.WRITE,
            purpose=MemoryPurpose.PERSONAL_CONTINUITY,
            consent_basis=MemoryConsentBasis.EXPLICIT_USER_ACTION,
            retention_class=MemoryRetentionClass.SOURCE_BOUNDED if source_reference else MemoryRetentionClass.USER_MANAGED,
            source_surface="rag_ingest_api",
            correlation_id=correlation_id,
            workspace=workspace,
        ),
        kind=MemoryKind.EPISODIC,
        source=EventSource.USER_ASSERTION,
        content=text,
        confidence=0.5,
        tags=["rag_document"] + (["source_file:" + source_reference["source_file_id"]] if source_reference else []),
        provenance={
            "surface": "rag_ingest_api",
            "content_trust": "unverified_user_input",
            "projection_contract": "durable-truth-v1",
            "source_offset_start": 0,
            "source_offset_end": len(text),
            **source_reference,
        },
    )
    outcome = await (bus or get_memory_bus()).remember(event)
    if outcome.dropped:
        # Explicit ingestion is a persistence request; a success receipt for a
        # selective-write refusal would be a false durable-ingest claim.
        raise RuntimeError("governed RAG document was not persisted")
    return {
        "chunks_indexed": 0,
        "canonical_sources_persisted": 1,
        "memory_id": str(outcome.ref.id),
        "canonical_kind": outcome.ref.kind.value,
        "vector_projection": "pending_outbox" if outcome.embedded else "not_applicable",
        "graph_projection": "deferred_wp13",
        "continuation": None,
    }


# Organization documents use the EXISTING Knowledge domain/vector/graph ports.
# They never acquire personal Memory authority or a second agent/runtime.
def _organization_source_context(database, user, record, *, write=False):
    from app.files.routes import _analysis_scope, _source_rag_scope, _file_analysis_version
    from app.office.models import WorkspaceRecord
    from app.knowledge.domains import KnowledgeDomainScope,DomainOwnerType,new_domain,RetentionClass
    from app.knowledge.authority import PostgresDomainStore,PostgresGrantStore,PostgresAuditSink,KnowledgeAuthority
    from app.memory.embedding.registry import active_engine
    from hashlib import sha256
    from fastapi import HTTPException
    workspace=(_source_rag_scope(database,user,record.analysis_workspace_id) if write
        else _analysis_scope(database,user,record.analysis_workspace_id))
    if write:
        from app.security.effect_kill_switch import require_effect_execution_enabled
        require_effect_execution_enabled(database)
    row=database.get(WorkspaceRecord,workspace.workspace_id)
    if row is None or not row.organization_id:raise HTTPException(404,"organization_workspace_required")
    principal=KnowledgeDomainScope(owner_type=DomainOwnerType.SIMORGH,tenant_id=workspace.tenant_id,
        organization_id=row.organization_id,user_id=workspace.user_id,project_id=workspace.workspace_id)
    domains=PostgresDomainStore(principal=principal)
    authority=KnowledgeAuthority(domains=domains,grants=PostgresGrantStore(principal=principal),
        audit=PostgresAuditSink(principal=principal))
    version=_file_analysis_version(record,workspace.workspace_id)
    domain=new_domain(principal,label="file-"+sha256((record.id+version).encode()).hexdigest()[:32],
        embedding_space=active_engine().descriptor.space_id,retention_class=RetentionClass.USER_MANAGED,
        provenance={"source_file_id":record.id,"source_sha256":record.analysis_sha256,
            "source_workspace_id":workspace.workspace_id,"source_version":version,
            "content_trust":"unverified_owned_document"})
    return workspace,principal,domains,authority,domain


def organization_source_text(record, raw, *, expected_sha256=None, query_options=None, artifact_override=None):
    import hashlib,json
    from app.files.routes import _file_format,_extraction_digest
    from app.files.content_extraction import document_source_text
    if hashlib.sha256(raw).hexdigest()!=(expected_sha256 or record.analysis_sha256):
        raise ValueError("source version mismatch")
    if record.analysis_extraction_sha256 or artifact_override:
        artifact=artifact_override or record.document_extraction
        if (not artifact or not artifact_override and _extraction_digest(artifact)!=record.analysis_extraction_sha256
                or artifact.get("source_sha256")!=(expected_sha256 or record.analysis_sha256)
                or artifact.get("receipt",{}).get("status")!="completed"
                or hashlib.sha256(artifact.get("markdown","").encode()).hexdigest()
                    !=artifact.get("receipt",{}).get("markdown_sha256")):
            raise ValueError("source extraction integrity mismatch")
        return artifact["markdown"]
    options=query_options if query_options is not None else json.loads(record.analysis_query) if record.analysis_query else {}
    return document_source_text(raw,data_format=_file_format(record),sheet=options.get("sheet"),
        delimiter=options.get("delimiter",","))


def ingest_organization_source(database, user, record, raw):
    from app.memory.embeddings import get_embedding_provider
    from app.knowledge.graph_store import PostgresGraphStore,GraphScope,GraphNode
    from app.knowledge.vector_domain import QdrantVectorDomainStore,VectorItem
    from app.office.enums import WorkspaceCapability
    from fastapi import HTTPException
    workspace,principal,domains,authority,domain=_organization_source_context(database,user,record,write=True)
    if WorkspaceCapability.WRITE_CONTENT not in workspace.capabilities:raise HTTPException(403,"workspace_write_required")
    text=organization_source_text(record,raw)
    embed=get_embedding_provider()
    if not embed.is_semantic or not hasattr(embed,"source_spans"):
        raise HTTPException(503,"local_semantic_source_tokenizer_required")
    from app.files.attachment_ocr import document_capacity
    with document_capacity():
        spans=embed.source_spans(text)
        chunks=[text[a:b] for a,b in spans]
        vectors=embed.embed(chunks)
    if len(vectors)!=len(spans):raise ValueError("source embedding incomplete")
    # Office is freshly rechecked after expensive work, before effects.
    current,*_=_organization_source_context(database,user,record,write=True)
    if current!=workspace:raise HTTPException(409,"workspace_authority_changed")
    domains.register_owned(domain)
    graph=PostgresGraphStore(principal=principal)
    graph.upsert_node(GraphScope(domain.graph_namespace,workspace.tenant_id,domain.domain_id),
        GraphNode(node_key=record.id,kind="uploaded_document",content=text,
            attributes={"text_basis":"canonical_native_or_pinned_parse"},provenance=domain.provenance,confidence="unverified"))
    vectors_store=QdrantVectorDomainStore(authority=authority)
    try:
        result=vectors_store.upsert(principal,domain,[VectorItem(
            source_id=f"{record.id}:{a}:{b}",content=content,vector=vector,
            provenance={**domain.provenance,"source_offset_start":a,"source_offset_end":b})
            for (a,b),content,vector in zip(spans,chunks,vectors,strict=True)],dim=embed.dim)
    finally:vectors_store._client.close()
    from app.knowledge.authority import AuditEvent
    authority.record(AuditEvent(action="source_document_indexed",decision="ok",tenant_id=workspace.tenant_id,
        source_domain_id=domain.domain_id,detail={"chunks":result.written+result.deduplicated,"source_sha256":record.analysis_sha256}))
    return {"knowledge_domain_id":domain.domain_id,"chunks_indexed":result.written+result.deduplicated,
        "canonical_sources_persisted":1,"rag_status":"organization_source_indexed",
        "source_version":domain.provenance["source_version"]}


def search_organization_sources(scope, query, limit):
    import hashlib
    from app.db.database import SessionLocal
    from app.db.file_models import FileRecord
    from app.files.routes import _analysis_scope,read_delimited_upload_version
    from app.memory.embeddings import get_embedding_provider
    from app.knowledge.vector_domain import QdrantVectorDomainStore
    from app.knowledge.graph_store import PostgresGraphStore,GraphScope
    from app.agents.tools.base import RagHit
    from fastapi import HTTPException
    if scope.workspace is None or not scope.user_id:raise ValueError("organization scope required")
    user={"tenant_id":scope.tenant_id,"user_id":scope.user_id}
    with SessionLocal() as database:
        current=_analysis_scope(database,user,scope.workspace.workspace_id)
        if current!=scope.workspace:raise HTTPException(404,"workspace_not_current")
        records=database.query(FileRecord).filter(FileRecord.org_id==scope.tenant_id,
            FileRecord.user_id==scope.user_id,FileRecord.analysis_workspace_id==current.workspace_id,
            FileRecord.approved_for_rag.is_(True)).limit(101).all()
        if len(records)>100:raise HTTPException(413,"rag_source_page_required")
        if not records:return []
        contexts=[_organization_source_context(database,user,r) for r in records]
        _,principal,domains,authority,_=contexts[0]
        admitted=[];by_domain={}
        for record,ctx in zip(records,contexts,strict=True):
            canonical=domains.get_domain(ctx[-1].domain_id)
            if canonical is not None and canonical.provenance==ctx[-1].provenance:
                admitted.append(canonical);by_domain[canonical.domain_id]=record
        embed=get_embedding_provider()
        if not embed.is_semantic:raise HTTPException(503,"semantic_embedding_required")
        vectors=QdrantVectorDomainStore(authority=authority)
        try:hits=vectors.search(reader=principal,domains=admitted,query_vector=embed.embed([query])[0],top_k=limit)
        finally:vectors._client.close()
        graph=PostgresGraphStore(principal=principal);result=[]
        for hit in hits:
            record=by_domain.get(hit.knowledge_domain_id)
            if record is None:continue
            domain=next(d for d in admitted if d.domain_id==hit.knowledge_domain_id)
            # Index content/offsets are never authority. Reopen current original
            # bytes and compare the indexed span with canonical source text.
            raw=read_delimited_upload_version(database,file_id=record.id,user=user,
                expected_sha256=record.analysis_sha256,workspace_id=current.workspace_id)
            text=organization_source_text(record,raw)
            node=graph.get_node(GraphScope(domain.graph_namespace,current.tenant_id,domain.domain_id),record.id)
            a,b=hit.provenance.get("source_offset_start"),hit.provenance.get("source_offset_end")
            if (not node or node.content!=text or not isinstance(a,int) or not isinstance(b,int)
                    or not 0<=a<b<=len(text) or text[a:b]!=hit.content
                    or hit.content_hash!=hashlib.sha256(hit.content.encode()).hexdigest()):
                continue
            if _analysis_scope(database,user,current.workspace_id)!=current:raise HTTPException(404,"workspace_not_current")
            result.append(RagHit(id=hit.source_id,score=hit.score,snippet=hit.content[:200],kind="organization_document",
                provenance={**domain.provenance,"source_offset_start":a,"source_offset_end":b,
                    "knowledge_domain_id":domain.domain_id,"source_readback_sha256":hashlib.sha256(raw).hexdigest(),
                    "source_access_revalidated":True,"retrieval_only":True,"requires_source_readback":True}))
        return result


def erase_organization_source(database,user,record):
    from dataclasses import replace
    from app.knowledge.domains import DomainLifecycleState
    from app.knowledge.vector_domain import QdrantVectorDomainStore
    from app.knowledge.graph_store import PostgresGraphStore,GraphScope
    from app.office.enums import WorkspaceCapability
    from fastapi import HTTPException
    workspace,principal,domains,authority,expected=_organization_source_context(database,user,record,write=True)
    if WorkspaceCapability.WRITE_CONTENT not in workspace.capabilities:
        raise HTTPException(403,"workspace_write_required")
    domain=domains.get_domain(expected.domain_id)
    if domain is None:return
    if domain.lifecycle_state is DomainLifecycleState.DELETED:return
    vectors=QdrantVectorDomainStore(authority=authority)
    try:vectors.delete_domain(principal,domain)
    finally:vectors._client.close()
    PostgresGraphStore(principal=principal).delete_domain(GraphScope(domain.graph_namespace,workspace.tenant_id,domain.domain_id))
    domains.register_owned(replace(domain,lifecycle_state=DomainLifecycleState.DELETED))
