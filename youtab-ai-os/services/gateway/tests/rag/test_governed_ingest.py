from __future__ import annotations

from uuid import uuid4

import pytest
from app.memory.projection_contract import (
    CanonicalProjectionState,
    ProjectionOperation,
    reconcile_projection_effect,
)
from app.memory.tombstone import STATE_ACTIVE, STATE_FORGOTTEN
from app.memory.types import MemoryKind, MemoryRef, RedactionState, RememberResult
from app.office.capabilities import capabilities_for_role
from app.office.enums import MembershipRole, WorkspaceCapability, WorkspaceKind
from app.office.scope import WorkspaceScope
from app.rag.ingest import ingest_document
from app.vector.store import DirectVectorAuthorityRemovedError, search_memory, store_memory

WORKSPACE = WorkspaceScope(
    tenant_id="tenant-a",
    workspace_id="workspace-a",
    user_id="user-a",
    membership_id="membership-a",
    membership_generation=1,
    authorization_version=1,
    workspace_epoch=1,
    workspace_kind=WorkspaceKind.PRIVATE,
    capabilities=capabilities_for_role(MembershipRole.OWNER)
    - {
        WorkspaceCapability.MANAGE_MEMBERS,
        WorkspaceCapability.MANAGE_INVITATIONS,
        WorkspaceCapability.TRANSFER_OWNERSHIP,
    },
)


class RecordingBus:
    def __init__(self, *, dropped: bool = False) -> None:
        self.events = []
        self.dropped = dropped

    async def remember(self, event):
        self.events.append(event)
        return RememberResult(
            ref=MemoryRef(id=uuid4(), kind=MemoryKind.EPISODIC, tenant_id="tenant-a"),
            redaction_state=RedactionState.NONE,
            importance=1.0,
            embedded=True,
            dropped=self.dropped,
        )


@pytest.mark.asyncio
async def test_rag_ingest_persists_one_governed_canonical_source() -> None:
    bus = RecordingBus()
    result = await ingest_document(
        "tenant-a", "user-a", "alpha beta gamma", workspace=WORKSPACE, bus=bus
    )

    event = bus.events[0]
    assert event.scope.workspace == WORKSPACE
    assert event.authority.workspace_id == WORKSPACE.workspace_id
    assert event.provenance["source_offset_end"] == len(event.content)
    assert result["canonical_kind"] == "episodic"
    assert result["vector_projection"] == "pending_outbox"
    assert result["graph_projection"] == "deferred_wp13"
    assert result["continuation"] is None


@pytest.mark.asyncio
async def test_rag_ingest_never_reports_success_for_a_dropped_write() -> None:
    with pytest.raises(RuntimeError, match="not persisted"):
        await ingest_document(
            "tenant-a",
            "user-a",
            "important source",
            workspace=WORKSPACE,
            bus=RecordingBus(dropped=True),
        )


def test_legacy_direct_qdrant_authority_is_fail_closed() -> None:
    with pytest.raises(DirectVectorAuthorityRemovedError):
        store_memory("tenant-a", "user-a", "shadow")
    with pytest.raises(DirectVectorAuthorityRemovedError):
        search_memory("tenant-a", "user-a", "shadow")


def test_tombstone_dominates_stale_vector_or_graph_upsert() -> None:
    canonical = CanonicalProjectionState(
        tenant_id="tenant-a",
        memory_kind="episodic",
        memory_id="memory-a",
        lifecycle_state=STATE_FORGOTTEN,
        tombstone_id="tombstone-a",
        authority_decision_id="authority-a",
        provenance_source_ids=("source-a",),
    )
    effect = reconcile_projection_effect(ProjectionOperation.UPSERT, canonical)
    assert effect.operation is ProjectionOperation.DELETE
    assert effect.tombstone_id == "tombstone-a"


def test_live_projection_retains_authority_and_provenance() -> None:
    canonical = CanonicalProjectionState(
        tenant_id="tenant-a",
        memory_kind="semantic",
        memory_id="memory-a",
        lifecycle_state=STATE_ACTIVE,
        tombstone_id=None,
        authority_decision_id="authority-a",
        provenance_source_ids=("episode-a", "episode-b"),
    )
    effect = reconcile_projection_effect(ProjectionOperation.UPSERT, canonical)
    assert effect.operation is ProjectionOperation.UPSERT
    assert effect.authority_decision_id == "authority-a"
    assert effect.provenance_source_ids == ("episode-a", "episode-b")


@pytest.mark.asyncio
async def test_source_reference_is_scope_pinned_and_not_an_index_success():
    ref={"source_file_id":"file-a","source_sha256":"a"*64,"source_workspace_id":WORKSPACE.workspace_id,"source_version":"b"*64}
    bus=RecordingBus();out=await ingest_document("tenant-a","user-a","source",workspace=WORKSPACE,bus=bus,source_reference=ref)
    assert out["chunks_indexed"]==0 and out["canonical_sources_persisted"]==1
    assert all(bus.events[0].provenance[k]==v for k,v in ref.items())
    ref["source_workspace_id"]="foreign"
    with pytest.raises(ValueError):
        await ingest_document("tenant-a","user-a","source",workspace=WORKSPACE,bus=bus,source_reference=ref)
    assert len(bus.events)==1


def test_organization_erasure_requires_current_write_before_any_effect(monkeypatch):
    from types import SimpleNamespace
    from app.rag import ingest
    from fastapi import HTTPException
    monkeypatch.setattr(ingest,"_organization_source_context",lambda *args,**kwargs:(SimpleNamespace(capabilities=frozenset()),None,None,None,None))
    with pytest.raises(HTTPException) as error:ingest.erase_organization_source(None,None,None)
    assert error.value.status_code==403


def test_owned_knowledge_registration_never_opens_store_for_foreign_principal():
    from app.knowledge.authority import PostgresDomainStore
    from app.knowledge.domains import KnowledgeDomainScope,DomainOwnerType,new_domain
    owner=KnowledgeDomainScope(owner_type=DomainOwnerType.SIMORGH,tenant_id="tenant",user_id="owner")
    foreign=KnowledgeDomainScope(owner_type=DomainOwnerType.SIMORGH,tenant_id="foreign",user_id="owner")
    def forbidden():raise AssertionError("must authorize before store access")
    store=PostgresDomainStore(principal=owner,session_factory=forbidden)
    with pytest.raises(ValueError,match="owner_required"):
        store.register_owned(new_domain(foreign,label="source",embedding_space="fixture"))


@pytest.mark.parametrize("fault",["missing_hash","wrong_scope","unexecuted","wrong_tool","foreign_file","stale_version"])
def test_brain_retrieval_receipt_refuses_unproven_or_substituted_source(fault):
    from types import SimpleNamespace as NS
    from app.brain.runtime import BrainTurn
    from app.agents.tools.models import ToolOutcomeStatus
    from app.cognitive.agents.executor import _scope_key
    from app.cognitive.protocols.tenant_scope import TenantScope
    scope=TenantScope(tenant_id="tenant-a",user_id="user-a",workspace=WORKSPACE)
    request=NS(operation_id="documents.search",workspace_id=WORKSPACE.workspace_id,entity_id="file-a",source_version="b"*64,source_id="upload-file-a")
    proof={"source_file_id":"file-a","source_version":"b"*64,"source_workspace_id":WORKSPACE.workspace_id,
        "source_access_revalidated":True,"source_sha256":"a"*64,"source_readback_sha256":"a"*64}
    outcome=NS(status=ToolOutcomeStatus.OK,executed=True,provenance=NS(tool_name="rag.search",scope_key=_scope_key(scope)),result={"hits":[{"provenance":proof}]})
    events=[]
    turn=NS(_terminal=None,_engine_invoked=False,request=NS(principal=NS(tenant_id="tenant-a",user_id="user-a")),_journal=NS(append=lambda *args:events.append(args)),_retrieval_source=None)
    if fault=="missing_hash":proof.pop("source_sha256");proof.pop("source_readback_sha256")
    elif fault=="wrong_scope":outcome.provenance.scope_key="foreign"
    elif fault=="unexecuted":outcome.executed=False
    elif fault=="wrong_tool":outcome.provenance.tool_name="fake.search"
    elif fault=="foreign_file":proof["source_file_id"]="other"
    elif fault=="stale_version":proof["source_version"]="c"*64
    with pytest.raises(ValueError):BrainTurn.note_retrieval_observed(turn,scope=scope,request=request,outcome=outcome)
    assert turn._retrieval_source is None and not events
