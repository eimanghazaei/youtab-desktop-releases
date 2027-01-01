"""Tests for GET /v1/files/{file_id} — owner-scoped file serving.

Exercises the real SQL scoping against an in-memory SQLite ``file_records``
table (no mocks on the query), so the A01 tenant+owner filter is genuinely
proven, plus the inline-vs-attachment content-disposition policy that keeps
active content (SVG/HTML) from being served inline.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pytest
from app.db.file_models import FileRecord
from app.files import routes
from fastapi import HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


@pytest.fixture
def session():
    engine = create_engine("sqlite:///:memory:")
    FileRecord.__table__.create(bind=engine, checkfirst=True)
    maker = sessionmaker(bind=engine)
    db = maker()
    try:
        yield db
    finally:
        db.close()


def _add(session, tmp_path, *, fid, org, uid, name="f.txt", ct="text/plain", body=b"DATA-7788"):
    path = tmp_path / f"{fid}_{name}"
    path.write_bytes(body)
    session.add(
        FileRecord(
            id=fid,
            org_id=org,
            user_id=uid,
            workspace_mode="ask",
            filename=name,
            content_type=ct,
            storage_path=str(path),
            size_bytes=len(body),  # created_at falls back to the column default
        )
    )
    session.commit()
    return str(path)


def _user(tenant, uid):
    return {"tenant_id": tenant, "user_id": uid}


def test_version_read_respects_owner_and_digest(session, tmp_path):
    body = b"department,hours\nNorth,12\n"
    path = _add(session, tmp_path, fid="csv1", org="t1", uid="u1", name="hours.csv", body=body)
    options = dict(file_id="csv1", expected_sha256=sha256(body).hexdigest())
    assert routes.read_delimited_upload_version(session, user=_user("t1", "u1"), **options) == body
    for tenant, user in [("t1", "u2"), ("t2", "u1")]:
        with pytest.raises(HTTPException) as exc:
            routes.read_delimited_upload_version(session, user=_user(tenant, user), **options)
        assert exc.value.status_code == 404
    Path(path).write_bytes(body.replace(b"12", b"42"))
    with pytest.raises(HTTPException) as exc:
        routes.read_delimited_upload_version(session, user=_user("t1", "u1"), **options)
    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_owner_can_fetch_own_file(session, tmp_path):
    p = _add(session, tmp_path, fid="f1", org="t1", uid="u1", name="hello.txt")
    resp = await routes.get_file("f1", user=_user("t1", "u1"), database=session)
    assert isinstance(resp, FileResponse)
    assert resp.path == p
    assert resp.media_type == "text/plain"


@pytest.mark.asyncio
async def test_other_user_same_tenant_gets_404(session, tmp_path):
    _add(session, tmp_path, fid="f1", org="t1", uid="u1")
    with pytest.raises(HTTPException) as exc:
        await routes.get_file("f1", user=_user("t1", "u2"), database=session)
    assert exc.value.status_code == 404  # A01: never leak another user's file


@pytest.mark.asyncio
async def test_other_tenant_gets_404(session, tmp_path):
    _add(session, tmp_path, fid="f1", org="t1", uid="u1")
    with pytest.raises(HTTPException) as exc:
        await routes.get_file("f1", user=_user("t2", "u1"), database=session)
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_missing_file_id_404(session):
    with pytest.raises(HTTPException) as exc:
        await routes.get_file("nope", user=_user("t1", "u1"), database=session)
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_raster_image_served_inline(session, tmp_path):
    _add(
        session,
        tmp_path,
        fid="img",
        org="t1",
        uid="u1",
        name="p.png",
        ct="image/png",
        body=b"\x89PNG",
    )
    resp = await routes.get_file("img", user=_user("t1", "u1"), database=session)
    assert resp.headers["content-disposition"].startswith("inline")


@pytest.mark.asyncio
async def test_svg_served_as_attachment_not_inline(session, tmp_path):
    # image/svg+xml can carry scripts — must NOT be inline (stored-XSS defence).
    _add(
        session,
        tmp_path,
        fid="s",
        org="t1",
        uid="u1",
        name="x.svg",
        ct="image/svg+xml",
        body=b"<svg/>",
    )
    resp = await routes.get_file("s", user=_user("t1", "u1"), database=session)
    assert resp.headers["content-disposition"].startswith("attachment")


@pytest.mark.asyncio
async def test_list_returns_only_callers_own_files(session, tmp_path):
    """A01: GET /v1/files lists ONLY the caller's own files — never another
    tenant's, and never another user's within the same tenant."""
    _add(session, tmp_path, fid="mine1", org="t1", uid="u1", name="a.txt")
    _add(session, tmp_path, fid="mine2", org="t1", uid="u1", name="b.txt")
    _add(session, tmp_path, fid="other_user", org="t1", uid="u2", name="c.txt")
    _add(session, tmp_path, fid="other_tenant", org="t2", uid="u1", name="d.txt")

    result = await routes.list_files(user=_user("t1", "u1"), database=session)
    ids = {f["id"] for f in result["files"]}
    assert ids == {"mine1", "mine2"}
    assert "other_user" not in ids  # same tenant, different user — not listed
    assert "other_tenant" not in ids  # different tenant — not listed


@pytest.mark.asyncio
async def test_list_workspace_filter_stays_within_owner_scope(session, tmp_path):
    """The workspace_mode filter must narrow within the caller's files, never
    widen scope to other owners."""
    _add(session, tmp_path, fid="mine_ask", org="t1", uid="u1")
    _add(session, tmp_path, fid="other_ask", org="t2", uid="u1")
    result = await routes.list_files(workspace_mode="ask", user=_user("t1", "u1"), database=session)
    ids = {f["id"] for f in result["files"]}
    assert ids == {"mine_ask"}


@pytest.mark.asyncio
async def test_owner_can_delete_own_file_and_bytes_are_removed(session, tmp_path):
    import os as _os

    p = _add(session, tmp_path, fid="d1", org="t1", uid="u1", name="del.txt")
    assert _os.path.exists(p)
    out = await routes.delete_file("d1", user=_user("t1", "u1"), database=session)
    assert out == {"success": True, "file_id": "d1", "deleted": True}
    # Row is gone from the authoritative Library store, and the bytes are freed.
    assert session.query(FileRecord).filter(FileRecord.id == "d1").first() is None
    assert not _os.path.exists(p)


@pytest.mark.asyncio
async def test_delete_foreign_file_is_404_and_leaves_it_intact(session, tmp_path):
    # Same tenant, different user, and different tenant — both must be a 404 that
    # is indistinguishable from "not found", and must NOT delete the row/bytes.
    p_other_user = _add(session, tmp_path, fid="other_user", org="t1", uid="u2")
    p_other_tenant = _add(session, tmp_path, fid="other_tenant", org="t2", uid="u1")
    for fid in ("other_user", "other_tenant"):
        with pytest.raises(HTTPException) as ei:
            await routes.delete_file(fid, user=_user("t1", "u1"), database=session)
        assert ei.value.status_code == 404
    assert session.query(FileRecord).filter(FileRecord.id == "other_user").first() is not None
    assert session.query(FileRecord).filter(FileRecord.id == "other_tenant").first() is not None
    import os as _os

    assert _os.path.exists(p_other_user) and _os.path.exists(p_other_tenant)


@pytest.mark.asyncio
async def test_delete_missing_file_is_404(session):
    with pytest.raises(HTTPException) as ei:
        await routes.delete_file("nope", user=_user("t1", "u1"), database=session)
    assert ei.value.status_code == 404


# ---- HTTP-level route coverage (the 405 regression the route was added for) ----
# These go through the mounted app + FastAPI DELETE routing + the auth dependency,
# which a direct delete_file() call cannot exercise. They run in CI; importing
# app.main needs the POSIX `resource` module, so they are skipped on non-POSIX
# (local Windows) where that import is unavailable.
import sys as _sys

import pytest as _pytest


@_pytest.mark.skipif(_sys.platform == "win32", reason="app.main imports POSIX-only `resource`")
def test_delete_route_is_mounted_and_owner_scoped_over_http(tmp_path):
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.auth.dependencies import get_current_user
    from app.files import routes as files_routes
    from app.main import app

    # StaticPool + check_same_thread=False so every connection (the seed session,
    # each per-request session the override yields, and TestClient's own thread)
    # shares ONE in-memory database — a plain sqlite:///:memory: gives each
    # connection its own empty DB, so the table created on one is missing on the
    # next ("no such table: file_records").
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    FileRecord.__table__.create(bind=engine, checkfirst=True)
    maker = sessionmaker(bind=engine)

    def _db_override():
        s = maker()
        try:
            yield s
        finally:
            s.close()

    seed = maker()
    _add(seed, tmp_path, fid="own", org="t1", uid="u1", name="own.txt")
    _add(seed, tmp_path, fid="foreign", org="t1", uid="u2", name="foreign.txt")
    seed.close()

    app.dependency_overrides[get_current_user] = lambda: _user("t1", "u1")
    app.dependency_overrides[files_routes.db] = _db_override
    try:
        client = TestClient(app)
        # The route is actually mounted for DELETE (the 405 regression): own file.
        r = client.delete("/v1/files/own")
        assert r.status_code == 200, r.text
        assert r.json().get("success") is True
        # A file owned by another user is a non-probeable 404, over HTTP + auth dep.
        r2 = client.delete("/v1/files/foreign")
        assert r2.status_code == 404
        # Still gone / never existed -> 404 (idempotent-ish).
        r3 = client.delete("/v1/files/own")
        assert r3.status_code == 404
    finally:
        app.dependency_overrides.pop(get_current_user, None)
        app.dependency_overrides.pop(files_routes.db, None)


@pytest.mark.parametrize("fault",["foreign_tenant","foreign_user","workspace","revoked","memory_id","version","bytes"])
def test_rag_source_readback_rejects_stale_or_foreign_source(session,tmp_path,monkeypatch,fault):
    from app.cognitive.protocols.tenant_scope import TenantScope
    from tests.rag.test_governed_ingest import WORKSPACE
    body=b"department,hours\nNorth,12\n"
    path=_add(session,tmp_path,fid="source-rag",org="tenant-a",uid="user-a",name="source.csv",body=body)
    record=session.get(FileRecord,"source-rag")
    record.analysis_workspace_id=WORKSPACE.workspace_id;record.analysis_sha256=sha256(body).hexdigest()
    record.rag_memory_id="memory-a";record.approved_for_rag=True;session.commit()
    provenance={"source_file_id":record.id,"source_sha256":record.analysis_sha256,
        "source_workspace_id":WORKSPACE.workspace_id,"source_version":routes._file_analysis_version(record,WORKSPACE.workspace_id)}
    scope=TenantScope(tenant_id="tenant-a",user_id="user-a",workspace=WORKSPACE)
    monkeypatch.setattr(routes,"_rag_source_scope",lambda *args:WORKSPACE)
    proof=routes.validate_rag_source_readback(session,scope=scope,memory_id="memory-a",provenance=provenance)
    assert proof["source_readback_sha256"]==sha256(Path(path).read_bytes()).hexdigest()
    if fault=="foreign_tenant":scope=scope.model_copy(update={"tenant_id":"other"})
    elif fault=="foreign_user":scope=scope.model_copy(update={"user_id":"other"})
    elif fault=="workspace":provenance["source_workspace_id"]="other"
    elif fault=="revoked":record.approved_for_rag=False;session.commit()
    elif fault=="memory_id":record.rag_memory_id="other";session.commit()
    elif fault=="version":provenance["source_version"]="f"*64
    elif fault=="bytes":Path(path).write_bytes(body.replace(b"12",b"42"))
    with pytest.raises(HTTPException):
        routes.validate_rag_source_readback(session,scope=scope,memory_id="memory-a",provenance=provenance)


@pytest.mark.asyncio
async def test_rag_owner_approval_without_workspace_does_not_claim_ingestion(session,tmp_path):
    _add(session,tmp_path,fid="unassigned",org="t1",uid="u1",name="source.csv")
    with pytest.raises(HTTPException) as exc:
        await routes.approve_file_for_rag("unassigned",user=_user("t1","u1"),database=session)
    assert exc.value.status_code==409
    assert not session.get(FileRecord,"unassigned").approved_for_rag


@pytest.mark.skipif(__import__("os").environ.get("SIMORGH_LOCAL_RAG_SMOKE")!="1",reason="requires explicitly owned PostgreSQL and offline local model cache")
def test_local_rag_http_source_memory_tool_and_revocation(tmp_path,monkeypatch):
    """Real PostgreSQL, semantic ONNX and canonical tool; no cloud/model stub."""
    import asyncio,json,time,uuid,os
    from datetime import UTC,datetime
    from sqlalchemy import text
    from app.db.database import Base,engine,SessionLocal
    from app.db.model_registry import register_all_models
    from app.db.user_models import User
    from app.office.models import WorkspaceRecord,WorkspaceMembershipRecord
    from app.memory.workspace_authority import resolve_private_memory_workspace
    from app.office.enums import WorkspaceCapability
    from app.memory import bus as memory_bus,config,embeddings
    from app.memory.store import MemoryStore
    from app.memory.bus import MemoryBus
    from app.memory.outbox_drain import OutboxDrain
    from qdrant_client import QdrantClient
    from app.memory.embeddings import FastEmbedProvider
    from app.memory.importance import HeuristicImportanceScorer
    from app.memory.pii import RegexPIIDetector
    from app.cognitive.protocols.tenant_scope import TenantScope
    from app.agents.tools.registry import build_default_registry
    from app.cognitive.agents.executor import ToolExecutor
    from app.cognitive.agents.models import ToolACL
    from app.agents.tools.models import ToolCall,ToolOutcomeStatus
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.auth.dependencies import get_current_user
    assert engine.dialect.name=="postgresql"
    with engine.connect() as c:assert c.scalar(text("select current_database()"))=="simorgh_local_rag_evidence"
    started=time.perf_counter();register_all_models();Base.metadata.create_all(engine)
    model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER","fastembed");monkeypatch.setenv("MEMORY_EMBEDDING_MODEL",model)
    monkeypatch.setenv("MEMORY_EMBEDDING_DIM","384");monkeypatch.setenv("MEMORY_EMBEDDING_LOCAL_ONLY","true")
    config.reset_memory_config();embeddings.reset_embedding_provider()
    uid="rag-"+uuid.uuid4().hex;tenant="private-evidence";wid="ws-"+uid
    with SessionLocal() as db:
        db.add(User(id=uid,org_id=tenant,username=uid,hashed_password="test-only",active=True,locked=False));db.flush()
        db.add(WorkspaceRecord(id=wid,tenant_id=tenant,kind="private",state="active",display_name="Private evidence",
            private_owner_user_id=uid,version=1,authority_epoch=1,created_by_user_id=uid));db.flush()
        db.add(WorkspaceMembershipRecord(id="member-"+uid,tenant_id=tenant,workspace_id=wid,user_id=uid,
            generation=1,role="owner",state="active",authorization_version=1,granted_by_user_id=uid,activated_at=datetime.now(UTC)));db.commit()
    workspace=resolve_private_memory_workspace(principal_user_id=uid,required_capabilities={WorkspaceCapability.READ_CONTENT,WorkspaceCapability.WRITE_CONTENT})
    bus=MemoryBus(store=MemoryStore(session_factory=SessionLocal),embeddings=FastEmbedProvider(model,384),
        importance=HeuristicImportanceScorer(),pii=RegexPIIDetector(),config=config.get_memory_config())
    monkeypatch.setattr(memory_bus,"get_memory_bus",lambda:bus)
    app=FastAPI();app.include_router(routes.router)
    user={"tenant_id":tenant,"user_id":uid}
    app.dependency_overrides[get_current_user]=lambda:user
    monkeypatch.setattr(routes,"UPLOAD_ROOT",str(tmp_path))
    source_path=os.environ.get("SIMORGH_LOCAL_RAG_DOCUMENT","")
    source=Path(source_path).read_bytes() if source_path else b"topic,value\nSales trend,125\n"
    filename=Path(source_path).name if source_path else "source.csv"
    with TestClient(app) as client:
        uploaded=client.post("/v1/files/upload",files={"uploaded_file":(filename,source,"application/pdf" if source_path else "text/csv")})
        assert uploaded.status_code==200,uploaded.text
        fid=uploaded.json()["file_id"]
        response=client.post(f"/v1/files/{fid}/approve-rag",json={"workspace_id":wid,"sha256":sha256(source).hexdigest()})
        assert response.status_code==200,response.text
        receipt=response.json();assert receipt["canonical_sources_persisted"]==1 and receipt["chunks_indexed"]==0
        async def search():
            return await ToolExecutor(registry=build_default_registry()).execute(
                ToolCall(tool_name="rag.search",arguments={"query":os.environ.get("SIMORGH_LOCAL_RAG_QUERY","Sales trend"),"limit":5}),
                scope=TenantScope(tenant_id=tenant,user_id=uid,workspace=workspace),acl=ToolACL(allowed_tools=("rag.search",)))
        outcome=asyncio.run(search())
        assert outcome.status is ToolOutcomeStatus.OK,outcome
        hits=outcome.result["hits"];assert any(h["id"]==receipt["memory_id"] for h in hits),hits
        hit=next(h for h in hits if h["id"]==receipt["memory_id"])
        assert hit["provenance"]["source_readback_sha256"]==sha256(source).hexdigest()
        # A foreign authenticated tenant cannot enroll or read this source.
        user["tenant_id"]="foreign"
        foreign=client.post(f"/v1/files/{fid}/approve-rag")
        assert foreign.json()=={"success":False,"detail":"file_not_found"}
        user["tenant_id"]=tenant
        # Run the existing durable projection against the authenticated LOCAL
        # Qdrant. Pending deletion is explicitly NOT successful erasure.
        vector_key=Path(os.environ["QDRANT_API_KEY_FILE"]).read_text().strip()
        from app.security.outbound_url import pin_local_inference_url
        vector_url=os.environ["QDRANT_URL"]
        target=pin_local_inference_url(vector_url,allowed_origins=vector_url)
        qdrant=QdrantClient(url=target.connect_url,api_key=vector_key,
            metadata={"Host":target.host_header},trust_env=False)
        drain=OutboxDrain(qdrant,session_factory=SessionLocal,config=config.get_memory_config())
        projected=drain.drain_until_empty()
        assert projected.failed==0 and projected.refused==0,projected
        revoked=client.post(f"/v1/files/{fid}/approve-rag",json={"approved":False})
        assert revoked.status_code==409 and revoked.json()["detail"]=="source_rag_erasure_not_completed"
        assert not asyncio.run(search()).result["hits"]
        deleted=drain.drain_until_empty()
        assert deleted.failed==0 and deleted.refused==0 and deleted.deleted>=1,deleted
        revoked=client.post(f"/v1/files/{fid}/approve-rag",json={"approved":False})
        assert revoked.status_code==200,revoked.text
        qdrant.close()
        assert not asyncio.run(search()).result["hits"]
    print(json.dumps({"scope":"HTTP upload/explicit private workspace/real PostgreSQL MemoryBus/offline semantic embedding/canonical ToolExecutor/source reread/revoke",
        "source_sha256":sha256(source).hexdigest(),"source_kind":"owner_pdf" if source_path else "synthetic_csv","memory_id":receipt["memory_id"],"tool_call":"rag.search",
        "actual_hit":hit,"foreign_tenant":"refused","revocation":"no hits", "engine_generation_calls":0,"document_processing_jobs":1 if source_path else 0,
        "embedding":"local ONNX 384","vector_projection":"authenticated local Qdrant; delivered upsert and delete receipts","elapsed_seconds":time.perf_counter()-started},ensure_ascii=True))


@pytest.mark.parametrize("fault",["tenant","owner","workspace","sha","version","bytes","format","self"])
def test_join_reference_must_be_owned_same_workspace_and_current(session,tmp_path,monkeypatch,fault):
    left=b"key,amount\na,0.1\n";right=b"key,region\na,East\n"
    _add(session,tmp_path,fid="left",org="t1",uid="u1",name="left.csv",body=left)
    path=_add(session,tmp_path,fid="right",org="t1",uid="u1",name="right.csv",body=right)
    l=session.get(FileRecord,"left");r=session.get(FileRecord,"right")
    for record,raw in ((l,left),(r,right)):
        record.analysis_workspace_id="w";record.analysis_sha256=sha256(raw).hexdigest()
    session.commit()
    query=dict(column="amount",group_by="region",top_n=10,delimiter=",",join=dict(file_id="right",sha256=r.analysis_sha256,version=routes._file_analysis_version(r,"w"),kind="inner",left_on="key",right_on="key",right_group="region"))
    monkeypatch.setattr(routes,"_analysis_scope",lambda *args:None)
    baseline=routes._uploaded_observation(session,l,left,routes.FileAnalysisQuery.model_validate(query),_user("t1","u1"),"w","primary")
    assert baseline["rows"][0]["total"]=="1/10"
    if fault=="tenant":r.org_id="t2"
    elif fault=="owner":r.user_id="u2"
    elif fault=="workspace":r.analysis_workspace_id="elsewhere"
    elif fault=="sha":query["join"]["sha256"]="f"*64
    elif fault=="version":r.analysis_query='{}'
    elif fault=="bytes":Path(path).write_bytes(right.replace(b"East",b"West"))
    elif fault=="format":query["join"]["data_format"]="json"
    elif fault=="self":query["join"]["file_id"]="left"
    session.commit()
    with pytest.raises(HTTPException):routes._uploaded_observation(session,l,left,routes.FileAnalysisQuery.model_validate(query),_user("t1","u1"),"w","primary")


@pytest.mark.parametrize("stage",range(4))
@pytest.mark.parametrize("fault",["tenant","owner","workspace","sha","version","bytes","format","self"])
def test_every_multisource_reference_is_reauthorized_and_version_pinned(session,tmp_path,monkeypatch,stage,fault):
    raw=b"key,amount\na,0.1\n";_add(session,tmp_path,fid="main",org="t1",uid="u1",name="main.csv",body=raw)
    main=session.get(FileRecord,"main");main.analysis_workspace_id="w";main.analysis_sha256=sha256(raw).hexdigest()
    joins=[];paths=[];records=[]
    for i in range(4):
        body=b"key,value\na,a\n";name=f"ref{i}"
        paths.append(_add(session,tmp_path,fid=name,org="t1",uid="u1",name=name+".csv",body=body))
        r=session.get(FileRecord,name);r.analysis_workspace_id="w";r.analysis_sha256=sha256(body).hexdigest();session.commit();records.append(r)
        joins.append(dict(file_id=name,sha256=r.analysis_sha256,version=routes._file_analysis_version(r,"w"),kind="inner",left_on="key" if i==0 else f"v{i-1}",right_on="key",right_group="value",output_column=f"v{i}"))
    query=dict(column="amount",group_by="v3",top_n=10,delimiter=",",joins=joins)
    monkeypatch.setattr(routes,"_analysis_scope",lambda *args:None)
    assert routes._uploaded_observation(session,main,raw,routes.FileAnalysisQuery.model_validate(query),_user("t1","u1"),"w","primary")["rows"][0]["total"]=="1/10"
    r=records[stage]
    if fault=="tenant":r.org_id="t2"
    elif fault=="owner":r.user_id="u2"
    elif fault=="workspace":r.analysis_workspace_id="elsewhere"
    elif fault=="sha":joins[stage]["sha256"]="f"*64
    elif fault=="version":r.analysis_query='{}'
    elif fault=="bytes":Path(paths[stage]).write_bytes(b"key,value\na,b\n")
    elif fault=="format":joins[stage]["data_format"]="json"
    elif fault=="self":joins[stage]["file_id"]="main"
    session.commit()
    with pytest.raises(HTTPException):routes._uploaded_observation(session,main,raw,routes.FileAnalysisQuery.model_validate(query),_user("t1","u1"),"w","primary")


def test_multisource_value_contract_forbids_reused_files_and_ambiguous_old_new_forms():
    from pydantic import ValidationError
    pin=dict(file_id="ref",sha256="a"*64,version="b"*64,kind="inner",left_on="id",right_on="id",right_group="group",output_column="g")
    base=dict(column="amount",group_by="g",top_n=10,delimiter=",")
    for extra in (dict(join=pin,joins=[pin]),dict(joins=[pin,{**pin,"output_column":"other"}]),dict(joins=[{**pin,"output_column":None}]),dict(joins=[{**pin,"file_id":str(i),"output_column":str(i)} for i in range(5)])):
        with pytest.raises(ValidationError):routes.FileAnalysisQuery.model_validate({**base,**extra})


@pytest.mark.parametrize("fault",["policy","row_id","fanout","rows","bool_limit","weight","old_cardinality","reserved"])
def test_fanout_value_contract_requires_explicit_safe_controls(fault):
    from pydantic import ValidationError
    pin=dict(file_id="ref",sha256="a"*64,version="b"*64,kind="inner",left_on="key",right_on="key",right_group="group",cardinality="many_to_many",right_row_id="edge",measure_policy="allocate_equal",max_matches_per_row=2,max_output_rows=10)
    base=dict(column="amount",group_by="group",top_n=10,delimiter=",",join=pin)
    if fault=="policy":pin.pop("measure_policy")
    elif fault=="row_id":pin.pop("right_row_id")
    elif fault=="fanout":pin.pop("max_matches_per_row")
    elif fault=="rows":pin.pop("max_output_rows")
    elif fault=="bool_limit":pin["max_output_rows"]=True
    elif fault=="weight":pin["weight_column"]="weight"
    elif fault=="old_cardinality":pin["cardinality"]="many_to_one"
    elif fault=="reserved":base["column"]="__simorgh_join_weight__"
    with pytest.raises(ValidationError):routes.FileAnalysisQuery.model_validate(base)
