"""Queue boundaries, request ownership and optional delivery after Brain closure."""

import asyncio
import json

import pytest
from app.inference import simorgh
from app.engine_registry import get_engine_registry
from app.inference import routes
from app.youtab_chat import explanation_queue
from app.youtab_chat.explanation_queue import ExplanationQueue
from tests.inference import test_simorgh_profile as profile

native = profile.native
brain_session_factory = profile.brain_session_factory
fake_bus = profile.fake_bus
OWNER = ("tenant", "user", "workspace", "session")


@pytest.mark.parametrize("plan,accepted", [
    ('{"steps":[{"id":"A","style":"words"}]}', True),
    ('{"steps":[{"id":"A","style":"words","result":"438"}]}', False),
])
def test_work_cloud_explanation_exact_override_after_verification(native, monkeypatch, plan, accepted):
    engine = get_engine_registry().engine("openai.gpt_4o")
    identity = profile.ModelIdentity(provider=engine.provider_id, variant=engine.variant, family=engine.family)
    monkeypatch.setattr(routes, "assignable_engine_ids", lambda **kw: [engine.engine_id])
    monkeypatch.setattr(routes, "_admit_exact_engine_id", lambda *a, **kw: (engine, identity, object()))
    monkeypatch.setattr(routes, "inference_binding_for_engine", lambda name: (name, "test"))
    monkeypatch.setattr(routes, "_admit_simorgh", lambda *a, **kw: pytest.fail("unexpected fallback"))
    native.call.result = profile.ExecutionResult(content=plan, model_identity=identity, finish_reason="stop")
    with native.client as client:
        catalog = client.get("/v1/models?explanation_only=true")
        assert catalog.headers["cache-control"] == "no-store"
        assert catalog.json() == {"object": "list", "purpose": "calculation_explanation",
                                  "data": [{"id": engine.engine_id, "object": "model"}]}
        packet = client.post("/v1/chat/completions", json={
            "model": "simorgh", "messages": [{"role": "user", "content": "19*23"}],
            "explain_verified_calculation": True, "explanation_engine_id": engine.engine_id,
        }).json()
        meta = packet["simorgh_result"]
        assert meta["verification"] == "verified" and meta["facts"]["result"] == "437"
        assert meta["explanation_status"] == ("completed" if accepted else "unavailable")
        assert ("437" in meta.get("explanation", "")) == accepted
        assert "438" not in meta.get("explanation", "")
        request, = native.prepared
        assert request["model_identity"] == identity and request["response_format"] is None
        assert not request["tools"]
        projection = json.loads(request["messages"][1].content)
        assert projection["operations"] == [{"id": "A", "operation": "multiply"}]
        assert set(projection) == {"operations", "language", "verifier", "has_rounded_display"}


def test_work_explanation_refuses_forged_ids_and_suppresses_calls_in_code_only(native, monkeypatch):
    payload = {"model": "simorgh", "messages": [{"role": "user", "content": "19*23"}],
               "explanation_engine_id": "unlisted.cloud"}
    with native.client as client:
        assert client.post("/v1/chat/completions", json=payload).status_code == 422
        payload["explain_verified_calculation"] = True
        for selection in ("https://untrusted.invalid", "../bad"):
            assert client.post("/v1/chat/completions", json={**payload, "explanation_engine_id": selection}).status_code == 422
        result = client.post("/v1/chat/completions", json=payload).json()["simorgh_result"]
        assert result["explanation_status"] == "unavailable" and result["verification"] == "verified"
        assert result["facts"]["result"] == "437" and not native.prepared
        monkeypatch.setattr(routes, "_admit_exact_engine_id", lambda *a, **kw: pytest.fail("code-only admission"))
        result = client.post("/v1/chat/completions", json={**payload, "code_first_only": True}).json()["simorgh_result"]
        assert result["verification"] == "verified" and "explanation_status" not in result and not native.prepared
        native.principal["customer_key_id"] = "customer"
        assert client.get("/v1/models?explanation_only=true").status_code == 403


@pytest.mark.asyncio
async def test_explanation_fifo_overflow_recheck_and_cancellation(monkeypatch):
    monkeypatch.setenv("SIMORGH_EXPLANATION_QUEUE_SIZE", "10")
    queue = ExplanationQueue()
    gate = asyncio.Event()
    started, checked = [], []
    active = peak = 0

    async def submit(i):
        def recheck():
            checked.append(i)
            if i == 3:
                raise PermissionError("revoked")

        async def generate():
            nonlocal active, peak
            started.append(i)
            active += 1
            peak = max(active, peak)
            try:
                await gate.wait()
                return "approved", None
            finally:
                active -= 1

        return await queue.submit(str(i), OWNER, generate, recheck, receipt={"result": "437"})

    try:
        jobs = [await submit(i) for i in range(13)]
        assert started == [0, 1] and checked == []
        assert [j.status for j in jobs] == ["pending"] * 2 + ["queued"] * 10 + ["capacity_exceeded"]
        assert queue.status(jobs[2])["estimated_wait_seconds"] > 0
        assert queue.status(jobs[-1])["retry_after_seconds"] > 0
        queue.cancel(jobs[2])
        queue.cancel(jobs[1])
        await asyncio.wait_for(asyncio.shield(jobs[3].ready), 1)
        assert jobs[1].status == jobs[2].status == "cancelled"
        assert jobs[3].status == "unavailable"
        gate.set()
        await asyncio.wait_for(asyncio.gather(*(j.ready for j in jobs)), 1)
        assert peak == 2 and active == 0
        assert started == [0, 1, *range(4, 12)]
        assert checked == list(range(3, 12))
        assert all(j.receipt == {"result": "437"} and j.generate is None for j in jobs)
        assert all(queue.status(j)["explanation"] == "approved" for j in jobs[4:12])
    finally:
        await queue.close()


@pytest.mark.asyncio
async def test_explanation_deadline_retention_and_shutdown(monkeypatch):
    monkeypatch.delenv("SIMORGH_EXPLANATION_QUEUE_TIMEOUT_SECONDS", raising=False)
    assert ExplanationQueue().timeout == 60
    monkeypatch.setattr(explanation_queue, "_RETENTION_SECONDS", 0.05)
    monkeypatch.setenv("SIMORGH_EXPLANATION_QUEUE_SIZE", "20")
    monkeypatch.setenv("SIMORGH_EXPLANATION_QUEUE_TIMEOUT_SECONDS", "1")
    queue = ExplanationQueue()
    assert queue.capacity == 20 and queue.timeout == 1
    started = []

    async def wait():
        started.append(True)
        await asyncio.Event().wait()

    try:
        a, b, c = [await queue.submit(key, OWNER, wait, lambda: None) for key in "abc"]
        await asyncio.wait_for(asyncio.shield(c.ready), 2)
        assert queue.owned("c", OWNER) is c
        assert c.status == "capacity_exceeded" and queue.status(c)["retry_after_seconds"] > 0
        assert c.wait_ms >= 990 and len(started) == 2
        await asyncio.sleep(.075)
        assert queue.owned("c", OWNER) is None
    finally:
        await queue.close()
    assert a.status == b.status == "cancelled"


@pytest.mark.parametrize("stream", [False, True])
def test_explanation_poll_and_cancel_are_session_and_authority_bound(native, stream, monkeypatch):
    async def slow():
        await asyncio.Event().wait()

    native.call.execute = slow
    with native.client as client:
        response = client.post("/v1/chat/completions", json={
            "model": "simorgh", "messages": [{"role": "user", "content": "19*23"}],
            "explain_verified_calculation": True, "stream": stream,
        })
        packet = json.loads(response.text.split("data: ", 1)[1].split("\n\n")[0]) if stream else response.json()
        metadata = packet["simorgh_result"]
        assert metadata["verification"] == "verified" and metadata["facts"]["result"] == "437"
        assert metadata["explanation_status"] == "pending"
        url = f"/v1/chat/completions/{metadata['run_id']}/explanation"
        native.principal["session_id"] = "other"
        assert client.get(url).status_code == client.delete(url).status_code == 404
        native.principal["session_id"] = "native-session"
        with monkeypatch.context() as scoped:
            changed = native.workspace.model_copy(update={"authorization_version": 2})
            scoped.setattr(simorgh, "require_private_memory_workspace_http", lambda **kw: changed)
            assert client.get(url).status_code == client.delete(url).status_code == 404
        assert client.get(url).json()["explanation_status"] == "pending"
        cancelled = client.delete(url)
        assert cancelled.headers["cache-control"] == "no-store"
        body = cancelled.json()
        assert body["result"] == "437" and body["verification"] == "verified"
        assert body["evidence_refs"] == metadata["evidence_refs"]
        assert body["explanation_status"] == "cancelled" and "explanation" not in body
        assert client.get(url).json() == client.delete(url).json() == body
        assert len(native.prepared) == 1 and native.call.finishes[0]["outcome"] == "cancelled"


@pytest.mark.asyncio
async def test_postgres_explanation_handoff_and_replay():
    """Requires an explicitly isolated, migrated queue_pilot PostgreSQL database."""
    import os
    from uuid import uuid4
    from sqlalchemy import text
    from app.db.database import SessionLocal, engine
    if (engine.dialect.name != "postgresql" or engine.url.database != "queue_pilot"
            or os.environ.get("SIMORGH_TEST_QUEUE_DB") != "isolated"
            or engine.url.host != "127.0.0.1"):
        pytest.skip("isolated PostgreSQL queue pilot only")
    from app.db.model_registry import register_all_models
    from app.db.user_models import User
    from app.db.explanation_models import ExplanationJob
    from app.auth import sessions
    from app.auth.register_service import personal_tenant_id
    from app.auth.tokens import create_inference_access_token
    from app.cognitive.feature_flags import seed_flag_for_tenant
    from app.office.provisioning_service import provision_private_workspace
    from app.youtab_chat.postgres_explanations import PostgresExplanationQueue
    from fastapi import FastAPI
    import httpx

    register_all_models()
    uid = str(uuid4())
    tenant = personal_tenant_id(uid)
    with SessionLocal.begin() as db:
        user = User(id=uid, org_id=tenant, username=uid, hashed_password="!", active=True,
                    email_verified=True, must_change_password=False)
        db.add(user)
        wid = provision_private_workspace(db, user=user, source="email_registration").workspace.id
        seed_flag_for_tenant(db, tenant_id=tenant, flag_name="simorgh_inference_enabled",
                             enabled=True, updated_by_user_id=uid)
        sid = sessions.issue(db, user_id=uid, org_id=tenant, commit=False)[1].id
    key, _ = create_inference_access_token(user_id=uid, tenant_id=tenant, organization_id=None,
                                            workspace_id=wid, session_id=sid)
    def gateway():
        app = FastAPI()
        app.include_router(routes.router)
        q = app.state.explanation_queue = PostgresExplanationQueue()
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost",
                                   headers={"Authorization": f"Bearer {key}"})
        return q, client

    q1, first = gateway()
    ids = []
    url = "/v1/chat/completions"
    async with first:
        for i in [19, 20, 21, 22, 23]:
            resp = await first.post(url, json={"model": "simorgh", "explain_verified_calculation": True,
                "explanation_engine_id": "local", "messages": [{"role": "user", "content": f"{i} * 23"}]})
            assert resp.status_code == 200, resp.json().get("detail")
            data = resp.json()["simorgh_result"]
            assert data["verification"] == "verified" and data["facts"]["result"] == str(i*23)
            assert data["explanation_status"] == "queued", data.get("explanation_status")
            ids.append(data["run_id"])
    with SessionLocal() as db:
        record = db.get(ExplanationJob, ids[0])
        assert record.result_reference == f"brain:{ids[0]}:run_closed"
        stored = json.dumps([record.binding, record.projection, record.delivery])
        assert key not in stored and "19 * 23" not in stored and "password" not in stored
        assert record.projection["rows"] == [["*", "19", "23", "437"]]
        owner = tuple(record.binding["owner"])
    assert not q1.owned(ids[0], (*owner[:3], "foreign", *owner[4:]))
    with SessionLocal.begin() as db:
        db.get(ExplanationJob, ids[0], with_for_update=True)
        lost = q1.claim()
        assert lost.run_id == ids[1]  # SKIP LOCKED
    await q1.close()
    q2, second = gateway()
    q3 = PostgresExplanationQueue()
    work = q2.claim()
    assert work.run_id == ids[0] and q3.claim() is None
    with SessionLocal.begin() as db:
        db.execute(text("UPDATE explanation_queue SET lease_expires_at=now()-interval '1 second' "
                        "WHERE run_id=:run"), {"run":lost.run_id})
    reclaimed = q3.claim()
    assert reclaimed.run_id == lost.run_id and reclaimed.attempt_count == 2 and not q1._fence(lost)
    assert q3._fence(reclaimed)
    # A new connection must see the processing checkpoint before any model call.
    with SessionLocal() as db:
        fenced = db.get(ExplanationJob, lost.run_id)
        assert fenced.status == "dispatching" and fenced.attempt_count == 2
        assert fenced.lease_owner == reclaimed.lease_owner and "pending" not in fenced.projection
        assert fenced.delivery["result"] == "460" and fenced.delivery["verification"] == "verified"
    with SessionLocal.begin() as db:
        db.execute(text("UPDATE explanation_queue SET lease_expires_at=now()-interval '1 second' "
                        "WHERE run_id=:run"), {"run":lost.run_id})
    next_job = q2.claim()
    assert next_job.run_id == ids[2]
    assert q2.owned(lost.run_id, owner).status == "unavailable"
    with SessionLocal() as db:
        uncertain = db.get(ExplanationJob, lost.run_id)
        assert uncertain.error_code == "dispatch_uncertain" and uncertain.attempt_count == 2
        assert uncertain.delivery["result"] == "460" and uncertain.delivery["verification"] == "verified"
    assert not q3._fence(reclaimed)
    q2.cancel(q2.owned(next_job.run_id, owner))
    assert not q2._fence(next_job)
    async with second:
        r = await second.get(f"{url}/{work.run_id}/explanation")
        assert r.status_code == 200 and r.json()["result"] == "437"
        assert r.json()["verification"] == "verified" and r.json()["explanation_status"] == "pending"
        r = await second.delete(f"{url}/{ids[3]}/explanation")
        assert r.json()["explanation_status"] == "cancelled"
    # A rejected transaction cannot leak a successful presentation. A
    # subsequent settlement must publish exactly once, even on a replay.
    from app.youtab_chat import usage_gate
    pending = q3.claim()
    assert pending.run_id == ids[4] and q3._fence(pending)
    model = "ollama.qwen3_5_9b"
    usage = usage_gate.estimate_turn_usage(10)
    reservation = usage_gate.reserve_turn(
        SessionLocal, billing_account_id=tenant, principal_user_id=uid,
        profile_id=usage_gate.profile_id_for_engine(model), engine_id=model,
        estimated_usage=usage, idempotency_key="explanation_" + pending.run_id)
    args = dict(reservation_id=reservation.reservation_id, billing_account_id=tenant,
                engine_id=model, usage=usage)

    publish = q3._checkpoint(pending, "23 × 23 = 529", None, reservation.reservation_id, usage)
    assert q2.owned(pending.run_id, owner).explanation is None

    def abort(db):
        publish(db)
        db.flush()
        raise RuntimeError("intentional failure before commit")

    def settlements():
        with SessionLocal() as db:
            return db.scalar(text("select count(*) from usage_ledger_events "
                                  "where reservation_id=:r and event_type='settled'"),
                             {"r":reservation.reservation_id})

    usage_gate.settle_turn(SessionLocal, **args, on_settled=abort)
    assert settlements() == 0 and q2.owned(pending.run_id, owner).status == "pending"
    q3._save(pending, "unavailable", "settlement_unconfirmed")
    assert q2.owned(pending.run_id, owner).explanation is None
    with SessionLocal.begin() as db:
        db.execute(text("UPDATE explanation_queue SET lease_expires_at=now()-interval '1 second' "
                        "WHERE run_id=:run"), {"run":pending.run_id})
    assert q2.claim() is None
    assert q3.claim() is None
    assert not q2.owned(pending.run_id, (*owner[:3], "foreign", *owner[4:]))
    with SessionLocal() as db:
        recovered = db.get(ExplanationJob, pending.run_id)
        assert recovered.attempt_count == 1 and recovered.projection == {}
    replay = []
    usage_gate.settle_turn(SessionLocal, **args, on_settled=lambda db: replay.append(True))
    assert settlements() == 1 and not replay
    assert q2.owned(pending.run_id, owner).explanation == "23 × 23 = 529"
    assert q2.claim() is None
    with SessionLocal.begin() as db:
        sessions.revoke(db, db.get(sessions.UserSession, sid), commit=False)
    await q2._process(work)
    assert q2.owned(work.run_id, owner).status == "unavailable"
    with SessionLocal() as db:
        assert db.scalar(text("select count(*) from usage_reservations where billing_account_id=:t "
                              "and id<>:settled"),
                         {"t":tenant, "settled":reservation.reservation_id}) == 0
    print("settlement rollback 0, committed 1, replay callbacks 0")
    print("queue lifecycle", ids, "reclaimed", reclaimed.attempt_count, "revoked usage 0")
