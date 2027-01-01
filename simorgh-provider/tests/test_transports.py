"""Controlled protocol conformance, never real Brain/JWT/model performance."""
import asyncio
import json
import pytest
import httpx
from simorgh_provider.backend import Backend, thread_path
from simorgh_provider.http_api import create_app

SSE = b'event: token\ndata: {"delta":"hello"}\n\nevent: error\ndata: {"detail":"NOT_PROVEN"}\n\n'


def make_client(handler):
    backend = Backend("http://canonical.test", transport=httpx.MockTransport(handler))
    from fastapi.testclient import TestClient
    return backend, TestClient(create_app(backend))


@pytest.mark.parametrize("token", [None, "Basic abc", "Bearer ", "Bearer x y"])
def test_missing_auth_never_dispatches(token):
    def forbidden(r): raise AssertionError("No backend dispatch")
    _, client = make_client(forbidden)
    with client:
        result = client.post("/v1/threads", json={}, headers={"Authorization": token} if token else {})
    assert result.status_code == 401


@pytest.mark.parametrize("status", [401, 403, 404, 429, 503])
def test_canonical_denials_preserved(status):
    _, client = make_client(lambda r: httpx.Response(status, json={"detail": "canonical_denial"}))
    with client:
        result = client.post("/v1/threads/t/messages", json={"message": {"content": "test"}}, headers={"Authorization": "Bearer fixture"})
    assert result.status_code == status and result.json()["detail"] == "canonical_denial"


def test_sse_and_payload_are_lossless():
    seen = []
    message = {"content": "test", "files": [{"file_id": "f1"}], "reasoning_effort": "high", "tier": "fixture"}
    def handler(r):
        seen.append((r.url.path, r.headers["Authorization"], json.loads(r.content)))
        return httpx.Response(200, content=SSE, headers={"Content-Type": "text/event-stream"})
    _, client = make_client(handler)
    with client:
        result = client.post("/v1/threads/t/messages", json={"message": message}, headers={"Authorization": "Bearer fixture"})
    assert result.content == SSE
    assert seen == [("/v1/youtab_chat/threads/t/messages", "Bearer fixture", message)]


def test_rest_collect_does_not_claim_verified_success():
    _, client = make_client(lambda r: httpx.Response(200, content=SSE, headers={"Content-Type": "text/event-stream"}))
    with client:
        result = client.post("/v1/threads/t/messages?stream=false", json={"message": {"content": "test"}}, headers={"Authorization": "Bearer fixture"})
    assert result.json()["sse"].encode() == SSE
    assert "outcome" not in result.json() and "success" not in result.json()


def test_identity_override_and_host_rejected():
    def forbidden(r): raise AssertionError("No backend dispatch")
    _, client = make_client(forbidden)
    with client:
        assert client.post("/v1/threads", json={"tenant_id": "B"}, headers={"Authorization": "Bearer fixture"}).status_code == 422
        assert client.get("/health/live", headers={"Host": "evil.example"}).status_code == 400


@pytest.mark.parametrize("value", ["../other", "a/b", "a?tenant=B", "x" * 65, "", "a%2fb"])
def test_thread_path_cannot_escape(value):
    with pytest.raises(ValueError): thread_path(value)


def test_redirect_never_followed_and_backend_unavailable():
    async def check():
        calls=[]
        def redirect(r):
            calls.append(str(r.url));return httpx.Response(307, headers={"Location": "http://other.test"})
        b=Backend("http://canonical.test",transport=httpx.MockTransport(redirect))
        try: assert (await b.create_thread("fixture",None)).status_code==307 and len(calls)==1
        finally: await b.close()
    asyncio.run(check())
    def unavailable(r): raise httpx.ConnectError("fixture", request=r)
    _, client=make_client(unavailable)
    with client:
        result=client.post("/v1/threads",json={},headers={"Authorization":"Bearer fixture"})
    assert result.status_code==503


def test_cancel_or_timeout_closes_upstream():
    class Slow(httpx.AsyncByteStream):
        closed=False
        async def __aiter__(self):
            yield b'event: token\ndata: partial\n\n'
            await asyncio.sleep(1)
        async def aclose(self): self.closed=True
    async def check():
        stream=Slow();b=Backend("http://canonical.test",transport=httpx.MockTransport(lambda r:httpx.Response(200,stream=stream,headers={"content-type":"text/event-stream"})),wall_seconds=.02)
        try:
            with pytest.raises(TimeoutError):await b.collect("fixture","t",{"content":"test"})
            assert stream.closed
        finally:await b.close()
    asyncio.run(check())


def test_parallel_callers_never_share_identity():
    async def check():
        seen=[]
        def handler(r):
            seen.append(r.headers['Authorization']);return httpx.Response(201,json={"thread_id":"t"})
        b=Backend("http://canonical.test",transport=httpx.MockTransport(handler))
        try:
            await asyncio.gather(*(b.create_thread(f"fixture-{i}",None) for i in range(20)))
            assert len(seen)==20 and len(set(seen))==20
        finally:await b.close()
    asyncio.run(check())


def test_non_json_upstream_is_typed_and_never_redirected():
    calls=[]
    def handler(r):
        calls.append(str(r.url))
        return httpx.Response(307, content=b"private upstream page", headers={"Location":"http://other.test"})
    _,client=make_client(handler)
    with client:
        result=client.post("/v1/threads",json={},headers={"Authorization":"Bearer fixture"})
    assert result.status_code==502
    assert result.json()=={"detail":"canonical_non_json_response","upstream_status":307}
    assert len(calls)==1 and b"private" not in result.content


def test_collect_retains_denial_evidence():
    _,client=make_client(lambda r:httpx.Response(403,json={"detail":"owned_thread_required"}))
    with client:
        result=client.post("/v1/threads/t/messages?stream=false",json={"message":{"content":"test"}},headers={"Authorization":"Bearer fixture"})
    assert result.status_code==403
    assert result.json()["body"]=={"detail":"owned_thread_required"}
    assert result.json()["transport_complete"] is False


def test_cancelled_collection_closes_stream_without_retry():
    class Waiting(httpx.AsyncByteStream):
        def __init__(self):self.started=asyncio.Event();self.closed=False
        async def __aiter__(self):
            self.started.set()
            await asyncio.Event().wait()
            yield b"unreachable"
        async def aclose(self):self.closed=True
    async def check():
        stream=Waiting();calls=[]
        def handler(r):
            calls.append(r)
            return httpx.Response(200,stream=stream,headers={"content-type":"text/event-stream"})
        b=Backend("http://canonical.test",transport=httpx.MockTransport(handler))
        try:
            task=asyncio.create_task(b.collect("fixture","t",{"content":"test"}))
            await asyncio.wait_for(stream.started.wait(),1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):await task
            assert stream.closed and len(calls)==1
        finally:await b.close()
    asyncio.run(check())


def test_http_stream_uses_original_deadline_after_headers():
    class Delayed(httpx.AsyncByteStream):
        closed=False
        async def __aiter__(self):
            await asyncio.sleep(.15)
            yield b"unexpected-after-deadline"
        async def aclose(self):self.closed=True
    stream=Delayed()
    async def handler(r):
        await asyncio.sleep(.15)
        return httpx.Response(200,stream=stream,headers={"content-type":"text/event-stream"})
    b=Backend("http://canonical.test",transport=httpx.MockTransport(handler),wall_seconds=.25)
    from fastapi.testclient import TestClient
    with TestClient(create_app(b)) as client:
        result=client.post("/v1/threads/t/messages",json={"message":{"content":"test"}},headers={"Authorization":"Bearer fixture"})
    assert b"canonical_deadline_exceeded" in result.content
    assert b"unexpected-after-deadline" not in result.content and stream.closed
