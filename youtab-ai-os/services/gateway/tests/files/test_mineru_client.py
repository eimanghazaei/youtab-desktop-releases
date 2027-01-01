"""Official Tasks/ZIP contract; private source, identity and resource bounds.

Legacy parse/jobs was removed upstream. Incomplete/truncated/non-UTF8 results
now refuse rather than being presented as complete source evidence.
"""
from __future__ import annotations
import io
import json
import zipfile
import hashlib
import socket
import httpx
import pytest
from app.files import mineru_client as mc

_API="http://mineru.internal:8000"


def _archive(text=b"recognized text", name="markdown.md"):
    out=io.BytesIO()
    with zipfile.ZipFile(out,"w") as z:z.writestr(name,text)
    return out.getvalue()


def _install(monkeypatch, *, text=b"recognized text", status="completed", tier="basic", upload=None, archive=None, handler=None):
    real=httpx.Client
    calls=[]
    monkeypatch.setattr(socket,"getaddrinfo",lambda *a,**k:[(socket.AF_INET,socket.SOCK_STREAM,6,"",("10.1.2.3",8000))])
    monkeypatch.setattr(mc.time,"sleep",lambda *a:None)
    def serve(r):
        calls.append(r)
        assert r.url.host=="10.1.2.3" and r.headers["host"]=="mineru.internal:8000"
        if handler:return handler(r)
        if r.method=="POST":
            body=json.loads(r.content)
            assert body["tier"]=="basic" and body["files"][0]["sha256sum"]==hashlib.sha256(b"source").hexdigest()
            return httpx.Response(202,json={"task_id":"job_a","files":[{"file_id":"file_a","status":"waiting-file","upload":{"url":upload or _API+"/v1/tasks/job_a/uploads/file_a"}}]})
        if r.method=="PUT":
            assert r.content==b"source"
            return httpx.Response(200)
        if r.url.path.endswith("/content"):
            return httpx.Response(200,stream=httpx.ByteStream(archive if archive is not None else _archive(text)))
        return httpx.Response(200,json={"task_id":"job_a","status":status,"files":[{"file_id":"file_a","status":status,"parse":{"tier":tier,"parser_version":"4.5.3"}}]})
    def factory(*args,**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        return real(*args,**kwargs,transport=httpx.MockTransport(serve))
    monkeypatch.setattr(mc.httpx,"Client",factory)
    return calls


def _extract(**kwargs):
    return mc.extract_markdown(data=b"source",filename="source.pdf",api_url=_API,timeout_seconds=30,max_chars=100,**kwargs)


def test_tasks_upload_poll_zip_and_integrity_receipt(monkeypatch):
    calls=_install(monkeypatch,text="نام مشتری\nCustomer name\nKlantnaam".encode())
    receipt={};text=_extract(receipt=receipt)
    assert "Klantnaam" in text
    assert [r.method for r in calls]==["POST","PUT","GET","GET"]
    assert receipt["status"]=="completed" and receipt["parser_version"]=="4.5.3"
    assert receipt["markdown_sha256"]==hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("status",["partial","failed","canceled"])
def test_incomplete_is_never_complete_evidence(monkeypatch,status):
    calls=_install(monkeypatch,status=status)
    with pytest.raises(mc.MineruExtractionError,match="did not complete"):_extract()
    assert not any(r.url.path.endswith("/content") for r in calls)


@pytest.mark.parametrize("text,name,code",[(b"x"*5000,"markdown.md","mineru_output_too_large"),(b"  ","markdown.md","mineru_empty"),(b"\xff","markdown.md","mineru_invalid_output"),(b"text","../markdown.md","mineru_invalid_output"),(b"text","other.txt","mineru_output_too_large")])
def test_archive_bounds_no_truncation_or_replacement(monkeypatch,text,name,code):
    _install(monkeypatch,archive=_archive(text,name))
    with pytest.raises(mc.MineruExtractionError) as exc:_extract()
    assert exc.value.code==code


def test_actual_quality_tier_must_match(monkeypatch):
    _install(monkeypatch,tier="standard")
    with pytest.raises(mc.MineruExtractionError) as exc:_extract()
    assert exc.value.code=="mineru_tier_mismatch"


@pytest.mark.parametrize("url",["https://outside.test/upload",_API+"/v1/tasks/other/uploads/file_a"])
def test_upload_destination_cannot_redirect_customer_bytes(monkeypatch,url):
    calls=_install(monkeypatch,upload=url)
    with pytest.raises(mc.MineruExtractionError) as exc:_extract()
    assert exc.value.code=="mineru_upload_origin_mismatch"
    assert len(calls)==1


@pytest.mark.parametrize("task_id",[None,"../../secret"])
def test_missing_or_malformed_task_id(monkeypatch,task_id):
    _install(monkeypatch,handler=lambda r:httpx.Response(202,json={"task_id":task_id}))
    with pytest.raises(mc.MineruExtractionError) as exc:_extract()
    assert exc.value.code=="mineru_no_job"


def test_upstream_transport_detail_is_masked(monkeypatch,caplog):
    def fail(r):raise httpx.ConnectError("private upstream detail")
    _install(monkeypatch,handler=fail)
    with pytest.raises(mc.MineruExtractionError) as exc:_extract()
    assert exc.value.code=="mineru_unavailable"
    assert "private upstream detail" not in str(exc.value) and "source.pdf" not in caplog.text


def test_transport_timeout_is_typed(monkeypatch):
    def fail(r):raise httpx.ReadTimeout("secret")
    _install(monkeypatch,handler=fail)
    with pytest.raises(mc.MineruExtractionError) as exc:_extract()
    assert exc.value.code=="mineru_timeout"


def test_public_processor_denied_before_customer_upload(monkeypatch):
    monkeypatch.setattr(socket,"getaddrinfo",lambda *a,**k:[(socket.AF_INET,socket.SOCK_STREAM,6,"",("8.8.8.8",8000))])
    with pytest.raises(mc.MineruExtractionError) as exc:_extract()
    assert exc.value.code=="mineru_private_origin_required"


def test_job_failure_preserves_accepted_reference(monkeypatch):
    _install(monkeypatch,status="failed");receipt={}
    with pytest.raises(mc.MineruExtractionError):_extract(receipt=receipt)
    assert receipt["task_id"]=="job_a" and receipt["status"]=="accepted"


def test_streaming_output_stops_at_the_ocr_deadline(monkeypatch):
    clock = {"t": 0.0}
    monkeypatch.setattr(mc.time, "monotonic", lambda: clock["t"])

    class AdvancingStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"first chunk"
            clock["t"] = 11.0
            yield b"second chunk"

    with (
        httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, stream=AdvancingStream())
            )
        ) as client,
        pytest.raises(mc.MineruExtractionError) as err,
    ):
        mc._read_capped(client, f"{_API}/content", 100, deadline=10.0)
    assert err.value.code == "mineru_timeout"

def test_compressed_ocr_output_is_refused_before_decoding():
    with (
        httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    headers={"Content-Encoding": "gzip"},
                    stream=httpx.ByteStream(b"compressed"),
                )
            )
        ) as client,
        pytest.raises(mc.MineruExtractionError) as err,
    ):
        mc._read_capped(client, f"{_API}/content", 100, deadline=mc.time.monotonic() + 1)
    assert err.value.code == "mineru_unsupported_encoding"

def test_first_markdown_file_id_skips_entries_without_markdown():
    job = {
        "files": [
            {"output_files": {"markdown": None}},
            {"output_files": {"markdown": {"file_id": "m2"}}},
        ]
    }
    assert mc._first_markdown_file_id(job) == "m2"
