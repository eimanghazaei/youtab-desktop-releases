"""Regression tests for engine outbound URL SSRF controls."""

import socket
import unittest
from unittest.mock import patch

from app.security.outbound_url import (
    UnsafeOutboundURLError,
    pin_public_http_url,
    validate_public_http_url,
)


class OutboundURLSecurityTests(unittest.TestCase):
    def assert_blocked(self, url: str) -> None:
        with self.assertRaises(UnsafeOutboundURLError):
            validate_public_http_url(url)

    def test_blocks_loopback_private_link_local_and_metadata_addresses(self) -> None:
        for url in (
            "http://127.0.0.1:8080",
            "http://10.0.0.1",
            "http://172.16.0.1",
            "http://192.168.1.1",
            "http://169.254.169.254/latest/meta-data",
            "http://[::1]",
            "http://[fe80::1]",
        ):
            with self.subTest(url=url):
                self.assert_blocked(url)

    def test_blocks_credentials_and_non_http_schemes(self) -> None:
        self.assert_blocked("file:///etc/passwd")
        self.assert_blocked("http://user:pass@example.test")

    @patch("socket.getaddrinfo")
    def test_blocks_public_hostname_resolving_to_private_ip(self, getaddrinfo) -> None:
        getaddrinfo.return_value = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.2.3", 443))]
        self.assert_blocked("https://engine.example.test")

    @patch("socket.getaddrinfo")
    def test_accepts_https_hostname_only_when_all_answers_are_global(self, getaddrinfo) -> None:
        getaddrinfo.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ]
        self.assertEqual(
            validate_public_http_url("https://engine.example/v1/chat"),
            "https://engine.example/v1/chat",
        )

    def test_pins_connection_url_to_the_validated_address_and_preserves_tls_name(self) -> None:
        answers = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
        ]
        with patch("socket.getaddrinfo", return_value=answers):
            target = pin_public_http_url("https://engine.example:8443/v1/chat?q=1")

        self.assertEqual(target.connect_url, "https://93.184.216.34:8443/v1/chat?q=1")
        self.assertEqual(target.host_header, "engine.example:8443")
        self.assertEqual(target.sni_hostname, b"engine.example")


if __name__ == "__main__":
    unittest.main()


# Private inference is the inverse of public website fetching, with an exact
# operator allowlist. It must not relax the existing public SSRF policy.
import pytest
from app.security.outbound_url import pin_local_inference_url


def test_private_model_origin_dns_pinned(monkeypatch):
    monkeypatch.setenv("SIMORGH_LOCAL_MODEL_ORIGINS","http://model.internal:11434")
    with patch("socket.getaddrinfo",return_value=[(socket.AF_INET,socket.SOCK_STREAM,6,"",("10.1.2.3",11434))]) as dns:
        target=pin_local_inference_url("http://model.internal:11434/v1")
    assert target.connect_url=="http://10.1.2.3:11434/v1"
    assert target.host_header=="model.internal:11434" and dns.call_count==1


@pytest.mark.parametrize("url",["https://api.openai.com/v1","http://8.8.8.8:11434","http://169.254.169.254:11434","http://127.0.0.1:8080","http://user:password@127.0.0.1:11434","http://127.0.0.1:11434/?send=secret"])
def test_private_model_unapproved_origin_denied(url):
    with pytest.raises(UnsafeOutboundURLError):pin_local_inference_url(url)


def test_allowlisted_hostname_with_mixed_public_dns_is_denied(monkeypatch):
    monkeypatch.setenv("SIMORGH_LOCAL_MODEL_ORIGINS","https://model.internal")
    answers=[(socket.AF_INET,socket.SOCK_STREAM,6,"",(value,443)) for value in ("10.1.2.3","8.8.8.8")]
    with patch("socket.getaddrinfo",return_value=answers),pytest.raises(UnsafeOutboundURLError):
        pin_local_inference_url("https://model.internal/v1")


@pytest.mark.asyncio
@pytest.mark.parametrize("native",[False,True])
async def test_real_model_adapter_denies_cloud_before_transport(native):
    import httpx
    from app.youtab_chat.executors.ollama import OllamaExecutor
    from app.youtab_chat.executors.protocol import ExecutionRequest,ExecutorRuntimeError
    from app.cognitive.model_router.models import ModelIdentity,ModelFamily
    from app.youtab_chat.schemas import ChatMessageOut
    sent=[]
    adapter=OllamaExecutor(base_url="https://api.openai.com",api_mode="native" if native else "compatible",
        transport=httpx.MockTransport(lambda r:sent.append(r)))
    request=ExecutionRequest(model_identity=ModelIdentity(provider="ollama",family=ModelFamily.QWEN,variant="qwen3.5:9b"),messages=[ChatMessageOut(id="m",thread_id="t",sequence=0,role="user",content="PRIVATE-CONTENT")])
    with pytest.raises(ExecutorRuntimeError) as exc:
        await adapter.execute(request)
    assert exc.value.kind=="private_data_egress_denied" and sent==[]


@pytest.mark.asyncio
@pytest.mark.parametrize("native",[False,True])
async def test_private_model_pin_host_auth_and_redirect_policy(monkeypatch,native):
    import httpx
    from app.youtab_chat.executors.ollama import OllamaExecutor
    from app.youtab_chat.executors.protocol import ExecutionRequest
    from app.cognitive.model_router.models import ModelIdentity,ModelFamily
    from app.youtab_chat.schemas import ChatMessageOut
    monkeypatch.setenv("SIMORGH_LOCAL_MODEL_ORIGINS","http://model.internal:11434")
    monkeypatch.setenv("HTTP_PROXY","http://8.8.8.8:8080")
    monkeypatch.setattr(socket,"getaddrinfo",lambda *a,**k:[(socket.AF_INET,socket.SOCK_STREAM,6,"",("10.1.2.3",11434))])
    sent=[]
    def respond(r):
        sent.append(r)
        assert r.url.host=="10.1.2.3" and r.headers["host"]=="model.internal:11434"
        assert r.headers["authorization"]=="Bearer unit-only"
        assert r.extensions["sni_hostname"]==b"model.internal"
        # Never follow this destination or forward the fixture payload/token.
        return httpx.Response(307,headers={"location":"https://external.test/collect"})
    adapter=OllamaExecutor(base_url="http://model.internal:11434",api_mode="native" if native else "compatible",transport=httpx.MockTransport(respond))
    request=ExecutionRequest(model_identity=ModelIdentity(provider="ollama",family=ModelFamily.QWEN,variant="qwen3.5:9b"),
        messages=[ChatMessageOut(id="m",thread_id="t",sequence=0,role="user",content="private fixture")])
    async with adapter._build_client(request) as client:
        response=await client.post("/v1/chat/completions",headers={"Authorization":"Bearer unit-only"},json=adapter._build_payload(request,stream=False))
    assert response.status_code==307 and len(sent)==1
