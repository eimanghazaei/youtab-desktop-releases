"""The registered reader pins its socket peer and refuses undeclared paths."""

from __future__ import annotations

import socket

import pytest
from app.agents.tools.handlers import registered_read_transport as transport
from app.cognitive.agents.tool_registry import ReadSourceBinding
from app.security import registered_read_worker as worker


def _source() -> ReadSourceBinding:
    return ReadSourceBinding.model_validate({
        "source_id": "owned-source", "version": "v1", "tenant_id": "tenant-a",
        "workspace_id": "workspace-a", "origin": "https://source.example:8443",
        "credential_env": "OWNED_SOURCE_TOKEN", "enabled": True,
        "operations": {
            "account.read": {"path_template": "/v1/accounts/{entity_id}"},
            "orders.open": {"path_template": "/v1/accounts/{entity_id}/open-orders"},
        },
    })


def test_spawn_target_uses_lightweight_security_module():
    assert transport._worker.__module__ == "app.security.registered_read_worker"


def test_private_peer_pinned_after_one_resolution(monkeypatch):
    calls = []

    def resolve(host, port, *, type):
        calls.append((host, port, type))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.28.0.7", 8443))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    url, host, sni = worker._pinned_target(
        _source().origin, "/v1/accounts/AC-104/open-orders", frozenset({"172.28.0.7"})
    )
    assert url == "https://172.28.0.7:8443/v1/accounts/AC-104/open-orders"
    assert host == "source.example:8443" and sni == b"source.example"
    assert calls == [("source.example", 8443, socket.SOCK_STREAM)]


def test_rebinding_or_mixed_dns_answer_refused(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.28.0.7", 8443)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 8443)),
    ])
    with pytest.raises(transport.ReadTransportRefused, match="private_peer_not_approved"):
        worker._pinned_target(
            _source().origin, "/v1/accounts/AC-104", frozenset({"172.28.0.7"})
        )


@pytest.mark.parametrize("path", [
    "/v1/accounts/AC-104/../../admin", "/v1/accounts/AC-104/extra/open-orders",
    "/v1/accounts/AC-104?url=https://other.invalid", "/v1/accounts/AC-104%2Fadmin",
])
def test_undeclared_path_refused_before_socket(path, monkeypatch):
    monkeypatch.setattr(transport.multiprocessing, "get_context", lambda *_args: pytest.fail("child attempted"))
    with pytest.raises(transport.ReadTransportRefused, match="source_path_not_registered"):
        transport.request_registered_read(_source(), path)



def ecb_docs(value="1.2345",day="2026-12-24"):
    xml=(f'<gesmes:Envelope xmlns:gesmes="http://www.gesmes.org/xml/2002-08-01" xmlns="http://www.ecb.int/vocabulary/2002-08-01/eurofxref"><Cube><Cube time="{day}"><Cube currency="USD" rate="{value}"/></Cube></Cube></gesmes:Envelope>').encode()
    csv=("KEY,FREQ,CURRENCY,CURRENCY_DENOM,EXR_TYPE,EXR_SUFFIX,UNIT_MULT,OBS_STATUS,TIME_PERIOD,OBS_VALUE\n"
         f"EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A,0,A,{day},{value}\n").encode()
    return xml,csv


@pytest.mark.parametrize("value",["1.2345","0.000001","1234567890123456.1234567890123456"])
def test_public_ecb_xml_and_csv_independent_exact_dates_and_rate(value):
    from datetime import datetime,timezone
    from fractions import Fraction
    now=datetime(2026,12,25,tzinfo=timezone.utc)
    xml,csv=ecb_docs(value)
    first=worker._ecb_observation(xml,"ecb_daily_xml",now=now)
    second=worker._ecb_observation(csv,"ecb_usd_csv",now=now)
    assert first==second
    row=first["rows"][0]
    assert Fraction(row["rate"])==Fraction(row["rate_exact_fraction"])==Fraction(value)
    assert row["rate_publication_date"]=="2026-12-24" and row["retrieved_on_utc"]=="2026-12-25"


@pytest.mark.parametrize("day,value",[("2026-12-26","1"),("2026-12-17","1"),("20261224","1"),("2026-12-24","NaN"),("2026-12-24","0"),("2026-12-24","-1")])
def test_public_ecb_no_default_for_stale_future_or_invalid_rate(day,value):
    from datetime import datetime,timezone
    for raw,kind in zip(ecb_docs(value,day),("ecb_daily_xml","ecb_usd_csv")):
        with pytest.raises(worker.ReadTransportRefused):
            worker._ecb_observation(raw,kind,now=datetime(2026,12,25,tzinfo=timezone.utc))


def test_public_ecb_entities_duplicates_wrong_direction_and_wrong_series_refuse():
    from datetime import datetime,timezone
    xml,csv=ecb_docs();now=datetime(2026,12,25,tzinfo=timezone.utc)
    bad=[(xml.replace(b'<Cube currency="USD" rate="1.2345"/>',b'<Cube currency="USD" rate="1.2345"/><Cube currency="USD" rate="2"/>'),"ecb_daily_xml"),
         (b'<!DOCTYPE x [<!ENTITY x SYSTEM "file:///etc/passwd">]>'+xml,"ecb_daily_xml"),
         (csv+csv.splitlines(keepends=True)[1],"ecb_usd_csv"),
         (csv.replace(b",USD,EUR,",b",EUR,USD,"),"ecb_usd_csv"),
         (csv.replace(b"EXR.D.USD.EUR.SP00.A",b"EXR.D.GBP.EUR.SP00.A"),"ecb_usd_csv"),
         (csv.replace(b",0,A,",b",0,P,"),"ecb_usd_csv")]
    for raw,kind in bad:
        with pytest.raises(worker.ReadTransportRefused):worker._ecb_observation(raw,kind,now=now)


def test_public_ecb_does_not_send_secrets_and_keeps_transport_boundaries(monkeypatch):
    import httpx,time
    from datetime import datetime,timezone
    seen=[]
    today=datetime.now(timezone.utc).date().isoformat()
    xml,_=ecb_docs(day=today)
    original=httpx.Client
    def reply(request):
        seen.append(request)
        return httpx.Response(200,headers={"Content-Type":"text/xml"},stream=httpx.ByteStream(xml))
    monkeypatch.setattr(worker,"_pinned_target",lambda *_:("https://93.184.216.34/a","www.ecb.europa.eu",b"www.ecb.europa.eu"))
    monkeypatch.setattr(worker.httpx,"Client",lambda **kw:original(transport=httpx.MockTransport(reply),**kw))
    result=worker._read_once("https://www.ecb.europa.eu","/stats/eurofxref/eurofxref-daily.xml",None,frozenset(),None,65536,time.monotonic()+10,"ecb_daily_xml")
    assert "authorization" not in seen[0].headers and result["verified"] is False
    assert result["provenance"]["published_date"]==today
    for changes in (("https://evil.example",None,frozenset()),("https://www.ecb.europa.eu","SECRET",frozenset()),("https://www.ecb.europa.eu",None,frozenset({"127.0.0.1"}))):
        with pytest.raises(worker.ReadTransportRefused):
            worker._read_once(changes[0],"/stats/eurofxref/eurofxref-daily.xml",changes[1],changes[2],None,65536,time.monotonic()+10,"ecb_daily_xml")
    assert len(seen)==1


@pytest.mark.parametrize("status,headers",[(302,{"Content-Type":"text/xml"}),(500,{"Content-Type":"text/xml"}),(200,{"Content-Type":"text/html"}),(200,{"Content-Type":"text/xml","Content-Encoding":"gzip"})])
def test_public_ecb_redirect_status_and_content_guards(monkeypatch,status,headers):
    import httpx,time
    original=httpx.Client
    monkeypatch.setattr(worker,"_pinned_target",lambda *_:("https://93.184.216.34/a","www.ecb.europa.eu",b"www.ecb.europa.eu"))
    monkeypatch.setattr(worker.httpx,"Client",lambda **kw:original(transport=httpx.MockTransport(lambda r:httpx.Response(status,headers=headers,stream=httpx.ByteStream(b"invalid"))),**kw))
    with pytest.raises(worker.ReadTransportRefused):worker._read_once("https://www.ecb.europa.eu","/stats/eurofxref/eurofxref-daily.xml",None,frozenset(),None,65536,time.monotonic()+10,"ecb_daily_xml")


def test_apple_price_matches_visible_prices_without_accepting_other_sources(monkeypatch):
    import time

    import httpx

    origin = worker.APPLE_NL_IPHONE17_ORIGIN
    path = worker.APPLE_NL_IPHONE17_PATH
    source = origin + path
    raw = (
        '<script type="application/ld+json">'
        '{"@type":"Product","name":"iPhone 17","url":"' + source + '",'
        '"offers":[{"@type":"AggregateOffer","lowPrice":800.99,"highPrice":1000,'
        '"priceCurrency":"EUR"}]}</script>'
        '<span class="current_price">€ 800,99</span><span class="current_price">€ 1.000,00</span>'
    ).encode()
    sent = []
    original = httpx.Client

    def reply(request):
        sent.append(request)
        return httpx.Response(200, headers={"Content-Type": "text/html"}, stream=httpx.ByteStream(raw))

    monkeypatch.setattr(worker, "_pinned_target", lambda *_: ("https://93.184.216.34/a", "www.apple.com", b"www.apple.com"))
    monkeypatch.setattr(worker.httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(reply), **kw))
    limits = (1_048_576, time.monotonic() + 10, "apple_nl_iphone17")
    packet = worker._read_once(origin, path, None, frozenset(), None, *limits)
    assert packet["observation"]["rows"][0]["lowest_listed_price"] == "800.99"
    assert packet["verified"] is False
    assert packet["provenance"]["source_url"] == source and packet["provenance"]["fetched_at_utc"]
    assert not {"authorization", "cookie", "referer"} & set(sent[0].headers)
    with pytest.raises(worker.ReadTransportRefused, match="apple_public_contract_invalid"):
        worker._read_once(origin, path + "?q=private", None, frozenset(), None, *limits)
    assert len(sent) == 1
    with pytest.raises(worker.ReadTransportRefused, match="apple_price_offer_unproven"):
        worker._apple_price_observation(raw.replace(b"800,99", b"800,98"))
