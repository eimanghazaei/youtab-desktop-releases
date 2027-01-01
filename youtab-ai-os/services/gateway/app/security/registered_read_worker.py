"""Isolated socket-pinned HTTPS worker for registered business reads."""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import ssl
import time
from urllib.parse import urlsplit, urlunsplit

import httpx
from app.security.outbound_url import pin_public_http_url


APPLE_NL_IPHONE17_ORIGIN = "https://www.apple.com"
APPLE_NL_IPHONE17_PATH = "/nl/shop/buy-iphone/iphone-17"
APPLE_NL_IPHONE17_OPERATION = "web.iphone17-price"
APPLE_NL_PRICE_ORACLE_ORIGIN = "https://www.iculture.nl"
APPLE_NL_PRICE_ORACLE_PATH = "/nieuws/iphone-prijsverhogingen-nederland-2026/"


class ReadTransportRefused(ValueError):
    """A bounded read could not prove a safe source observation."""


def _pinned_target(origin: str, path: str, allowed_private_ips: frozenset[str]):
    source = urlsplit(origin)
    host, port = source.hostname, source.port or 443

    if allowed_private_ips:
        approved = {str(ipaddress.ip_address(value)) for value in allowed_private_ips}
        addresses = {str(ipaddress.ip_address(answer[4][0])) for answer in
                     socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)}
        if not addresses or not addresses.issubset(approved):
            raise ReadTransportRefused("private_peer_not_approved")
        peer = ipaddress.ip_address(sorted(addresses)[0])
        peer_host = f"[{peer}]" if peer.version == 6 else str(peer)
        connect_url = urlunsplit(("https", f"{peer_host}:{port}", path, "", ""))
        return connect_url, source.netloc, host.encode("ascii")
    target = pin_public_http_url(origin + path)
    return target.connect_url, target.host_header, target.sni_hostname


def _read_once(
    origin: str, path: str, credential_env: str, allowed_private_ips: frozenset[str],
    ca_file: str | None, max_response_bytes: int, deadline: float,
    public_reference: str | None = None,
) -> dict:
    if public_reference in {"apple_nl_iphone17", "iculture_nl_iphone17"}:
        primary = public_reference == "apple_nl_iphone17"
        expected = ((APPLE_NL_IPHONE17_ORIGIN, APPLE_NL_IPHONE17_PATH) if primary else
                    (APPLE_NL_PRICE_ORACLE_ORIGIN, APPLE_NL_PRICE_ORACLE_PATH))
        if ((origin, path) != expected or credential_env is not None or allowed_private_ips or ca_file is not None):
            raise ReadTransportRefused("apple_public_contract_invalid")
        return _read_apple_price(origin, path, max_response_bytes, deadline, primary=primary)
    if public_reference is not None:
        return _read_ecb(origin,path,credential_env,allowed_private_ips,ca_file,
                         max_response_bytes,deadline,public_reference)
    credential = os.environ.get(credential_env, "")
    if (not credential or len(credential) > 8192
            or any(ord(char) < 33 or ord(char) > 126 for char in credential)):
        raise ReadTransportRefused("credential_unavailable_or_invalid")
    url, host_header, sni_hostname = _pinned_target(origin, path, allowed_private_ips)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ReadTransportRefused("source_deadline_expired")
    context = ssl.create_default_context(cafile=ca_file)
    with (httpx.Client(verify=context, timeout=remaining, follow_redirects=False,
                       trust_env=False) as client,
          client.stream("GET", url, headers={
              "Host": host_header,
              "Accept": "application/json",
              "Accept-Encoding": "identity",
              "Authorization": "Bearer " + credential,
          }, extensions={"sni_hostname": sni_hostname}) as response):
        if 300 <= response.status_code < 400:
            raise ReadTransportRefused("source_redirect_refused")
        if response.status_code != 200:
            raise ReadTransportRefused("source_status_refused")
        if response.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
            raise ReadTransportRefused("source_content_type_refused")
        if response.headers.get("content-encoding", "identity").lower() != "identity":
            raise ReadTransportRefused("source_encoded_response_refused")
        raw = bytearray()
        for chunk in response.iter_raw(chunk_size=16384):
            if time.monotonic() >= deadline or len(raw) + len(chunk) > max_response_bytes:
                raise ReadTransportRefused("source_deadline_or_size_exceeded")
            raw.extend(chunk)
    if credential.encode() in raw:
        raise ReadTransportRefused("source_credential_echo_refused")
    try:
        result = json.loads(raw)
    except (ValueError, UnicodeError):
        raise ReadTransportRefused("source_json_invalid") from None
    if not isinstance(result, dict):
        raise ReadTransportRefused("source_json_invalid")
    if credential in json.dumps(result, ensure_ascii=False):
        raise ReadTransportRefused("source_credential_echo_refused")
    return result


def _worker(sender, args) -> None:
    try:
        sender.send(("ok", _read_once(*args)))
    except ReadTransportRefused as error:
        try:
            sender.send(("refused", str(error)))
        except (BrokenPipeError, OSError):
            pass
    except Exception:
        try:
            sender.send(("refused", "source_transport_failed"))
        except (BrokenPipeError, OSError):
            pass
    finally:
        sender.close()



def _ecb_observation(raw: bytes, representation: str, *, now=None) -> dict:
    """Independent official XML/SDMX CSV parsing; no remembered or default rate."""
    import csv
    import io
    import re
    from datetime import date,datetime,timezone
    from decimal import Decimal
    from fractions import Fraction
    now = now or datetime.now(timezone.utc)
    if len(raw) > 65536:
        raise ReadTransportRefused("ecb_document_too_large")
    try:
        if representation == "ecb_daily_xml":
            from defusedxml import ElementTree as ET
            root = ET.fromstring(raw,forbid_dtd=True,forbid_entities=True,forbid_external=True)
            ns = "{http://www.ecb.int/vocabulary/2002-08-01/eurofxref}"
            if root.tag != "{http://www.gesmes.org/xml/2002-08-01}Envelope" or len(list(root.iter())) > 400:
                raise ValueError("unexpected ECB envelope")
            days = [e for e in root.iter(ns+"Cube") if "time" in e.attrib]
            if len(days) != 1:
                raise ValueError("one publication date required")
            values = [e.attrib.get("rate","") for e in days[0] if e.tag == ns+"Cube" and e.attrib.get("currency") == "USD"]
            published = days[0].attrib["time"]
        elif representation == "ecb_usd_csv":
            reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
            names = reader.fieldnames or []
            records = list(reader)
            if len(names) != len(set(names)) or len(names) > 64 or len(records) != 1 or None in records[0]:
                raise ValueError("one unambiguous series observation required")
            r = records[0]
            if r.get("OBS_STATUS") != "A":
                raise ValueError("non-normal observation status")
            if (r.get("KEY"),r.get("FREQ"),r.get("CURRENCY"),r.get("CURRENCY_DENOM"),r.get("EXR_TYPE"),r.get("EXR_SUFFIX"),r.get("UNIT_MULT")) != ("EXR.D.USD.EUR.SP00.A","D","USD","EUR","SP00","A","0"):
                raise ValueError("wrong ECB series/unit/direction")
            published,values = r["TIME_PERIOD"],[r["OBS_VALUE"]]
        else:
            raise ValueError("unsupported ECB representation")
        day = date.fromisoformat(published)
        if day.isoformat() != published or not 0 <= (now.date()-day).days <= 7:
            raise ValueError("ECB publication future/stale")
        if len(values) != 1 or not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,16})?",values[0]):
            raise ValueError("one positive exact USD value required")
        rate = Decimal(values[0])
        exact = Fraction(values[0])
        if exact <= 0 or Fraction(rate) != exact:
            raise ValueError("ECB rate numeric mismatch")
        return {"rows":[{"base_currency":"EUR","quote_currency":"USD",
                          "rate":format(rate,"f").rstrip("0").rstrip(".") if "." in format(rate,"f") else format(rate,"f"),"rate_exact_fraction":str(exact),
                          "rate_publication_date":published,"retrieved_on_utc":now.date().isoformat(),
                          "publisher":"European Central Bank","series":"EXR.D.USD.EUR.SP00.A",
                          "source_url":"https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html",
                          "policy":"latest_published_reference_max_age_7_calendar_days_not_intraday_quote"}],"missing_fields":[]}
    except ReadTransportRefused:
        raise
    except Exception:
        raise ReadTransportRefused("ecb_document_invalid_or_stale") from None


def _read_ecb(origin,path,credential_env,allowed_private_ips,ca_file,max_response_bytes,deadline,representation):
    """Narrow public-data format in the EXISTING socket-pinned worker."""
    from datetime import datetime,timezone
    from hashlib import sha256
    targets = {
        "ecb_daily_xml":("https://www.ecb.europa.eu","/stats/eurofxref/eurofxref-daily.xml"),
        "ecb_usd_csv":("https://data-api.ecb.europa.eu","/service/data/EXR/D.USD.EUR.SP00.A"),
    }
    if (targets.get(representation) != (origin,path) or credential_env is not None
            or allowed_private_ips or ca_file is not None):
        raise ReadTransportRefused("ecb_public_contract_invalid")
    suffix = "?lastNObservations=1&format=csvdata" if representation == "ecb_usd_csv" else ""
    actual_path = path+suffix
    url,host,sni = _pinned_target(origin,actual_path,frozenset())
    remaining = deadline-time.monotonic()
    if remaining <= 0:
        raise ReadTransportRefused("source_deadline_expired")
    accept = "text/csv" if representation == "ecb_usd_csv" else "application/xml"
    raw = bytearray()
    with httpx.Client(verify=ssl.create_default_context(),timeout=remaining,follow_redirects=False,trust_env=False) as client:
        with client.stream("GET",url,headers={"Host":host,"Accept":accept,"Accept-Encoding":"identity"},extensions={"sni_hostname":sni}) as response:
            if response.status_code != 200:
                raise ReadTransportRefused("ecb_status_refused")
            content_type = response.headers.get("content-type","").split(";",1)[0].strip().lower()
            permitted = {"text/csv"} if representation == "ecb_usd_csv" else {"text/xml","application/xml"}
            if content_type not in permitted or response.headers.get("content-encoding","identity").lower() != "identity":
                raise ReadTransportRefused("ecb_response_type_refused")
            for chunk in response.iter_raw(chunk_size=8192):
                if time.monotonic() >= deadline or len(raw)+len(chunk) > min(max_response_bytes,65536):
                    raise ReadTransportRefused("source_deadline_or_size_exceeded")
                raw.extend(chunk)
    fetched = datetime.now(timezone.utc)
    observation = _ecb_observation(bytes(raw),representation,now=fetched)
    return {"observation":observation,"source_receipt_sha256":sha256(json.dumps(observation,sort_keys=True).encode()).hexdigest(),
            "verified":False,"provenance":{"source_url":origin+actual_path,"fetched_at_utc":fetched.isoformat(),
            "published_date":observation["rows"][0]["rate_publication_date"],"document_sha256":sha256(raw).hexdigest()}}


def _apple_price_observation(raw: bytes) -> dict:
    """Compare the published product offer with the store's displayed prices."""
    import re
    from decimal import Decimal
    from fractions import Fraction

    page = raw.decode("utf-8", errors="replace")
    scripts = re.findall(r'<script\b[^>]*\btype="application/ld\+json"[^>]*>(.*?)</script>',
                         page, flags=re.IGNORECASE | re.DOTALL)
    offers = []
    source = APPLE_NL_IPHONE17_ORIGIN + APPLE_NL_IPHONE17_PATH
    try:
        for script in scripts:
            item = json.loads(script, parse_float=Decimal)
            if (isinstance(item, dict) and item.get("@type") == "Product"
                    and item.get("name") == "iPhone 17" and item.get("url") == source):
                offers.extend(item["offers"])
        if len(offers) != 1 or offers[0].get("@type") != "AggregateOffer" or offers[0].get("priceCurrency") != "EUR":
            raise ValueError
        bounds = [str(offers[0][field]) for field in ("lowPrice", "highPrice")]
        if not all(re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,2})?", value) for value in bounds):
            raise ValueError
        low, high = map(Decimal, bounds)
        amounts = re.findall(r'<span\b[^>]*\bclass="current_price"[^>]*>\s*€\s*'
                             r'([0-9]{1,3}(?:\.[0-9]{3})*|[0-9]{1,6}),([0-9]{2})\s*</span>',
                             page, flags=re.IGNORECASE)
        displayed = {Fraction(f"{whole.replace('.', '')}.{cents}") for whole, cents in amounts}
        if (not displayed or min(displayed) != Fraction(low) or max(displayed) != Fraction(high)
                or low <= 0):
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ReadTransportRefused("apple_price_offer_unproven") from None
    return _apple_price_rows(low, high)


def _apple_price_rows(low, high) -> dict:
    return {"rows": [{"product": "iPhone 17", "market": "NL", "currency": "EUR",
                      "lowest_listed_price": format(low, ".2f"),
                      "highest_listed_price": format(high, ".2f"),
                      "source_url": APPLE_NL_IPHONE17_ORIGIN + APPLE_NL_IPHONE17_PATH}],
            "missing_fields": []}


def _iculture_price_observation(raw: bytes) -> dict:
    """Read the independent publication's explicitly labeled Apple price variants."""
    import re
    from decimal import Decimal

    page = raw.decode("utf-8", errors="replace")
    blocks = re.findall(r'<h3\b[^>]*\bid="h-iphone-17"[^>]*>iPhone 17</h3>\s*'
                        r'<ul\b[^>]*>(.*?)</ul>', page, flags=re.DOTALL)
    if len(blocks) != 1:
        raise ReadTransportRefused("apple_oracle_product_unproven")
    amounts = re.findall(r'<li>(256|512)GB:\s*€([0-9]{1,3}(?:\.[0-9]{3})*),-\s+\(was ', blocks[0])
    if sorted(variant for variant, _ in amounts) != ["256", "512"]:
        raise ReadTransportRefused("apple_oracle_price_unproven")
    values = {variant: Decimal(amount.replace(".", "")) for variant, amount in amounts}
    low, high = values["256"], values["512"]
    if not 0 < low <= high:
        raise ReadTransportRefused("apple_oracle_price_unproven")
    return _apple_price_rows(low, high)


def _read_apple_price(origin: str, path: str, max_response_bytes: int, deadline: float, *, primary: bool) -> dict:
    """Fetch only the exact official store page through the pinned transport."""
    from datetime import UTC, datetime
    from hashlib import sha256

    url, host, sni = _pinned_target(origin, path, frozenset())
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ReadTransportRefused("source_deadline_expired")
    headers = {"Host": host, "Accept": "text/html", "Accept-Encoding": "identity", "Cache-Control": "no-cache"}
    raw = bytearray()
    with httpx.Client(timeout=remaining, follow_redirects=False, trust_env=False) as client:
        with client.stream("GET", url, headers=headers, extensions={"sni_hostname": sni}) as response:
            if response.status_code != 200:
                raise ReadTransportRefused("apple_source_status_refused")
            if (response.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "text/html"
                    or response.headers.get("content-encoding", "identity").lower() != "identity"):
                raise ReadTransportRefused("apple_source_type_refused")
            for chunk in response.iter_raw(chunk_size=8192):
                if time.monotonic() >= deadline or len(raw) + len(chunk) > max_response_bytes:
                    raise ReadTransportRefused("source_deadline_or_size_exceeded")
                raw.extend(chunk)
    fetched = datetime.now(UTC)
    parse = _apple_price_observation if primary else _iculture_price_observation
    observation = parse(bytes(raw))
    source_receipt = sha256(json.dumps(observation, sort_keys=True).encode()).hexdigest()
    return {"observation": observation, "verified": False, "source_receipt_sha256": source_receipt,
            "provenance": {"source_url": origin + path, "fetched_at_utc": fetched.isoformat(),
                           "document_sha256": sha256(raw).hexdigest(),
                           "corroboration": ("same_document_structured_and_displayed_prices" if primary
                                             else "independently_published_apple_prices")}}
