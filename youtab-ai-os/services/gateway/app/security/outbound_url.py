"""Fail-closed validation and DNS pinning for outbound HTTP targets."""

from __future__ import annotations

import socket
import os
from ipaddress import ip_network
from dataclasses import dataclass
from ipaddress import ip_address
from urllib.parse import urlsplit, urlunsplit


class UnsafeOutboundURLError(ValueError):
    """Raised when an outbound URL can reach a non-public network target."""


@dataclass(frozen=True)
class PinnedOutboundTarget:
    """A URL whose TCP destination is one of the addresses just validated."""

    connect_url: str
    host_header: str
    sni_hostname: bytes


def _resolved_public_addresses(hostname: str, port: int) -> list[str]:
    try:
        literal = ip_address(hostname)
    except ValueError:
        try:
            answers = socket.getaddrinfo(
                hostname,
                port,
                type=socket.SOCK_STREAM,
            )
        except OSError as exc:
            raise UnsafeOutboundURLError("outbound_host_unresolvable") from exc
        addresses = {str(answer[4][0]) for answer in answers}
    else:
        addresses = {str(literal)}

    if not addresses:
        raise UnsafeOutboundURLError("outbound_host_unresolvable")

    parsed_addresses = [ip_address(address) for address in addresses]
    if any(not address.is_global for address in parsed_addresses):
        raise UnsafeOutboundURLError("outbound_address_not_public")

    # Deterministic choice keeps tests and retries stable. The request URL uses
    # this literal, so the HTTP client cannot perform a second DNS lookup.
    parsed_addresses.sort(key=lambda address: (address.version, int(address)))
    return [str(address) for address in parsed_addresses]


def pin_public_http_url(url: str) -> PinnedOutboundTarget:
    """Validate ``url`` and bind the next connection to the validated peer.

    The original hostname remains in the Host header and TLS SNI extension, so
    HTTPS certificate verification still checks the configured engine host.
    """

    try:
        parsed = urlsplit(url)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except (TypeError, ValueError) as exc:
        raise UnsafeOutboundURLError("outbound_url_invalid") from exc

    if parsed.scheme not in {"http", "https"}:
        raise UnsafeOutboundURLError("outbound_scheme_not_allowed")
    if not parsed.hostname:
        raise UnsafeOutboundURLError("outbound_host_required")
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeOutboundURLError("outbound_credentials_not_allowed")

    ascii_hostname = parsed.hostname.encode("idna").decode("ascii")
    addresses = _resolved_public_addresses(ascii_hostname, port)
    peer = ip_address(addresses[0])
    peer_host = f"[{peer}]" if peer.version == 6 else str(peer)
    explicit_port = parsed.port is not None
    connect_netloc = f"{peer_host}:{port}" if explicit_port else peer_host

    original_host = ascii_hostname
    if ":" in original_host and not original_host.startswith("["):
        original_host = f"[{original_host}]"
    host_header = f"{original_host}:{port}" if explicit_port else original_host

    return PinnedOutboundTarget(
        connect_url=urlunsplit(
            (parsed.scheme, connect_netloc, parsed.path, parsed.query, "")
        ),
        host_header=host_header,
        sni_hostname=ascii_hostname.encode("ascii"),
    )


def validate_public_http_url(url: str) -> str:
    """Validate a stored endpoint; live requests must use ``pin_public_http_url``."""

    pin_public_http_url(url)
    return url


def pin_local_inference_url(url: str, *, allowed_origins: str | None = None) -> PinnedOutboundTarget:
    """Owner-approved local inference only; pin DNS before any customer payload.

    This is stricter than a provider-name check: even an Ollama-labelled Engine
    cannot send data to a public address. The operator allowlist contains exact
    origins, not wildcards. Invalid/missing peers fail closed; no cloud fallback.
    """
    try:
        parsed = urlsplit(url)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or parsed.query or parsed.fragment):
            raise ValueError()
        def origin(value):
            part = urlsplit(value)
            if (part.scheme not in {"http", "https"} or not part.hostname
                    or part.username is not None or part.password is not None
                    or part.path not in {"", "/"} or part.query or part.fragment):
                raise ValueError()
            return (part.scheme, part.hostname.lower(), part.port or (443 if part.scheme == "https" else 80))
        configured = allowed_origins if allowed_origins is not None else os.environ.get("SIMORGH_LOCAL_MODEL_ORIGINS",
            "http://127.0.0.1:11434,http://localhost:11434,http://host.docker.internal:11434")
        allowed = {origin(value.strip()) for value in configured.split(",") if value.strip()}
        if (parsed.scheme, parsed.hostname.lower(), port) not in allowed:
            raise UnsafeOutboundURLError("private_data_model_origin_denied")
        try:
            peers = {ip_address(parsed.hostname)}
        except ValueError:
            peers = {ip_address(answer[4][0]) for answer in socket.getaddrinfo(
                parsed.hostname, port, type=socket.SOCK_STREAM)}
        private_ranges = tuple(ip_network(value) for value in (
            "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8",
            "100.64.0.0/10", "::1/128", "fc00::/7"))
        if not peers or any(not any(peer.version == subnet.version and peer in subnet
                                   for subnet in private_ranges) for peer in peers):
            raise UnsafeOutboundURLError("private_data_model_peer_denied")
        peer = sorted(peers, key=lambda value: (value.version, int(value)))[0]
        netloc = f"[{peer}]:{port}" if peer.version == 6 else f"{peer}:{port}"
        host = parsed.hostname.encode("idna").decode("ascii")
        authority = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        return PinnedOutboundTarget(
            connect_url=urlunsplit((parsed.scheme, netloc, parsed.path, "", "")),
            host_header=authority, sni_hostname=host.encode("ascii"))
    except UnsafeOutboundURLError:
        raise
    except (ValueError, TypeError, OSError, UnicodeError) as exc:
        raise UnsafeOutboundURLError("private_data_model_endpoint_invalid") from exc
