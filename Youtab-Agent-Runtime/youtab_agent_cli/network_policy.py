"""Network boundary for local Desktop children. Non-desktop CLI keeps its policy."""
import ipaddress
import os
import sys
from urllib.parse import urlsplit


def _read_policy():
    if os.getenv("YOUTAB_AGENT_DESKTOP") != "1" and "YOUTAB_DESKTOP_NETWORK_MODE" not in os.environ:
        return "Online", frozenset()
    mode = os.getenv("YOUTAB_DESKTOP_NETWORK_MODE", "Organization")
    if mode not in ("Offline", "Organization", "Online"):
        mode = "Offline"
    endpoints = set()
    if mode == "Organization":
        for item in os.getenv("YOUTAB_ORG_ENDPOINTS", "").split(","):
            try:
                url = urlsplit(item.strip())
                ip = ipaddress.IPv4Address(url.hostname or "")
                if (url.scheme == "https" and url.path in ("", "/") and not url.query
                        and not url.fragment and url.username is None and any(
                            ip in ipaddress.ip_network(net) for net in
                            ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))):
                    endpoints.add((str(ip), url.port or 443))
            except ValueError:
                continue
    return mode, frozenset(endpoints)


MODE, ENDPOINTS = _read_policy()
_LOCAL = {"localhost", "127.0.0.1", "::1"}
_LOCAL_TOOLS = {"calculate_facts", "get_time", "system_version", "tool_search", "tool_describe", "tool_call"}


class NetworkModeDenied(PermissionError):
    """Permanent for this process. Do not retry or fall back to another provider."""


def denial(action):
    return f"{action} is not available in {MODE} mode. Select Online in Settings > About > Network mode."


def tool_denial(name):
    if MODE != "Online" and name not in _LOCAL_TOOLS:
        return denial("This tool")
    return None


def check_provider(base_url):
    if MODE == "Online":
        return
    try:
        url = urlsplit(str(base_url or ""))
        if url.scheme in ("https", "http") and url.username is None and url.hostname in _LOCAL:
            return
        if MODE == "Organization" and url.scheme == "https" and url.username is None and (url.hostname, url.port or 443) in ENDPOINTS:
            return
    except ValueError:
        pass
    raise NetworkModeDenied(denial("This provider"))


def _guard(event, args):
    # A child process does not inherit Python audit hooks. In restricted
    # desktop modes, fail before handing requests to an unguarded executable.
    if event in ("subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.startfile",
                 "os.startfile/2", "os.posix_spawn", "os.fork", "os.forkpty"):
        raise NetworkModeDenied(denial("External processes"))
    if event == "socket.connect" or event == "socket.sendto":
        address = args[1]
        if not isinstance(address, tuple):
            return  # local Unix sockets
        host, port = address[:2]
    elif event == "socket.getaddrinfo":
        host, port = args[:2]
        if host is None:
            return
    elif event in ("socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo"):
        host, port = args[0], None
        if isinstance(host, tuple):
            host = host[0]
    else:
        return
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if host in _LOCAL or (MODE == "Organization" and (host, port) in ENDPOINTS):
        return
    raise NetworkModeDenied(denial("Network access"))


def install():
    if MODE != "Online":
        os.environ["YOUTAB_AGENT_DISABLE_LAZY_INSTALLS"] = "1"
        sys.addaudithook(_guard)
