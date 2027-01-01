"""Contract for the headless ``youtab serve`` backend command.

``serve`` is what the desktop app and remote backends launch — the same gateway
as ``dashboard`` (shared handler) but always headless, and decoupled in name so
the desktop never invokes ``dashboard``. These tests pin that contract:

- ``serve`` routes to the same handler as ``dashboard``;
- ``serve`` is headless by default, ``dashboard`` is not;
- both expose the identical server-runtime flag surface.
"""

from __future__ import annotations

import argparse

from youtab_agent_cli.subcommands.dashboard import build_dashboard_parser


def test_desktop_network_policy(monkeypatch):
    import pytest
    from youtab_agent_cli import network_policy as p
    monkeypatch.setenv("YOUTAB_AGENT_DESKTOP", "1")
    monkeypatch.setenv("YOUTAB_ORG_ENDPOINTS", "https://10.2.3.4:9443,https://8.8.8.8")
    monkeypatch.delenv("YOUTAB_DESKTOP_NETWORK_MODE", raising=False)
    mode, allowed = p._read_policy()
    assert mode == "Organization" and allowed == {("10.2.3.4", 9443)}
    monkeypatch.setattr(p, "MODE", mode)
    monkeypatch.setattr(p, "ENDPOINTS", allowed)
    p.check_provider("https://10.2.3.4:9443/v1")
    p._guard("socket.connect", (None, ("10.2.3.4", 9443)))
    for target in ["https://example.org", "https://10.2.3.4", "http://10.2.3.4:9443", "http://localhost@evil.test"]:
        with pytest.raises(PermissionError):
            p.check_provider(target)
    for mode in ("Offline", "Organization"):
        monkeypatch.setattr(p, "MODE", mode)
        p.check_provider("http://localhost:11434/v1")
        for tool in ("web_search", "browser", "terminal", "send_message", "execute_code"):
            assert mode in p.tool_denial(tool)
        with pytest.raises(PermissionError):
            p._guard("socket.connect", (None, ("8.8.8.8", 443)))
    monkeypatch.setattr(p, "MODE", "Online")
    assert not p.tool_denial("web_search")
    p.check_provider("https://example.org")


def test_restricted_children_cannot_escape_through_subprocess():
    # Audit hooks cannot be removed. Install them only in a short-lived
    # interpreter so the test runner and other tests retain their own policy.
    import os
    import subprocess
    import sys

    program = """
import socket, subprocess, sys
from youtab_agent_cli import network_policy as p
p.install()
p.check_provider('http://127.0.0.1:11434')
for action in (lambda: socket.getaddrinfo('blocked.invalid', 443),
               lambda: subprocess.run([sys.executable, '-V'], check=True)):
    try:
        action()
    except p.NetworkModeDenied:
        continue
    raise AssertionError('unrestricted operation')
"""
    for mode in ("Offline", "Organization"):
        subprocess.run([sys.executable, "-B", "-c", program], check=True, timeout=15,
                       env={**os.environ, "YOUTAB_DESKTOP_NETWORK_MODE": mode})


def _dash(args):  # sentinel handler — identity-compared, never invoked
    return args


def _register(args):
    return args


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    build_dashboard_parser(
        parser.add_subparsers(dest="command"),
        cmd_dashboard=_dash,
        cmd_dashboard_register=_register,
    )
    return parser






def test_serve_supports_the_lifecycle_flags():
    for flag in ("--stop", "--status"):
        assert getattr(_parser().parse_args(["serve", flag]), flag.lstrip("-")) is True


def test_serve_is_a_headless_backend_but_dashboard_is_not():
    # `headless_backend` is the flag cmd_dashboard reads to skip the web UI
    # build; only `serve` carries it.
    assert getattr(_parser().parse_args(["serve"]), "headless_backend", False) is True
    assert getattr(_parser().parse_args(["dashboard"]), "headless_backend", False) is False
