"""Regression tests for scripts/preflight_public_base_url.py (A02:2025 gate).

These tests verify that the preflight rejects every URL pattern that the
*previous version* of the script wrongly accepted, i.e. the cases where the
old check (urlparse + scheme + hostname-only) passed but the canonical
inference_resource_identifiers() in app/auth/tokens.py would raise ValueError.

The canonical check (tokens.py lines 112-123) requires:
  - scheme == "https"
  - netloc is non-empty
  - username is None  (no userinfo)
  - password is None  (no userinfo)
  - path is falsy     (bare origin; trailing slash stripped before parse)
  - query is falsy
  - fragment is falsy

The preflight also adds a production guard: local/loopback hostnames are
rejected even though inference_resource_identifiers() doesn't check them
(it would only fail at minting time when the origin matches a local address).
"""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Load the preflight module without sys.path pollution.
# ---------------------------------------------------------------------------

_SCRIPT = (
    Path(__file__).parent.parent.parent  # services/gateway
    / "scripts"
    / "preflight_public_base_url.py"
)


def _load_check():
    spec = importlib.util.spec_from_file_location("preflight_public_base_url", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check


_check = _load_check()


def _run(val: str | None) -> int:
    """Set / clear PUBLIC_BASE_URL in the environment, call check(), restore."""
    old = os.environ.get("PUBLIC_BASE_URL", None)
    try:
        if val is None:
            os.environ.pop("PUBLIC_BASE_URL", None)
        else:
            os.environ["PUBLIC_BASE_URL"] = val
        return _check()
    finally:
        if old is None:
            os.environ.pop("PUBLIC_BASE_URL", None)
        else:
            os.environ["PUBLIC_BASE_URL"] = old


# ---------------------------------------------------------------------------
# Cases the old preflight wrongly accepted (must now FAIL).
# These are the regression tests: if any returns 0, the guard has regressed.
# ---------------------------------------------------------------------------

class TestPreviouslyWrongAccepts:
    """Values the old preflight passed but the canonical validator rejects."""

    def test_rejects_url_with_path(self):
        """https://api.example.com/v1 has a path — must fail."""
        assert _run("https://api.example.com/v1") == 1

    def test_rejects_url_with_deep_path(self):
        """https://api.example.com/a/b/c — must fail."""
        assert _run("https://api.example.com/a/b/c") == 1

    def test_rejects_url_with_query(self):
        """https://api.example.com?token=abc — must fail."""
        assert _run("https://api.example.com?token=abc") == 1

    def test_rejects_url_with_fragment(self):
        """https://api.example.com#section — must fail."""
        assert _run("https://api.example.com#section") == 1

    def test_rejects_url_with_username(self):
        """https://user@api.example.com — userinfo present, must fail."""
        assert _run("https://user@api.example.com") == 1

    def test_rejects_url_with_credentials(self):
        """https://user:pass@api.example.com — credentials present, must fail."""
        assert _run("https://user:pass@api.example.com") == 1


# ---------------------------------------------------------------------------
# Cases that must PASS (canonical origin).
# ---------------------------------------------------------------------------

class TestValidAccepts:
    def test_accepts_bare_https_origin(self):
        assert _run("https://api.example.com") == 0

    def test_accepts_bare_https_with_port(self):
        assert _run("https://api.example.com:443") == 0

    def test_accepts_trailing_slash_stripped(self):
        # Trailing slash is stripped before parse — canonical does the same.
        assert _run("https://api.example.com/") == 0

    def test_accepts_subdomain(self):
        assert _run("https://gateway.youtab.io") == 0


# ---------------------------------------------------------------------------
# Cases that must FAIL (baseline security checks).
# ---------------------------------------------------------------------------

class TestBasicRejects:
    def test_rejects_not_set(self):
        assert _run(None) == 1

    def test_rejects_empty(self):
        assert _run("") == 1

    def test_rejects_http_scheme(self):
        assert _run("http://api.example.com") == 1

    def test_rejects_localhost(self):
        assert _run("https://localhost:8080") == 1

    def test_rejects_loopback(self):
        assert _run("https://127.0.0.1:8080") == 1

    def test_rejects_all_zeros(self):
        assert _run("https://0.0.0.0") == 1
