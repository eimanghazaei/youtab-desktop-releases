"""Where a paying customer is sent back to — an open-redirect surface.

`AGENT_CALL_TOPUP_REDIRECT_URL` is operator config, but it is written into a
Mollie payload and Mollie points the customer's browser at it. That makes it a
redirect target, and a redirect target is attacker-reachable the moment anyone
can influence the environment: a leaked deploy variable, a bad merge, a stanza
copied from somewhere else. It is validated as untrusted input rather than
trusted as settings.

The second defect here was not security but plain harm: the fallback was
`f"{base}/v1/agent-call/wallet"`, an AUTHENTICATED API route. A customer who
had just paid was redirected to a JSON auth error — the worst moment to show
one, because the money is gone and the page says nothing about credit.
"""

from __future__ import annotations

import pytest
from app.agent_call_wallet import routes

VAR = "AGENT_CALL_TOPUP_REDIRECT_URL"
GOOD = "https://youtab.io/web-os/?app=call"


# ------------------------------------------------------------------ accepted


@pytest.mark.parametrize(
    "url",
    [
        GOOD,
        "https://youtab.io/web-os/",
        "https://www.youtab.io/web-os/?app=call",
        "https://api.youtab.io/v1/agent-call/wallet",  # allowed host, see below
        "https://youtab.io:443/web-os/?app=call",
    ],
)
def test_our_own_https_hosts_are_accepted(url):
    assert routes.validated_redirect_url(url) == url


def test_the_value_is_returned_unchanged_never_rewritten():
    """A target that needed rewriting to be safe is one nobody reviewed."""
    assert routes.validated_redirect_url(GOOD) is not None
    assert routes.validated_redirect_url(GOOD) == GOOD


# ------------------------------------------------------------------ refused


@pytest.mark.parametrize(
    ("url", "because"),
    [
        ("http://youtab.io/web-os/", "must be https"),
        ("//evil.com/web-os/", "scheme-relative"),
        ("https://youtab.io@evil.com/", "userinfo"),
        ("https://youtab.io%40evil.com@evil.com/", "userinfo"),
        ("https://evil.com/", "not one of our own hosts"),
        # The two shapes a naive `endswith("youtab.io")` lets through.
        ("https://youtab.io.evil.com/", "not one of our own hosts"),
        ("https://notyoutab.io/", "not one of our own hosts"),
        ("https://youtab.io.evil.com:443/x", "not one of our own hosts"),
        ("https://evil.com?x=@youtab.io", "not one of our own hosts"),
        ("https://evil.com#@youtab.io", "not one of our own hosts"),
        ("ftp://youtab.io/", "must be https"),
        ("javascript:alert(1)", "must be https"),
        ("", "empty"),
        ("   ", "empty"),
    ],
)
def test_everything_else_fails_closed(url, because):
    with pytest.raises(routes.UnsafeRedirect) as raised:
        routes.validated_redirect_url(url)
    assert because in str(raised.value), (url, str(raised.value))


@pytest.mark.parametrize(
    "url",
    [
        "https://youtab.io\\@evil.com/",  # also carries userinfo
        "https://youtab.io\\evil.com/",  # backslash alone, no `@`
    ],
)
def test_a_backslash_in_the_authority_is_refused(url):
    """Browsers and naive parsers disagree about where `\\` ends the authority,
    so it is refused before anything tries to interpret one."""
    with pytest.raises(routes.UnsafeRedirect, match="backslash"):
        routes.validated_redirect_url(url)


def test_a_trailing_dot_cannot_smuggle_a_different_host():
    """`youtab.io.` and `youtab.io` resolve the same; `evil.com.` must not pass."""
    assert routes.validated_redirect_url("https://youtab.io./x") is not None
    with pytest.raises(routes.UnsafeRedirect):
        routes.validated_redirect_url("https://evil.com./x")


@pytest.mark.parametrize("host", ["YOUTAB.IO", "YouTab.Io"])
def test_host_comparison_is_case_insensitive(host):
    assert routes.validated_redirect_url(f"https://{host}/web-os/") is not None


# ------------------------------------------------------- the resolved value


def test_an_unset_variable_falls_back_to_the_web_os_panel(monkeypatch):
    monkeypatch.delenv(VAR, raising=False)
    assert routes.topup_redirect_url() == routes.DEFAULT_TOPUP_REDIRECT_URL


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_variable_falls_back_too(monkeypatch, blank):
    """Compose passed `${VAR:-}` for the whole life of this feature."""
    monkeypatch.setenv(VAR, blank)
    assert routes.topup_redirect_url() == routes.DEFAULT_TOPUP_REDIRECT_URL


def test_the_fallback_is_never_an_authenticated_api_path(monkeypatch):
    """The regression. `{base}/v1/agent-call/wallet` requires a bearer token,
    so the customer met a JSON 401 immediately after paying."""
    monkeypatch.delenv(VAR, raising=False)
    resolved = routes.topup_redirect_url()
    assert "/v1/" not in resolved, f"the fallback returns customers to an API route: {resolved}"
    assert resolved.startswith("https://youtab.io/web-os/")


def test_the_fallback_itself_passes_validation():
    """A default that could not survive its own check is a latent outage."""
    assert routes.validated_redirect_url(routes.DEFAULT_TOPUP_REDIRECT_URL)


def test_a_configured_but_unsafe_value_raises_rather_than_falling_back(monkeypatch):
    """Silently ignoring the operator's redirect and sending customers
    somewhere else is its own surprise."""
    monkeypatch.setenv(VAR, "https://evil.com/thanks")
    with pytest.raises(routes.UnsafeRedirect):
        routes.topup_redirect_url()
