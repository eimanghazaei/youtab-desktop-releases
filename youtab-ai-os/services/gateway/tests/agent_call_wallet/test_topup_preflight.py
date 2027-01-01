"""The top-up refuses before it takes money it cannot confirm.

A Mollie payment is only half a transaction. The other half is the
webhook, and the webhook lands on ``PUBLIC_BASE_URL`` — which defaults
to ``http://localhost:8000`` in :func:`app.voice.service._public_base_url`
so local development works without configuration.

On a deployment that never set it, that default is silent and total:
every top-up builds a webhook URL pointing at the container's own
loopback. Mollie rejects it with a 422 whose body the client
deliberately drops (it can carry customer data), so the customer is told
"the payment provider could not start this top-up" and the operator is
told nothing at all.

Checked here rather than left to Mollie because the fault is ours, it is
the same for every customer, and the wrong version of it — a webhook URL
that Mollie accepts but cannot actually reach — takes the money and
never credits it.
"""

from __future__ import annotations

import pytest
from app.agent_call_wallet.routes import unreachable_webhook_reason

GOOD = "https://api.youtab.io/v1/agent-call/wallet/webhook/mollie"


@pytest.mark.parametrize(
    "url",
    [
        GOOD,
        "https://api.youtab.io:8443/v1/agent-call/wallet/webhook/mollie",
        "https://youtab-ai-os.example.co.uk/w",
        "https://1.2.3.4/w",
    ],
)
def test_a_reachable_https_url_is_accepted(url):
    assert unreachable_webhook_reason(url) is None


@pytest.mark.parametrize(
    "url",
    [
        # The default nobody set. This is the real one.
        "http://localhost:8000/v1/agent-call/wallet/webhook/mollie",
        "https://localhost:8000/w",
        "https://127.0.0.1/w",
        "https://127.0.0.1:8000/w",
        "https://[::1]/w",
        "https://youtab.local/w",
    ],
)
def test_a_loopback_or_lan_url_is_refused(url):
    assert unreachable_webhook_reason(url) is not None


@pytest.mark.parametrize("url", ["http://api.youtab.io/w", "http://youtab.io/w"])
def test_plain_http_is_refused_even_on_a_public_host(url):
    """Mollie requires HTTPS for webhooks; a public http:// URL still fails."""
    assert "not HTTPS" in (unreachable_webhook_reason(url) or "")


@pytest.mark.parametrize("url", ["api.youtab.io/w", "", "ftp://youtab.io/w"])
def test_a_url_with_no_usable_scheme_is_refused(url):
    assert "no scheme" in (unreachable_webhook_reason(url) or "")


def test_the_reason_names_the_host_so_an_operator_can_act_on_it():
    reason = unreachable_webhook_reason("https://localhost:8000/w")
    assert "localhost" in reason
