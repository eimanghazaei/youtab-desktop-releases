"""Mollie client — the money wire.

Every other part of the wallet was tested against real tables; this
module was the one that moves actual euros and had no test at all.

These run at the *wire* level: ``httpx.MockTransport`` intercepts the
request the client really built, so the URL, headers and JSON body are
all under assertion. A test that mocked ``create_payment`` itself would
prove only that Python can call a function.

Nothing here reaches the network. The live-API check is a separate,
hand-run operator command:

    docker exec youtab-gateway-api python -m app.agent_call_wallet.live_check
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx
import pytest
from app.agent_call_wallet import mollie_client as mc
from app.security import payment_effect_gate
from app.security.effect_kill_switch import EffectKillSwitchRefused, EffectKillSwitchSnapshot

KEY = "test_ThisIsNotARealKeyItIs35CharsLong"


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("MOLLIE_API_KEY", KEY)


@pytest.fixture
def payment_authority(monkeypatch):
    db = MagicMock()
    monkeypatch.setattr(
        payment_effect_gate,
        "require_effect_execution_enabled",
        lambda _db, *, lock_mode: EffectKillSwitchSnapshot(version=1),
    )
    with payment_effect_gate.payment_effect_permit(db) as authority:
        yield authority


# Captured at import, before any monkeypatching — a factory that looked the
# class up by name at call time would resolve to its own patched self.
_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _client_factory(handler, seen: list[httpx.Request]):
    """Drop-in for httpx.AsyncClient that records and answers requests."""

    def _handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    def factory(**kwargs):
        kwargs.pop("transport", None)
        return _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(_handle), **kwargs)

    return factory


def _wire(monkeypatch, handler):
    seen: list[httpx.Request] = []
    monkeypatch.setattr(httpx, "AsyncClient", _client_factory(handler, seen))
    return seen


def _payment_json(**over):
    body = {
        "id": "tr_WDqYK6vllg",
        "status": "paid",
        "amount": {"currency": "EUR", "value": "10.00"},
        "metadata": {"transaction_id": "tx_1", "org_id": "org_1"},
        "_links": {"checkout": {"href": "https://www.mollie.com/checkout/x"}},
    }
    body.update(over)
    return body


# ---------------------------------------------------------------------------
# Money. Mollie takes a decimal STRING and rejects anything else.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cents", "value"),
    [
        (1000, "10.00"),
        (2500, "25.00"),
        (121, "1.21"),  # one minute including VAT
        (5, "0.05"),
        (0, "0.00"),
        (99, "0.99"),
        (100, "1.00"),
        (10_000, "100.00"),
        (123_456, "1234.56"),
    ],
)
def test_cents_render_with_exactly_two_decimals(cents, value):
    """ "10.0" or "10" is a 422 from Mollie. The zero padding is the contract."""
    assert mc.cents_to_value(cents) == value


@pytest.mark.parametrize(
    ("value", "cents"),
    [
        ("10.00", 1000),
        ("1.21", 121),
        ("0.05", 5),
        ("100", 10_000),  # no decimal part at all
        ("7.5", 750),  # one decimal place
        ("1234.56", 123_456),
    ],
)
def test_values_parse_back_to_cents(value, cents):
    assert mc.value_to_cents(value) == cents


@pytest.mark.parametrize("cents", [0, 1, 5, 99, 100, 121, 1000, 2500, 10_000, 123_456])
def test_money_round_trips(cents):
    """No top-up amount may drift by a cent through the conversion."""
    assert mc.value_to_cents(mc.cents_to_value(cents)) == cents


def test_malformed_money_is_zero_not_an_exception():
    """A junk amount must not 500 the webhook; zero credits nothing."""
    assert mc.value_to_cents("not money") == 0
    assert mc.value_to_cents(None) == 0
    assert mc.value_to_cents("10.001") == 0


# ---------------------------------------------------------------------------
# Configuration, and never leaking the key.
# ---------------------------------------------------------------------------


def test_is_configured_reflects_the_env(monkeypatch):
    assert mc.is_configured() is True
    monkeypatch.setenv("MOLLIE_API_KEY", "   ")
    assert mc.is_configured() is False, "whitespace is not a key"
    monkeypatch.delenv("MOLLIE_API_KEY")
    assert mc.is_configured() is False


def test_headers_carry_bearer_auth():
    assert mc._headers()["Authorization"] == f"Bearer {KEY}"


def test_missing_key_raises_configuration_error_without_echoing_anything(monkeypatch):
    monkeypatch.delenv("MOLLIE_API_KEY")
    with pytest.raises(mc.MollieConfigurationError) as exc:
        mc._headers()
    assert "MOLLIE_API_KEY" in str(exc.value)


@pytest.mark.anyio
async def test_the_api_key_never_appears_in_an_error(monkeypatch):
    """A 401 gets logged and surfaced; the credential must not ride along."""
    _wire(
        monkeypatch,
        lambda r: httpx.Response(401, json={"title": "Unauthorized", "detail": "bad key"}),
    )
    with pytest.raises(mc.MollieError) as exc:
        await mc.get_payment("tr_WDqYK6vllg")
    assert KEY not in str(exc.value)
    assert "401" in str(exc.value)
    # Mollie's `detail` can carry customer data; only `title` is surfaced.
    assert "bad key" not in str(exc.value)


# ---------------------------------------------------------------------------
# create_payment — the exact request Mollie will receive.
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_create_payment_builds_the_documented_request(monkeypatch, payment_authority):
    seen = _wire(monkeypatch, lambda r: httpx.Response(201, json=_payment_json()))

    payment = await mc.create_payment(
        amount_cents=1000,
        description="Youtab Agent Call — 5 minutes",
        redirect_url="https://youtab.ai/agent-call",
        webhook_url="https://youtab.ai/v1/agent-call/wallet/webhook/mollie",
        metadata={"transaction_id": "tx_1", "org_id": "org_1"},
        idempotency_key="topup_tx_1",
        authority=payment_authority,
    )

    assert len(seen) == 1
    req = seen[0]
    assert req.method == "POST"
    assert str(req.url) == "https://api.mollie.com/v2/payments"
    assert req.headers["Authorization"] == f"Bearer {KEY}"
    assert req.headers["Idempotency-Key"] == "topup_tx_1"

    body = json.loads(req.content)
    assert body["amount"] == {"currency": "EUR", "value": "10.00"}
    assert body["redirectUrl"] == "https://youtab.ai/agent-call"
    assert body["webhookUrl"].endswith("/v1/agent-call/wallet/webhook/mollie")
    # The webhook has to be able to find the transaction it belongs to.
    assert body["metadata"] == {"transaction_id": "tx_1", "org_id": "org_1"}

    assert payment.checkout_url == "https://www.mollie.com/checkout/x"
    assert payment.payment_id == "tr_WDqYK6vllg"


@pytest.mark.anyio
async def test_payment_mutation_refuses_missing_runtime_authority_before_network(monkeypatch):
    seen = _wire(monkeypatch, lambda r: httpx.Response(201, json=_payment_json()))
    with pytest.raises(EffectKillSwitchRefused, match="payment_effect_authority_missing"):
        await mc.create_payment(
            amount_cents=1000,
            description="d",
            redirect_url="https://youtab.ai/",
            webhook_url="https://youtab.ai/w",
            metadata={},
            idempotency_key="authority-test-1",
            authority=None,
        )
    assert seen == []


@pytest.mark.anyio
async def test_customer_mutation_refuses_missing_runtime_authority_before_network(monkeypatch):
    seen = _wire(monkeypatch, lambda r: httpx.Response(201, json={"id": "cst_test"}))
    with pytest.raises(EffectKillSwitchRefused, match="payment_effect_authority_missing"):
        await mc.create_customer(
            name="test",
            idempotency_key="customer-test-1",
            authority=None,
        )
    assert seen == []


@pytest.mark.anyio
async def test_description_is_truncated_to_mollies_limit(monkeypatch, payment_authority):
    seen = _wire(monkeypatch, lambda r: httpx.Response(201, json=_payment_json()))
    await mc.create_payment(
        amount_cents=1000,
        description="x" * 400,
        redirect_url="https://youtab.ai/",
        webhook_url="https://youtab.ai/w",
        metadata={},
        idempotency_key="description-test-1",
        authority=payment_authority,
    )
    assert len(json.loads(seen[0].content)["description"]) == 255


@pytest.mark.anyio
async def test_http_error_becomes_mollie_error(monkeypatch, payment_authority):
    _wire(monkeypatch, lambda r: httpx.Response(422, json={"title": "Unprocessable Entity"}))
    with pytest.raises(mc.MollieError, match="create_payment failed with HTTP 422"):
        await mc.create_payment(
            amount_cents=1,
            description="d",
            redirect_url="https://youtab.ai/",
            webhook_url="https://youtab.ai/w",
            metadata={},
            idempotency_key="http-error-test-1",
            authority=payment_authority,
        )


@pytest.mark.anyio
async def test_non_json_error_body_still_raises_cleanly(monkeypatch):
    """Mollie behind a proxy can answer HTML. That must not mask the failure."""
    _wire(monkeypatch, lambda r: httpx.Response(502, text="<html>bad gateway</html>"))
    with pytest.raises(mc.MollieError, match="HTTP 502"):
        await mc.get_payment("tr_WDqYK6vllg")


@pytest.mark.anyio
async def test_transport_failure_becomes_mollie_error_not_a_crash(monkeypatch, payment_authority):
    """A timeout must be a 502 to the customer, never an unhandled 500."""

    def boom(request):
        raise httpx.ConnectTimeout("timed out")

    _wire(monkeypatch, boom)
    with pytest.raises(mc.MollieError, match="transport error"):
        await mc.create_payment(
            amount_cents=1000,
            description="d",
            redirect_url="https://youtab.ai/",
            webhook_url="https://youtab.ai/w",
            metadata={},
            idempotency_key="transport-test-1",
            authority=payment_authority,
        )


@pytest.mark.anyio
async def test_mutation_without_bounded_idempotency_key_is_refused_before_network(
    monkeypatch, payment_authority
):
    seen = _wire(monkeypatch, lambda r: httpx.Response(201, json=_payment_json()))

    with pytest.raises(mc.MollieConfigurationError, match="idempotency key"):
        await mc.create_payment(
            amount_cents=1000,
            description="d",
            redirect_url="https://youtab.ai/",
            webhook_url="https://youtab.ai/w",
            metadata={},
            idempotency_key="bad key",
            authority=payment_authority,
        )

    assert seen == []


# ---------------------------------------------------------------------------
# get_payment — the only source of truth about whether money arrived.
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_get_payment_reads_the_authoritative_record(monkeypatch):
    seen = _wire(monkeypatch, lambda r: httpx.Response(200, json=_payment_json()))
    payment = await mc.get_payment("tr_WDqYK6vllg")

    assert str(seen[0].url) == "https://api.mollie.com/v2/payments/tr_WDqYK6vllg"
    assert seen[0].method == "GET"
    assert payment.is_paid is True
    assert payment.amount_cents == 1000
    assert payment.metadata["transaction_id"] == "tx_1"


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        None,
        "WDqYK6vllg",  # missing prefix
        "ord_abc",  # an order id, not a payment id
        "../../v2/customers",
        "%2e%2e%2fcustomers",
        "tr_ok extra",  # a space must never reach a URL path
        "tr_",  # prefix and nothing else
        "tr_abc\n",  # trailing newline: \Z, not $
        "tr_abc\nx",
        "tr_ab-cd",  # not alphanumeric
        "tr_" + "a" * 65,  # unbounded length
    ],
)
@pytest.mark.anyio
async def test_a_payment_id_that_is_not_a_payment_id_never_reaches_the_network(monkeypatch, bad):
    """The id lands in a URL path and arrives from a public webhook body."""
    seen = _wire(monkeypatch, lambda r: httpx.Response(200, json=_payment_json()))
    with pytest.raises(mc.MollieError, match="malformed payment id"):
        await mc.get_payment(bad)
    assert seen == [], "a malformed id was sent to Mollie"


@pytest.mark.parametrize(
    "attack",
    [
        "tr_a/../../v2/customers",
        "tr_a/../../../v2/settlements",
        "tr_a/../refunds",
        "tr_a%2f..%2f..%2fv2%2fcustomers",
        "tr_a?embed=x",
        "tr_a#frag",
        "tr_a/",
    ],
)
@pytest.mark.anyio
async def test_a_forged_webhook_id_cannot_redirect_our_api_key_at_another_endpoint(
    monkeypatch, attack
):
    """Regression: `startswith("tr_")` let `tr_a/../../v2/customers` through.

    httpx resolves the dot segments before sending, so the request left the
    payments route and hit `https://api.mollie.com/v2/v2/customers` carrying
    our Authorization header — reachable by anyone who can POST to the
    public webhook URL. The id is now matched whole.
    """
    seen = _wire(monkeypatch, lambda r: httpx.Response(200, json=_payment_json()))
    with pytest.raises(mc.MollieError, match="malformed payment id"):
        await mc.get_payment(attack)
    assert seen == [], f"{attack!r} reached the network"


@pytest.mark.parametrize("good", ["tr_WDqYK6vllg", "tr_7UhSN1zuXS", "tr_a", "tr_" + "A1" * 32])
@pytest.mark.anyio
async def test_real_payment_ids_are_still_accepted(monkeypatch, good):
    """The guard must not be so tight that Mollie's own ids stop working."""
    seen = _wire(monkeypatch, lambda r: httpx.Response(200, json=_payment_json()))
    await mc.get_payment(good)
    assert str(seen[0].url) == f"https://api.mollie.com/v2/payments/{good}"


# ---------------------------------------------------------------------------
# Status semantics — what counts as money, and what does not.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", ["paid"])
@pytest.mark.anyio
async def test_only_paid_is_money(monkeypatch, status):
    _wire(monkeypatch, lambda r: httpx.Response(200, json=_payment_json(status=status)))
    assert (await mc.get_payment("tr_WDqYK6vllg")).is_paid is True


@pytest.mark.parametrize(
    "status", ["open", "pending", "authorized", "canceled", "expired", "failed"]
)
@pytest.mark.anyio
async def test_nothing_else_credits_a_wallet(monkeypatch, status):
    """`authorized` in particular looks successful and is not money yet."""
    _wire(monkeypatch, lambda r: httpx.Response(200, json=_payment_json(status=status)))
    payment = await mc.get_payment("tr_WDqYK6vllg")
    assert payment.is_paid is False


@pytest.mark.parametrize("status", ["canceled", "expired", "failed"])
@pytest.mark.anyio
async def test_terminal_unpaid_states_are_recognised(monkeypatch, status):
    """These end the transaction; `open` must not, or a pending top-up dies."""
    _wire(monkeypatch, lambda r: httpx.Response(200, json=_payment_json(status=status)))
    payment = await mc.get_payment("tr_WDqYK6vllg")
    assert payment.is_terminal_unpaid is True


@pytest.mark.parametrize("status", ["open", "pending", "authorized"])
@pytest.mark.anyio
async def test_in_flight_states_are_not_terminal(monkeypatch, status):
    _wire(monkeypatch, lambda r: httpx.Response(200, json=_payment_json(status=status)))
    assert (await mc.get_payment("tr_WDqYK6vllg")).is_terminal_unpaid is False


@pytest.mark.anyio
async def test_status_case_does_not_matter(monkeypatch):
    _wire(monkeypatch, lambda r: httpx.Response(200, json=_payment_json(status="PAID")))
    assert (await mc.get_payment("tr_WDqYK6vllg")).is_paid is True


# ---------------------------------------------------------------------------
# Parsing a real-shaped payload, and surviving a thin one.
# ---------------------------------------------------------------------------


def test_parse_handles_a_payment_with_no_checkout_link():
    """A settled payment drops `_links.checkout`; that is not an error."""
    payment = mc._parse(_payment_json(_links={}))
    assert payment.checkout_url is None
    assert payment.is_paid is True


def test_parse_of_an_empty_payload_yields_nothing_payable():
    payment = mc._parse({})
    assert payment.payment_id == ""
    assert payment.amount_cents == 0
    assert payment.currency == ""
    assert payment.metadata == {}
    assert payment.is_paid is False, "an empty payload must never look paid"


def test_parse_tolerates_null_metadata():
    """Mollie sends `"metadata": null` when none was set."""
    assert mc._parse(_payment_json(metadata=None)).metadata == {}


def test_parse_exposes_refund_and_chargeback_amounts():
    payment = mc._parse(_payment_json(
        amountRefunded={"currency": "EUR", "value": "1.25"},
        amountChargedBack={"currency": "EUR", "value": "0.50"},
    ))
    assert (payment.refunded_cents, payment.charged_back_cents) == (125, 50)


@pytest.mark.parametrize("reversal", [
    {"currency": "EUR", "value": "1.001"},
    {"currency": "USD", "value": "1.00"},
    {"currency": "EUR", "value": "not money"},
    "1.00",
])
def test_malformed_reversal_never_looks_like_zero_reversal(reversal):
    with pytest.raises(mc.MollieError, match="reversal amount"):
        mc._parse(_payment_json(amountRefunded=reversal))
