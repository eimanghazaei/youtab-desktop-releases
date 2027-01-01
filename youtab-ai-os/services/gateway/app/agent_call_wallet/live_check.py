#!/usr/bin/env python3
"""Prove the Mollie integration works against the real Mollie API.

The unit suite (``tests/agent_call_wallet/test_mollie_client.py`` and
``test_mollie_webhook_route.py``) intercepts the transport, so it proves
the request we *build* is correct. It cannot prove the key is valid, that
Mollie accepts our payload, or that the account is enabled for payments.
Only a real call does that, and it needs a credential that must not live
in CI. So this is a hand-run operator check, not a test.

    docker exec youtab-gateway-api python -m app.agent_call_wallet.live_check

It lives inside the package rather than under ``scripts/`` because only
``app/`` is copied into the gateway image — a diagnostic that is not on
the box when you need it is not a diagnostic.

SAFETY
------
This creates a payment. With a ``test_`` key that payment is a sandbox
object: it costs nothing, settles nothing, and appears only in Mollie's
test mode. The check therefore **refuses to run with a ``live_`` key** —
there is no version of this worth a real charge. Nobody is asked to pay:
the returned checkout URL is printed, never opened.

Read-only against your account otherwise: it creates one test payment
and reads it back. It cannot refund, cancel or settle anything.
"""

from __future__ import annotations

import asyncio
import os
import uuid

from app.agent_call_wallet import mollie_client as mc
from app.db.database import SessionLocal
from app.security.payment_effect_gate import payment_effect_permit

OK = "  ok   "
BAD = " FAIL  "


def line(status: str, text: str) -> None:
    print(f"[{status}] {text}", flush=True)


async def main() -> int:
    failures = 0

    key = (os.getenv("MOLLIE_API_KEY") or "").strip()
    if not key:
        line(BAD, "MOLLIE_API_KEY is not set in this process")
        print(
            "\nThe key is in /root/youtab-ai-os/.env. If it is set there but not\n"
            "here, the container is not receiving it — check the `environment:`\n"
            "block for gateway-api in docker-compose.production.yml.",
        )
        return 1

    if key.startswith("live_"):
        line(BAD, "this is a LIVE key — refusing to create a real payment")
        print("\nRun this with the test_ key only.")
        return 1

    if not key.startswith("test_"):
        line(BAD, f"key does not look like a Mollie key (starts {key[:5]!r})")
        return 1

    line(OK, f"key present, test mode, {len(key)} chars")

    # 1. The guard, before anything touches the network.
    for forged in ("tr_a/../../v2/customers", "ord_abc", "tr_", ""):
        try:
            await mc.get_payment(forged)
        except mc.MollieError as exc:
            if "malformed" not in str(exc):
                line(BAD, f"{forged!r} was rejected for the wrong reason: {exc}")
                failures += 1
        else:
            line(BAD, f"{forged!r} reached the Mollie API")
            failures += 1
    if not failures:
        line(OK, "forged payment ids are refused before any request is sent")

    # 2. Create a real (test-mode) payment.
    db = SessionLocal()
    try:
        with payment_effect_permit(db) as authority:
            created = await mc.create_payment(
                amount_cents=1000,
                description="Youtab Agent Call — live check (test mode)",
                redirect_url="https://youtab.ai/agent-call",
                webhook_url="https://youtab.ai/v1/agent-call/wallet/webhook/mollie",
                metadata={"transaction_id": "live-check", "org_id": "live-check"},
                idempotency_key=f"live-check-{uuid.uuid4().hex}",
                authority=authority,
            )
    except mc.MollieConfigurationError as exc:
        line(BAD, f"configuration: {exc}")
        return 1
    except mc.MollieError as exc:
        line(BAD, f"create_payment: {exc}")
        # Observed against the real API, not guessed: Mollie answers a
        # missing *or* invalid key with 400 "Bad Request" and the detail
        # "Invalid Authorization header" — not the 401 you would expect.
        # The client deliberately drops `detail` (it can carry customer
        # data), so 400 here is almost always the key.
        print(
            "\nHTTP 400  the key is wrong, revoked, or not being passed through.\n"
            "HTTP 422  Mollie rejected the payload — read the title above.\n"
            "HTTP 403  the account is not enabled for payments yet.\n"
            "transport the container cannot reach api.mollie.com at all.",
        )
        return 1
    finally:
        db.close()

    line(OK, f"created payment {created.payment_id} status={created.status}")

    if created.amount_cents != 1000:
        line(BAD, f"amount came back as {created.amount_cents}, expected 1000")
        failures += 1
    else:
        line(OK, "amount round-tripped as EUR 10.00")

    if not created.checkout_url:
        line(BAD, "no checkout URL — the customer would have nowhere to pay")
        failures += 1
    else:
        line(OK, "checkout URL returned")

    # 3. Read it back — this is exactly what the webhook does.
    try:
        fetched = await mc.get_payment(created.payment_id)
    except mc.MollieError as exc:
        line(BAD, f"get_payment: {exc}")
        return 1

    line(OK, f"re-fetched {fetched.payment_id} status={fetched.status}")

    if fetched.metadata.get("transaction_id") != "live-check":
        line(BAD, f"metadata did not survive: {fetched.metadata}")
        failures += 1
    else:
        line(OK, "metadata survived — the webhook can find its transaction")

    if fetched.is_paid:
        line(BAD, "a payment nobody paid reports as paid")
        failures += 1
    else:
        line(OK, "unpaid payment correctly reports is_paid=False")

    print()
    if failures:
        print(f"{failures} check(s) failed.")
        return 1

    print("Mollie integration verified against the live API (test mode).")
    print(f"Sandbox payment {created.payment_id} was created and left unpaid.")
    print("To see the full flow, open the checkout URL and pay with the")
    print("iDEAL test method — the webhook will then credit the wallet:")
    print(f"  {created.checkout_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
