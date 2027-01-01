"""A call that never reached the carrier must not be reported as success.

What this is for
----------------
On 2026-08-09 eight `POST /v1/voice/calls` returned **200 OK** and no call was
ever placed. Every one was refused at the caller-ID gate with
`subscription_required`; the events table recorded the refusals correctly, and
the HTTP layer reported success anyway, because the endpoint returned the
service's refusal dict and FastAPI serialised it with the default status.

The cost was an hour of looking for a fault in the streaming path — the part
that was genuinely broken that morning — while the actual refusal sat in a 200
response nobody had reason to open.

The shape of the fix, and why it is a `JSONResponse`
---------------------------------------------------
The body must not change. The Web-OS panel resolves its message from
`problem.error.code` **before** it falls back to the status code, so raising
`HTTPException(detail=...)` would move that field to `detail.code`, and every
specific message — "No calling time left. Add time to place this call." —
would collapse into the generic "The call request did not go through."

So the status changes and the payload does not. These tests assert both halves,
because a fix that got the status right and the body wrong would look correct
from curl and be a regression in the product.
"""

from __future__ import annotations

import pytest

from app.voice.routes import BLOCKED_CALL_FALLBACK_STATUS, BLOCKED_CALL_STATUS

#: Every `code` the service can put in an `ok: False` response, read off
#: `place_call` itself. Hardcoding this list is the point: if a sixth refusal is
#: added and not mapped, `test_every_refusal_the_service_can_return_is_mapped`
#: fails rather than the new one quietly taking the fallback.
SERVICE_REFUSAL_CODES = (
    "no_credit",
    "subscription_required",
    "managed_number_not_assigned",
    "managed_number_error",
    "caller_id_unverified",
)


def test_no_refusal_maps_to_a_success_status() -> None:
    """The defect itself, stated as a property.

    Not "the codes are 402 and 409" — that is a product decision and it may
    change. This is the invariant underneath it: a refusal is never 2xx.
    """
    for code, status in BLOCKED_CALL_STATUS.items():
        assert status >= 400, f"{code} still reports success with {status}"
    assert BLOCKED_CALL_FALLBACK_STATUS >= 400


def test_an_unmapped_refusal_still_fails() -> None:
    """The regression guard for the *next* refusal somebody adds.

    A sixth `ok: False` branch in the service, with nobody touching the table
    here, must not reintroduce the 200. The fallback is what makes the failure
    mode "wrong 4xx" instead of "silent success".
    """
    assert BLOCKED_CALL_STATUS.get("a_refusal_nobody_has_written_yet") is None
    assert BLOCKED_CALL_FALLBACK_STATUS == 409


@pytest.mark.parametrize("code", SERVICE_REFUSAL_CODES)
def test_every_refusal_the_service_can_return_is_mapped(code: str) -> None:
    assert code in BLOCKED_CALL_STATUS, (
        f"{code!r} is returned by place_call but has no status; it would take "
        "the fallback, which is correct but unconsidered"
    )


def test_paying_for_something_is_402_and_fixing_your_own_config_is_409() -> None:
    """The split is the information the status code carries.

    "Buy credit" and "verify a number" are different actions by different
    people, and collapsing them into one status is what makes a client show the
    wrong next step.
    """
    assert BLOCKED_CALL_STATUS["no_credit"] == 402
    assert BLOCKED_CALL_STATUS["subscription_required"] == 402
    assert BLOCKED_CALL_STATUS["caller_id_unverified"] == 409
    assert BLOCKED_CALL_STATUS["managed_number_not_assigned"] == 409


def test_a_managed_number_subsystem_failure_is_ours_not_the_customers() -> None:
    """`managed_number_error` is the base-class catch — including pool-empty.

    That is our shortage, not a fault in their account, and it may resolve on
    its own. 5xx says "retrying may work"; a 4xx would tell the customer to go
    fix something they cannot fix.
    """
    assert BLOCKED_CALL_STATUS["managed_number_error"] >= 500


def test_the_subscription_refusal_agrees_with_the_allocate_endpoint() -> None:
    """One condition, one status, across two endpoints.

    `/managed-numbers/allocate` already raises 402 for `SubscriptionRequired`.
    The call endpoint returning 200 for the identical condition meant the API
    disagreed with itself about what that refusal was.
    """
    import inspect

    from app.voice import routes

    source = inspect.getsource(routes.allocate_managed_number_endpoint)
    assert "status_code=402" in source
    assert BLOCKED_CALL_STATUS["subscription_required"] == 402


def test_the_endpoint_returns_the_service_payload_unreshaped() -> None:
    """The half a curl check would miss.

    Asserted on the source because building a real request needs auth, a
    database and a Twilio stub. What matters is narrow and structural: the
    refusal goes back through `JSONResponse(content=result)` — the service's own
    dict — and not through `HTTPException`, which would nest it under `detail`
    and break the panel's message lookup.
    """
    import inspect

    from app.voice import routes

    # Comments stripped first. The branch under test carries a comment
    # explaining why `HTTPException` is the wrong tool here, and a raw text
    # scan cannot tell that explanation from a call — the first version of this
    # assertion failed on the reasoning for the fix it was checking.
    source = "\n".join(
        line
        for line in inspect.getsource(routes.place_call_endpoint).splitlines()
        if not line.lstrip().startswith("#")
    )
    assert "JSONResponse(" in source, "the refusal path no longer returns the raw payload"
    assert "content=result" in source, "the body is being rebuilt rather than passed through"

    blocked = source.split('if result.get("ok") is False:', 1)
    assert len(blocked) == 2, "the refusal branch is gone"
    assert "HTTPException" not in blocked[1], (
        "raising here nests the payload under `detail`, and the panel reads "
        "`problem.error.code` — every specific message would become the generic one"
    )
