"""A call that really was placed must not be reported to the customer as failed.

What happened
-------------
On 2026-08-12 the Owner placed a call from the Web-OS panel. The recipient's
phone rang and the call went through. The panel said:

    The call request did not go through.

Both statements were produced by the same request. The call was real; the
failure was not.

The chain
---------
`row.status = result.status or "initiated"` takes Twilio's own status for the
call it has just created, and that status is **queued** — always, for every
call, for the instant between `calls.create` returning and the carrier picking
it up. `_serialise` then decided `ok` from an allow-list::

    {"initiated", "ringing", "in-progress", "completed"}

`queued` is not in it. So every genuinely placed call was serialised
``ok: False``.

Alone that was cosmetic. #255 made it visible: an `ok: False` result is
returned as a non-200, and since a successful placement carries no `error`
object, the code lookup found `""` and fell through to
`BLOCKED_CALL_FALLBACK_STATUS` — **409**. The panel has no message for 409, so
it printed its last-resort string, which happens to be the exact opposite of
what had just happened.

#255 is not at fault and is not weakened here. It surfaced a defect that had
been sitting in `_serialise` all along, reporting every real call as `ok:
False` to anything that read the field.

Why the fix is a deny-list
--------------------------
The two ways of being wrong are not symmetric.

An allow-list that is missing a status turns a working call into a reported
failure — a customer is told their call did not happen while the person they
called is answering it. A deny-list that is missing a *failure* status shows a
call as still in progress for about 1.5 seconds, until the panel's next poll
reads the terminal state and corrects it.

So the constant names the statuses that mean the call did not happen, and
everything else is `ok` by default. A status Twilio adds next year cannot break
a call that worked.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from app.voice.routes import BLOCKED_CALL_STATUS
from app.voice.service import FAILED_CALL_STATUSES, _serialise

#: What Twilio's Call resource reports the moment `calls.create` returns. This
#: is the whole defect in one string: it is the status of every successful
#: placement, and it was the one the allow-list did not have.
STATUS_AT_CREATION = "queued"

#: Every status a Twilio call can hold. Listed in full rather than sampled, so
#: that the split between "placed" and "failed" is stated once and completely.
LIVE_STATUSES = ("queued", "initiated", "ringing", "in-progress", "completed")
DEAD_STATUSES = ("failed", "busy", "no-answer", "canceled")


def _row(status: str) -> SimpleNamespace:
    """The fields `_serialise` reads, and nothing else.

    A namespace rather than a real `VoiceCall`: the property under test is a
    pure function of `status`, and binding it to a database would test the
    fixture instead.
    """
    return SimpleNamespace(
        status=status,
        id="call_1",
        external_call_sid="CA0000000000000000000000000000000",
        provider="twilio",
        from_number="+31600000000",
        to_number="+31600000001",
        display_name=None,
        voice_id=None,
        language="nl-NL",
        duration_seconds=None,
        cost_micros_usd=None,
        recording_url=None,
        recording_consent="not_asked",
        transcription=None,
        report_payload=None,
        error_code=None,
        error_message=None,
        started_at=None,
        answered_at=None,
        ended_at=None,
    )


def test_the_status_twilio_gives_a_call_it_just_created_is_ok() -> None:
    """The defect, stated as the one case that mattered.

    Fails on `main`: `queued` is absent from the allow-list, so the call the
    customer could hear ringing was serialised as not-ok.
    """
    result = _serialise(_row(STATUS_AT_CREATION))
    assert result["ok"] is True, (
        "a call Twilio has accepted and queued is being reported as a failure; "
        "this is the state EVERY successful call passes through"
    )
    assert result["error"] is None, "a placed call carries no error to explain itself"


@pytest.mark.parametrize("status", LIVE_STATUSES)
def test_every_status_of_a_call_that_is_happening_is_ok(status: str) -> None:
    assert _serialise(_row(status))["ok"] is True, f"{status} reads as a failure"


@pytest.mark.parametrize("status", DEAD_STATUSES)
def test_every_status_of_a_call_that_did_not_happen_is_not_ok(status: str) -> None:
    """The other half. A fix that made everything `ok` would pass the tests
    above and turn a busy signal into a success."""
    assert _serialise(_row(status))["ok"] is False, f"{status} reads as success"


def test_an_unrecognised_status_reads_as_placed_rather_than_failed() -> None:
    """The property that stops this recurring.

    This is what makes the list a deny-list rather than an allow-list, and it
    is the entire lesson of the defect: the safe default for a status nobody
    has heard of is "the call is happening", because the panel's next poll
    corrects that in a second and a half. The opposite default told a customer
    their call had failed while it was connecting.
    """
    assert _serialise(_row("a-status-twilio-has-not-invented-yet"))["ok"] is True


def test_the_failure_set_is_not_empty() -> None:
    """Asserted because every test above would still pass if it were.

    An empty set makes `ok` unconditionally True, which is a different bug with
    the same shape: the panel would report a failed call as placed.
    """
    assert FAILED_CALL_STATUSES, "the failure set is empty; every call now reads as ok"
    assert "failed" in FAILED_CALL_STATUSES


def test_a_placed_call_cannot_be_mistaken_for_a_refusal() -> None:
    """The two tables must not overlap.

    `routes.py` turns `ok: False` into a status from `BLOCKED_CALL_STATUS`.
    Those are refusals — reasons a call was never attempted — and none of them
    is a Twilio call status. If a name ever appeared in both, a placed call
    could be re-reported as a configuration error, which is exactly the 409
    the customer saw.
    """
    overlap = FAILED_CALL_STATUSES & set(BLOCKED_CALL_STATUS)
    assert not overlap, f"a call status is also a refusal code: {sorted(overlap)}"
