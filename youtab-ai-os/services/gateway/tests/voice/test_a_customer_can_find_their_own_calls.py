"""There was no way to look up a call that had already happened.

What the customer saw
---------------------
The panel kept the in-flight call id in ``sessionStorage`` and cleared it the
moment the call reached a terminal state. The only read endpoints were
``GET /v1/voice/calls/{id}`` and ``.../report``, both of which need an id you
already have. So after a refresh there was no path back to a conversation: not
in the panel, not in the API, not anywhere a customer can reach.

Nothing was lost. Every call row, every ``report_payload`` and every
``transcript_turn`` was still in the database — reading one required SSH and
psql. This is the missing list, and it is the foundation the Messages view is
built on.

Scope is the whole point
------------------------
A list is where a scoping mistake is worth the most: one wrong filter hands
over every customer's history in a single response, rather than one row at a
time to someone who already guessed an id. So the rules are the same as
``call_is_visible_to`` and are asserted here independently rather than assumed
to match:

* scoped by ``user_id``, because every self-signup account shares ``_public``
  and a tenant filter separates nobody;
* a session with no subject gets an empty list, never an unscoped one;
* staff are a flag passed on purpose, and are still held inside the tenant.

The summary is deliberately light
---------------------------------
A list entry carries what identifies a conversation and a short preview. The
words themselves stay behind ``/report``, so the history of a busy practice
does not ship every transcript it has on every page load.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from app.voice.service import (
    CALL_PAGE_LIMIT_DEFAULT,
    CALL_PAGE_LIMIT_MAX,
    _summarise_call,
    list_calls,
)

SHARED_TENANT = "_public"
T0 = datetime(2026, 8, 13, 9, 12, tzinfo=timezone.utc)


def _row(
    *,
    call_id: str = "call-1",
    user_id: str | None = "user-a",
    started_at: datetime | None = T0,
    report_payload: dict | None = None,
    recording_url: str | None = None,
    recording_external_url: str | None = None,
    status: str = "completed",
):
    return SimpleNamespace(
        id=call_id,
        tenant_id=SHARED_TENANT,
        user_id=user_id,
        direction="outbound",
        provider="twilio",
        from_number="+31631349090",
        to_number="+905331331493",
        display_name=None,
        language="en-US",
        status=status,
        duration_seconds=42,
        started_at=started_at,
        answered_at=started_at,
        ended_at=started_at,
        recording_url=recording_url,
        recording_external_url=recording_external_url,
        recording_consent="not_asked",
        report_payload=report_payload,
    )


class _RecordingQuery:
    """Captures the query the service builds, and returns rows it is given."""

    def __init__(self, rows: list) -> None:
        self.rows = rows
        self.filters: list[object] = []
        self.ordering: list[object] = []
        self.limit_value: int | None = None

    def filter(self, *criteria):
        self.filters.extend(criteria)
        return self

    def order_by(self, *criteria):
        self.ordering.extend(criteria)
        return self

    def limit(self, value):
        self.limit_value = value
        return self

    def all(self):
        return self.rows


class _RecordingSession:
    def __init__(self, rows: list | None = None) -> None:
        self.recorded = _RecordingQuery(rows or [])

    def query(self, _model):
        return self.recorded


def _sql(db: _RecordingSession) -> str:
    return " ".join(str(c) for c in db.recorded.filters)


# ------------------------------------------------------------------- scoping


def test_the_list_is_scoped_to_the_caller_not_the_tenant() -> None:
    """The property that matters most here.

    Every self-signup account is in `_public`, so a tenant-only filter would
    return every customer's call history in one response.
    """
    db = _RecordingSession()
    list_calls(db, tenant_id=SHARED_TENANT, user_id="user-a")
    rendered = _sql(db)
    assert "user_id" in rendered, "the history is not scoped to the caller"
    assert "tenant_id" in rendered, "the tenant scope was dropped rather than added to"


def test_a_session_with_no_subject_gets_an_empty_list_not_an_unscoped_one() -> None:
    """Absence is not privilege — the same rule as the single-call read, and
    on a list the cost of getting it wrong is every customer at once."""
    db = _RecordingSession([_row(), _row(call_id="call-2")])
    result = list_calls(db, tenant_id=SHARED_TENANT, user_id=None)
    assert result["calls"] == []
    assert db.recorded.filters == [], "a query was built for a caller with no identity"


def test_staff_read_the_tenant_and_only_when_asked() -> None:
    db = _RecordingSession()
    list_calls(db, tenant_id=SHARED_TENANT, user_id="admin-1", staff=True)
    rendered = _sql(db)
    assert "tenant_id" in rendered, "staff must still be held inside the tenant"
    assert "user_id" not in rendered, "staff scope should lift the owner filter"


def test_staff_is_never_the_default() -> None:
    """A caller that forgets the flag gets the customer scope."""
    db = _RecordingSession()
    list_calls(db, tenant_id=SHARED_TENANT, user_id="user-a")
    assert "user_id" in _sql(db)


# ---------------------------------------------------------------- pagination


def test_the_page_size_is_clamped() -> None:
    """An unbounded limit is how one request pulls a practice's whole year."""
    db = _RecordingSession()
    list_calls(db, tenant_id=SHARED_TENANT, user_id="user-a", limit=100_000)
    assert db.recorded.limit_value == CALL_PAGE_LIMIT_MAX + 1

    db = _RecordingSession()
    list_calls(db, tenant_id=SHARED_TENANT, user_id="user-a", limit=0)
    assert db.recorded.limit_value == 1 + 1

    db = _RecordingSession()
    list_calls(db, tenant_id=SHARED_TENANT, user_id="user-a")
    assert db.recorded.limit_value == CALL_PAGE_LIMIT_DEFAULT + 1


def test_one_row_beyond_the_page_is_fetched_to_know_there_is_a_next() -> None:
    """`limit + 1` is what makes `next_before` truthful rather than always set."""
    rows = [_row(call_id=f"c{i}", started_at=T0 - timedelta(minutes=i)) for i in range(4)]
    db = _RecordingSession(rows)
    result = list_calls(db, tenant_id=SHARED_TENANT, user_id="user-a", limit=3)
    assert len(result["calls"]) == 3, "the probe row must not be returned to the caller"
    assert result["next_before"] == (T0 - timedelta(minutes=2)).isoformat()


def test_the_last_page_reports_no_cursor() -> None:
    rows = [_row(call_id=f"c{i}", started_at=T0 - timedelta(minutes=i)) for i in range(2)]
    result = list_calls(_RecordingSession(rows), tenant_id=SHARED_TENANT, user_id="user-a", limit=3)
    assert len(result["calls"]) == 2
    assert result["next_before"] is None, "a cursor here would make the panel loop forever"


def test_a_cursor_filters_the_query() -> None:
    db = _RecordingSession()
    list_calls(db, tenant_id=SHARED_TENANT, user_id="user-a", before=T0)
    assert "started_at" in _sql(db)


def test_newest_first() -> None:
    db = _RecordingSession()
    list_calls(db, tenant_id=SHARED_TENANT, user_id="user-a")
    assert db.recorded.ordering, "an unordered history is not a history"


# ------------------------------------------------------------- the summary


def test_a_summary_identifies_the_conversation() -> None:
    row = _row(report_payload={"turns": [{"callee": "Alo?", "agent": "Goedemiddag."}]})
    summary = _summarise_call(row)
    assert summary["call_id"] == "call-1"
    assert summary["to_number"] == "+905331331493"
    assert summary["direction"] == "outbound"
    assert summary["duration_seconds"] == 42
    assert summary["started_at"] == T0.isoformat()
    assert summary["turn_count"] == 1


def test_the_summary_carries_the_disposition_when_the_report_has_one() -> None:
    """So the list can say "this one was cut" without opening every report."""
    row = _row(report_payload={"disposition": "disconnected", "turns": []})
    assert _summarise_call(row)["disposition"] == "disconnected"


def test_a_report_written_before_dispositions_says_nothing_rather_than_guessing() -> None:
    """The panel already falls back to `status` for this case. A guessed value
    here would override a correct fallback with a wrong answer."""
    assert _summarise_call(_row(report_payload={"turns": []}))["disposition"] is None
    assert _summarise_call(_row(report_payload=None))["disposition"] is None


def test_the_summary_says_whether_there_is_audio_to_play() -> None:
    """The Messages view shows a player only when there is something to play;
    an empty player on every historical call reads as a broken product."""
    assert _summarise_call(_row())["has_recording"] is False
    assert _summarise_call(_row(recording_url="s3://b/o.wav"))["has_recording"] is True
    assert (
        _summarise_call(_row(recording_external_url="https://api.twilio.com/x"))["has_recording"]
        is True
    )


def test_the_summary_previews_the_conversation_without_shipping_it() -> None:
    """A busy practice's history must not send every transcript on every page."""
    turns = [{"callee": "x" * 400, "agent": "y" * 400} for _ in range(50)]
    summary = _summarise_call(_row(report_payload={"turns": turns}))
    assert summary["turn_count"] == 50
    assert len(summary["preview"]) <= 160
    assert "preview" in summary and "turns" not in summary


def test_a_call_with_no_report_yet_still_appears() -> None:
    """A call placed a second ago has no report. Leaving it out of the history
    is how the list appears broken at exactly the moment it is watched."""
    summary = _summarise_call(_row(report_payload=None, status="in-progress"))
    assert summary["call_id"] == "call-1"
    assert summary["turn_count"] == 0
    assert summary["preview"] == ""


def test_the_summary_never_leaks_the_owner_of_the_row() -> None:
    """`user_id` and `tenant_id` are how the scope is enforced; they are not
    the customer's business and an id in a payload is an id that gets probed."""
    summary = _summarise_call(_row())
    assert "user_id" not in summary
    assert "tenant_id" not in summary


def test_a_malformed_report_payload_does_not_break_the_list() -> None:
    """`report_payload` is JSON written by an older release. One bad row must
    not take down the whole history."""
    for payload in ({"turns": "not-a-list"}, {"turns": [None, 7]}, {}, []):
        summary = _summarise_call(_row(report_payload=payload))
        assert summary["turn_count"] == 0
        assert summary["preview"] == ""
