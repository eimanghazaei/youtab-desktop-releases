"""Dependency-free unit tests for agent-call authorization and atomic claiming."""

import inspect
import unittest
from datetime import UTC, datetime, timedelta

import app.learning.call_safety as call_safety
from app.learning.call_safety import (
    claim_agent_call_task,
    is_agent_call_authorized,
    parse_scheduled_at,
)


class _Field:
    def __init__(self, name: str):
        self.name = name

    def __eq__(self, value):
        return ("eq", self.name, value)

    def in_(self, values):
        return ("in", self.name, tuple(values))

    def __hash__(self):
        return hash(self.name)


class _Model:
    id = _Field("id")
    org_id = _Field("org_id")
    user_id = _Field("user_id")
    status = _Field("status")
    claimed_at = _Field("claimed_at")
    recording_url = _Field("recording_url")
    transcript = _Field("transcript")
    report = _Field("report")


class _Task:
    def __init__(self):
        self.id = "task-1"
        self.org_id = "tenant-1"
        self.user_id = "user-1"
        self.status = "ready"
        self.claimed_at: datetime | None = None
        self.recording_url = None
        self.transcript = None
        self.report = None


class _VoiceCall:
    def __init__(self, *, status="initiated", external_call_sid=None, started_at=None):
        self.status = status
        self.external_call_sid = external_call_sid
        self.started_at = started_at


class _Query:
    def __init__(self, task):
        self.task = task
        self.conditions = []

    def filter(self, *conditions):
        self.conditions.extend(conditions)
        return self

    def _matches(self):
        for operation, field, expected in self.conditions:
            actual = getattr(self.task, field)
            if operation == "eq" and actual != expected:
                return False
            if operation == "in" and actual not in expected:
                return False
        return True

    def update(self, values, synchronize_session=False):
        del synchronize_session
        if not self._matches():
            return 0
        for field, value in values.items():
            setattr(self.task, field.name, value)
        return 1

    def first(self):
        return self.task if self._matches() else None


class _Database:
    def __init__(self, task):
        self.task = task
        self.commits = 0
        self.rollbacks = 0

    def query(self, model):
        assert model is _Model
        return _Query(self.task)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


class AgentCallSafetyTests(unittest.TestCase):
    def test_claim_lease_expires_fail_closed_when_no_call_exists(self):
        self.assertTrue(hasattr(call_safety, "is_agent_call_claim_expired"))
        expired = call_safety.is_agent_call_claim_expired
        now = datetime(2026, 8, 14, 12, 0, tzinfo=UTC)

        legacy = _Task()
        fresh = _Task()
        fresh.claimed_at = now - timedelta(minutes=1)
        stale = _Task()
        stale.claimed_at = now - timedelta(minutes=10)

        self.assertTrue(expired(legacy, now=now))
        self.assertFalse(expired(fresh, now=now))
        self.assertTrue(expired(stale, now=now))

    def test_scoped_status_transition_can_reconcile_voice_metadata(self):
        transition = call_safety.transition_agent_call_task_status
        self.assertIn("updates", inspect.signature(transition).parameters)

        task = _Task()
        task.status = "initiated"
        database = _Database(task)
        self.assertTrue(
            transition(
                database,
                _Model,
                task_id=task.id,
                tenant_id=task.org_id,
                user_id=task.user_id,
                allowed_statuses=("initiated", "ringing", "in-progress"),
                new_status="completed",
                updates={
                    _Model.recording_url: "recording",
                    _Model.transcript: "transcript",
                    _Model.report: "report",
                },
            )
        )
        self.assertEqual(task.status, "completed")
        self.assertEqual(task.recording_url, "recording")
        self.assertEqual(task.transcript, "transcript")
        self.assertEqual(task.report, "report")

    def test_stale_committed_dispatch_is_marked_unknown_without_automatic_retry(self):
        self.assertTrue(hasattr(call_safety, "agent_call_recovery_status"))
        recovery = call_safety.agent_call_recovery_status
        now = datetime(2026, 8, 14, 12, 0, tzinfo=UTC)

        fresh = _VoiceCall(started_at=now - timedelta(minutes=1))
        stale = _VoiceCall(started_at=now - timedelta(minutes=10))
        dispatched = _VoiceCall(
            status="initiated",
            external_call_sid="provider-call-id",
            started_at=now - timedelta(minutes=10),
        )

        self.assertIsNone(recovery(fresh, now=now))
        self.assertEqual(recovery(stale, now=now), "dispatch_unknown")
        self.assertEqual(recovery(dispatched, now=now), "initiated")

    def test_block_transition_cannot_overwrite_a_concurrent_claim(self):
        self.assertTrue(hasattr(call_safety, "block_agent_call_task"))
        block = call_safety.block_agent_call_task

        ready = _Task()
        ready_database = _Database(ready)
        self.assertTrue(
            block(
                ready_database,
                _Model,
                task_id=ready.id,
                tenant_id=ready.org_id,
                user_id=ready.user_id,
                allowed_statuses=("ready",),
            )
        )
        self.assertEqual(ready.status, "blocked")

        claimed = _Task()
        claimed.status = "calling"
        claimed_database = _Database(claimed)
        self.assertFalse(
            block(
                claimed_database,
                _Model,
                task_id=claimed.id,
                tenant_id=claimed.org_id,
                user_id=claimed.user_id,
                allowed_statuses=("ready",),
            )
        )
        self.assertEqual(claimed.status, "calling")

    def test_scheduled_timestamp_requires_timezone_and_normalizes_to_utc(self):
        self.assertIsNone(parse_scheduled_at("2026-08-14T12:00:00"))
        self.assertIsNone(parse_scheduled_at("not-a-timestamp"))
        self.assertEqual(
            parse_scheduled_at("2026-08-14T14:00:00+02:00"),
            datetime(2026, 8, 14, 12, 0, tzinfo=UTC),
        )

    def test_only_one_competing_claim_can_transition_ready_to_calling(self):
        task = _Task()
        database = _Database(task)

        first = claim_agent_call_task(
            database,
            _Model,
            task_id=task.id,
            tenant_id=task.org_id,
            user_id=task.user_id,
            allowed_statuses=("ready",),
        )
        second = claim_agent_call_task(
            database,
            _Model,
            task_id=task.id,
            tenant_id=task.org_id,
            user_id=task.user_id,
            allowed_statuses=("ready",),
        )

        self.assertIs(first, task)
        self.assertIsNone(second)
        self.assertEqual(task.status, "calling")
        self.assertIsNotNone(task.claimed_at)
        self.assertEqual(database.commits, 1)
        self.assertEqual(database.rollbacks, 1)

    def test_authorization_fails_closed_for_revoked_or_inactive_user(self):
        self.assertTrue(
            is_agent_call_authorized(
                {"role": "operator", "permissions": ["agent_calls:execute"], "active": True}
            )
        )
        self.assertFalse(
            is_agent_call_authorized({"role": "operator", "permissions": [], "active": True})
        )
        self.assertFalse(
            is_agent_call_authorized({"role": "super_admin", "permissions": [], "active": False})
        )


if __name__ == "__main__":
    unittest.main()
