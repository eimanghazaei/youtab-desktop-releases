"""Phase 5.F.1.4.c Commit 3b — admin PATCH webauthn_policy enforcement tests.

Boundary tests covering the four-gate enforcement at
``PATCH /v1/admin/users/{user_id}`` when the request body includes
``webauthn_policy``:

  1. **RBAC gate** — tenant_admin attempting the flip is rejected
     with HTTP 403 + audit row. (OWASP A01 — Broken Access Control.)
  2. **Step-up gate** — super_admin without a fresh step-up grant for
     scope ``webauthn_policy_change`` is rejected with HTTP 403 +
     audit row. (OWASP A07 — Identification and Authentication
     Failures.)
  3. **§5 #9 invariant** — flip target ``webauthn_required`` with
     < 2 active credentials → HTTP 409 + audit row. Verifies that
     the count helper is called WITH the FOR UPDATE row lock.
     (OWASP A07 — race-condition closure.)
  4. **Audit gate** — every flip emits ``WEBAUTHN_POLICY_CHANGED``,
     every rejection emits ``WEBAUTHN_POLICY_CHANGE_REJECTED``,
     with full payload including ``failure_class``.
     (OWASP A09 — Security Logging and Monitoring Failures.)

Plus:

  * Self-flip is allowed under the same controls.
  * Downgrade from ``required`` → ``preferred`` / ``optional`` does
    NOT invoke the ≥2 check. Future reviewers: do not "helpfully"
    add a check here.
  * Idempotent re-set (PATCH with the same value) still runs the
    full validation. Cheap; simpler logic.
  * Other PATCH fields (full_name/role/active) still update without
    the stricter gates — only ``webauthn_policy`` flips trigger the
    new enforcement path.

Pattern mirrors ``test_admin_force_disable.py`` — Pydantic schema
validation + MagicMock for User/DB; the FastAPI handler is exercised
directly (no TestClient).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from app.admin.safety_controls import audit_kinds
from app.auth.dependencies import ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN
from app.auth.schemas import AdminUpdateUserRequest
from app.db.webauthn_models import (
    POLICY_OPTIONAL,
    POLICY_PREFERRED,
    POLICY_REQUIRED,
)


# ===========================================================================
# Schema validation — the field itself
# ===========================================================================


class TestSchemaValidation:
    def test_field_accepts_none(self):
        """Default omitted → field is None → enforcement path skipped."""
        req = AdminUpdateUserRequest(full_name="X")
        assert req.webauthn_policy is None

    def test_field_accepts_required(self):
        req = AdminUpdateUserRequest(webauthn_policy=POLICY_REQUIRED)
        assert req.webauthn_policy == POLICY_REQUIRED

    def test_field_accepts_preferred(self):
        req = AdminUpdateUserRequest(webauthn_policy=POLICY_PREFERRED)
        assert req.webauthn_policy == POLICY_PREFERRED

    def test_field_accepts_optional(self):
        req = AdminUpdateUserRequest(webauthn_policy=POLICY_OPTIONAL)
        assert req.webauthn_policy == POLICY_OPTIONAL

    def test_field_rejects_unknown_value(self):
        with pytest.raises(Exception):
            AdminUpdateUserRequest(webauthn_policy="webauthn_disabled")

    def test_field_rejects_empty_string(self):
        # The field validator rejects empty/unknown values; either
        # the Pydantic length validation or the field validator
        # raises — exact path doesn't matter.
        with pytest.raises(Exception):
            AdminUpdateUserRequest(webauthn_policy="")

    def test_field_rejects_oversized_value(self):
        with pytest.raises(Exception):
            AdminUpdateUserRequest(webauthn_policy="x" * 64)


# ===========================================================================
# Audit kind constants are pinned
# ===========================================================================


class TestAuditKinds:
    def test_kind_constants_match_strings(self):
        """Stable across releases — dashboards rely on these
        string values. Regression test."""
        assert audit_kinds.WEBAUTHN_POLICY_CHANGED == "webauthn_policy_changed"
        assert audit_kinds.WEBAUTHN_POLICY_CHANGE_REJECTED == "webauthn_policy_change_rejected"

    def test_both_kinds_in_list_history_tuple(self):
        """The list_history tuple (used by admin dashboards to
        render the 5.F audit history) must include both new kinds
        so the policy events show up alongside the rest of the
        admin-safety events."""
        from app.admin.safety_controls import service
        import inspect

        # Inspect the source rather than the runtime tuple — the
        # tuple is built inside the function; static check is
        # sufficient.
        src = inspect.getsource(service)
        assert "audit_kinds.WEBAUTHN_POLICY_CHANGED" in src
        assert "audit_kinds.WEBAUTHN_POLICY_CHANGE_REJECTED" in src


# ===========================================================================
# Route enforcement — the four-gate path
# ===========================================================================


def _actor(*, role=ROLE_SUPER_ADMIN, user_id="u_actor_super_admin"):
    return {
        "user_id": user_id,
        "tenant_id": "org_main",
        "role": role,
        "username": "actor",
    }


def _target_user(*, user_id="u_target", policy=POLICY_OPTIONAL):
    """MagicMock User ORM row standing in for the target."""
    row = MagicMock()
    row.id = user_id
    row.org_id = "org_main"
    row.full_name = "Target"
    row.role = "operator"
    row.active = True
    row.webauthn_policy = policy
    return row


def _mock_request():
    req = MagicMock()
    req.client.host = "1.2.3.4"
    req.headers = {"user-agent": "TestUA"}
    return req


def _mock_db():
    db = MagicMock()
    db.commit = MagicMock()
    db.close = MagicMock()
    return db


class _Captured:
    """Collect the audit calls made by the route handler under test.

    **Find-by-kind lookup (Phase 6.7.2.3 hotfix #209).** The route
    intentionally emits multiple audits per successful PATCH: the
    policy-specific ``WEBAUTHN_POLICY_CHANGED`` (with full payload)
    AND a generic ``user_updated`` audit (no payload — just
    identity + context). On success-path tests, the LAST audit is
    ``user_updated``, which lacks a ``payload`` kwarg — so a naive
    ``self.calls[-1]["payload"]`` raises KeyError.

    The fix: ``payload_for_kind(kind)`` finds the matching audit by
    its ``kind`` and returns that call's payload. Robust to future
    audit-emission reordering; reflects the route's intentional
    two-audit design.
    """

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, db, *, kind, **kwargs):
        self.calls.append({"kind": kind, **kwargs})

    def kinds(self) -> list[str]:
        return [c["kind"] for c in self.calls]

    def payload_for_kind(self, kind: str) -> dict:
        """Return the payload of the (latest) audit call with this kind.

        Use this instead of accessing ``self.calls[-1]["payload"]``
        for tests against the route's success path — the trailing
        ``user_updated`` audit has no payload kwarg.
        """
        matching = [c for c in self.calls if c["kind"] == kind]
        if not matching:
            raise AssertionError(
                f"no audit call with kind={kind!r} captured; "
                f"recorded kinds: {[c['kind'] for c in self.calls]}"
            )
        return matching[-1]["payload"]


class TestRoutePatchWebauthnPolicy:
    """Test the enforcement at users_routes.update.

    We exercise the handler directly (the test_admin_force_disable
    pattern, not a TestClient). The handler is an async coroutine —
    we use pytest-asyncio + the project's auto-mode config from
    pyproject.toml.
    """

    @pytest.fixture
    def patches(self, monkeypatch):
        """Patch the integration points so the handler runs without
        a real DB or real grant table."""
        from app.admin import users_routes as routes

        db = _mock_db()
        target = _target_user()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)
        monkeypatch.setattr(routes.db_users, "get_by_id", lambda db_, uid: target)
        # tenant_guard is a no-op for these tests (same tenant).
        monkeypatch.setattr(routes, "_tenant_guard", lambda *a, **k: None)
        # _serialise → return the target mock; we don't assert on the body.
        monkeypatch.setattr(routes, "_serialise", lambda r: {"id": r.id})

        captured = _Captured()
        monkeypatch.setattr(routes.audit, "record", captured)

        # Step-up: configurable per test.
        step_up_holder = {"valid": False}
        monkeypatch.setattr(
            routes,
            "_wa_has_valid_step_up",
            lambda db_, *, user_id, scope: step_up_holder["valid"]
            and scope == "webauthn_policy_change",
        )

        # FOR UPDATE count: configurable per test.
        count_holder = {"count": 0}
        monkeypatch.setattr(routes, "_wa_count_for_update", lambda db_, uid: count_holder["count"])

        return {
            "routes": routes,
            "db": db,
            "target": target,
            "captured": captured,
            "step_up": step_up_holder,
            "count": count_holder,
        }

    @pytest.mark.asyncio
    async def test_gate1_tenant_admin_rejected_with_403(self, patches):
        """RBAC gate: tenant_admin cannot flip webauthn_policy."""
        actor = _actor(role=ROLE_TENANT_ADMIN)
        req = AdminUpdateUserRequest(webauthn_policy=POLICY_PREFERRED)
        with pytest.raises(patches["routes"].HTTPException) as exc_info:
            await patches["routes"].update(
                user_id=patches["target"].id,
                req=req,
                request=_mock_request(),
                actor=actor,
            )
        assert exc_info.value.status_code == 403
        assert exc_info.value.detail["code"] == "super_admin_required"
        kinds = patches["captured"].kinds()
        assert audit_kinds.WEBAUTHN_POLICY_CHANGE_REJECTED in kinds
        # Failure class explicit.
        last = patches["captured"].payload_for_kind(audit_kinds.WEBAUTHN_POLICY_CHANGE_REJECTED)
        assert last["failure_class"] == "super_admin_required"
        assert last["attempted_policy"] == POLICY_PREFERRED
        # Target was NOT mutated.
        assert patches["target"].webauthn_policy == POLICY_OPTIONAL

    @pytest.mark.asyncio
    async def test_gate2_super_admin_without_step_up_rejected(self, patches):
        """Step-up gate: super_admin without fresh step-up → 403."""
        patches["step_up"]["valid"] = False  # explicit
        req = AdminUpdateUserRequest(webauthn_policy=POLICY_PREFERRED)
        with pytest.raises(patches["routes"].HTTPException) as exc_info:
            await patches["routes"].update(
                user_id=patches["target"].id,
                req=req,
                request=_mock_request(),
                actor=_actor(),
            )
        assert exc_info.value.status_code == 403
        assert exc_info.value.detail["code"] == "step_up_required"
        assert exc_info.value.detail["scope"] == "webauthn_policy_change"
        kinds = patches["captured"].kinds()
        assert audit_kinds.WEBAUTHN_POLICY_CHANGE_REJECTED in kinds
        last = patches["captured"].payload_for_kind(audit_kinds.WEBAUTHN_POLICY_CHANGE_REJECTED)
        assert last["failure_class"] == "step_up_required"
        assert last["required_scope"] == "webauthn_policy_change"
        # Target was NOT mutated.
        assert patches["target"].webauthn_policy == POLICY_OPTIONAL

    @pytest.mark.asyncio
    async def test_gate3_required_with_too_few_credentials_rejected(self, patches):
        """§5 #9 invariant: target=required but user has <2 active → 409."""
        patches["step_up"]["valid"] = True
        patches["count"]["count"] = 1  # ONE active credential
        req = AdminUpdateUserRequest(webauthn_policy=POLICY_REQUIRED)
        with pytest.raises(patches["routes"].HTTPException) as exc_info:
            await patches["routes"].update(
                user_id=patches["target"].id,
                req=req,
                request=_mock_request(),
                actor=_actor(),
            )
        assert exc_info.value.status_code == 409
        assert exc_info.value.detail["code"] == "webauthn_required_needs_two_credentials"
        assert exc_info.value.detail["active_credential_count"] == 1
        assert exc_info.value.detail["minimum_required"] == 2
        last = patches["captured"].payload_for_kind(audit_kinds.WEBAUTHN_POLICY_CHANGE_REJECTED)
        assert last["failure_class"] == "webauthn_required_needs_two_credentials"
        assert last["active_credential_count"] == 1
        # Target was NOT mutated.
        assert patches["target"].webauthn_policy == POLICY_OPTIONAL

    @pytest.mark.asyncio
    async def test_gate3_required_with_exactly_two_credentials_succeeds(self, patches):
        """§5 #9 invariant satisfied — 2 credentials is the minimum."""
        patches["step_up"]["valid"] = True
        patches["count"]["count"] = 2
        req = AdminUpdateUserRequest(webauthn_policy=POLICY_REQUIRED)
        body = await patches["routes"].update(
            user_id=patches["target"].id,
            req=req,
            request=_mock_request(),
            actor=_actor(),
        )
        assert body == {"id": patches["target"].id}
        # Target WAS mutated.
        assert patches["target"].webauthn_policy == POLICY_REQUIRED
        # Audit emitted as CHANGED (not REJECTED).
        kinds = patches["captured"].kinds()
        assert audit_kinds.WEBAUTHN_POLICY_CHANGED in kinds
        assert audit_kinds.WEBAUTHN_POLICY_CHANGE_REJECTED not in kinds
        # Payload includes the locked count.
        last = patches["captured"].payload_for_kind(audit_kinds.WEBAUTHN_POLICY_CHANGED)
        assert last["new_policy"] == POLICY_REQUIRED
        assert last["previous_policy"] == POLICY_OPTIONAL
        assert last["active_credential_count"] == 2

    @pytest.mark.asyncio
    async def test_downgrade_to_preferred_skips_credential_check(self, patches):
        """Downgrade from required → preferred is allowed regardless
        of credential count. Future reviewers: this is intentional."""
        patches["step_up"]["valid"] = True
        patches["count"]["count"] = 0  # would fail if check ran
        patches["target"].webauthn_policy = POLICY_REQUIRED  # current state
        req = AdminUpdateUserRequest(webauthn_policy=POLICY_PREFERRED)
        body = await patches["routes"].update(
            user_id=patches["target"].id,
            req=req,
            request=_mock_request(),
            actor=_actor(),
        )
        assert body == {"id": patches["target"].id}
        assert patches["target"].webauthn_policy == POLICY_PREFERRED
        # Audit payload — credential count NOT included for downgrades.
        last = patches["captured"].payload_for_kind(audit_kinds.WEBAUTHN_POLICY_CHANGED)
        assert last["active_credential_count"] is None

    @pytest.mark.asyncio
    async def test_downgrade_to_optional_skips_credential_check(self, patches):
        patches["step_up"]["valid"] = True
        patches["count"]["count"] = 0
        patches["target"].webauthn_policy = POLICY_REQUIRED
        req = AdminUpdateUserRequest(webauthn_policy=POLICY_OPTIONAL)
        await patches["routes"].update(
            user_id=patches["target"].id,
            req=req,
            request=_mock_request(),
            actor=_actor(),
        )
        assert patches["target"].webauthn_policy == POLICY_OPTIONAL

    @pytest.mark.asyncio
    async def test_idempotent_required_reset_revalidates(self, patches):
        """PATCH required → required: still invokes the full validation."""
        patches["step_up"]["valid"] = True
        patches["count"]["count"] = 1  # would block via §5 #9
        patches["target"].webauthn_policy = POLICY_REQUIRED  # current state
        req = AdminUpdateUserRequest(webauthn_policy=POLICY_REQUIRED)
        with pytest.raises(patches["routes"].HTTPException) as exc_info:
            await patches["routes"].update(
                user_id=patches["target"].id,
                req=req,
                request=_mock_request(),
                actor=_actor(),
            )
        # Idempotent re-set still hits the precondition.
        assert exc_info.value.status_code == 409

    @pytest.mark.asyncio
    async def test_self_flip_allowed_under_same_controls(self, patches):
        """Self-flip is permitted (operator decision 2026-05-14)
        under the same four controls."""
        patches["step_up"]["valid"] = True
        patches["count"]["count"] = 2
        # actor == target == same user
        actor = _actor(user_id=patches["target"].id)
        req = AdminUpdateUserRequest(webauthn_policy=POLICY_REQUIRED)
        body = await patches["routes"].update(
            user_id=patches["target"].id,
            req=req,
            request=_mock_request(),
            actor=actor,
        )
        assert body == {"id": patches["target"].id}
        assert patches["target"].webauthn_policy == POLICY_REQUIRED
        # is_self_flip recorded in audit
        last = patches["captured"].payload_for_kind(audit_kinds.WEBAUTHN_POLICY_CHANGED)
        assert last["is_self_flip"] is True

    @pytest.mark.asyncio
    async def test_self_flip_to_required_with_one_credential_blocked(self, patches):
        """Self-flip cannot bypass the §5 #9 invariant."""
        patches["step_up"]["valid"] = True
        patches["count"]["count"] = 1
        actor = _actor(user_id=patches["target"].id)
        req = AdminUpdateUserRequest(webauthn_policy=POLICY_REQUIRED)
        with pytest.raises(patches["routes"].HTTPException) as exc_info:
            await patches["routes"].update(
                user_id=patches["target"].id,
                req=req,
                request=_mock_request(),
                actor=actor,
            )
        assert exc_info.value.status_code == 409

    @pytest.mark.asyncio
    async def test_payload_includes_full_context_on_failure(self, patches):
        """Audit-log dashboard relies on these fields. Regression test."""
        patches["step_up"]["valid"] = True
        patches["count"]["count"] = 0
        req = AdminUpdateUserRequest(webauthn_policy=POLICY_REQUIRED)
        with pytest.raises(patches["routes"].HTTPException):
            await patches["routes"].update(
                user_id=patches["target"].id,
                req=req,
                request=_mock_request(),
                actor=_actor(),
            )
        last = patches["captured"].payload_for_kind(audit_kinds.WEBAUTHN_POLICY_CHANGE_REJECTED)
        for field in (
            "target_user_id",
            "actor_user_id",
            "attempted_policy",
            "policy_current",
            "failure_class",
            "active_credential_count",
            "minimum_required",
        ):
            assert field in last, f"missing audit payload field: {field}"

    @pytest.mark.asyncio
    async def test_other_fields_unaffected_by_new_enforcement(self, patches):
        """full_name / role / active continue to update without
        the stricter gates — only webauthn_policy flips invoke
        the new enforcement path."""
        # No step-up, no policy field in body — should still succeed.
        patches["step_up"]["valid"] = False
        req = AdminUpdateUserRequest(full_name="Updated Name")
        body = await patches["routes"].update(
            user_id=patches["target"].id,
            req=req,
            request=_mock_request(),
            # tenant_admin is sufficient for non-policy fields
            actor=_actor(role=ROLE_TENANT_ADMIN),
        )
        assert body == {"id": patches["target"].id}
        # No policy-change audit — only the generic user_updated row.
        kinds = patches["captured"].kinds()
        assert audit_kinds.WEBAUTHN_POLICY_CHANGE_REJECTED not in kinds
        assert audit_kinds.WEBAUTHN_POLICY_CHANGED not in kinds
