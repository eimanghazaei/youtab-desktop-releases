"""Phase 5.F.1.4.c Commit 3a — route-layer tests for WebAuthn ceremony endpoints.

Pure-unit tests that exercise the request/response contract of the
six routes in ``app.auth.webauthn_routes``: Pydantic schema
validation, exception→HTTP mapping via the ``error_code`` attribute,
the step-up gate at register/start, and the route → service-call
shape (without actually crossing the fido2 cryptographic boundary).

Coverage:

  Pydantic schemas        — required fields, length bounds, defaults
  Exception → HTTP map    — each domain exception → expected status + code
  Step-up gate            — register/start refuses without valid grant
  Route handler shape     — calls into webauthn_service with expected kwargs
  Disable acknowledge     — lockout acknowledgement passthrough

Pattern mirrors ``test_admin_force_disable.py`` and
``test_webauthn_service.py`` — MagicMock for User / DB / service
calls; no FastAPI TestClient (no async event loop, no DB).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from app.auth import webauthn_routes as routes
from app.auth import webauthn_service as wa_svc


# ===========================================================================
# Pydantic schema validation
# ===========================================================================


class TestSchemas:
    def test_register_start_requires_label(self):
        with pytest.raises(Exception):
            routes.WebauthnRegisterStartRequest()

    def test_register_start_label_max_length(self):
        with pytest.raises(Exception):
            routes.WebauthnRegisterStartRequest(label="x" * 129)

    def test_register_start_label_min_length(self):
        with pytest.raises(Exception):
            routes.WebauthnRegisterStartRequest(label="")

    def test_register_start_accepts_valid_label(self):
        req = routes.WebauthnRegisterStartRequest(label="My YubiKey 5C")
        assert req.label == "My YubiKey 5C"

    def test_register_finish_requires_response(self):
        with pytest.raises(Exception):
            routes.WebauthnRegisterFinishRequest(label="X")

    def test_register_finish_accepts_dict_response(self):
        req = routes.WebauthnRegisterFinishRequest(
            label="X",
            registration_response={"id": "abc", "response": {}},
        )
        assert req.label == "X"
        assert req.registration_response["id"] == "abc"

    def test_step_up_start_scope_required(self):
        with pytest.raises(Exception):
            routes.WebauthnStepUpStartRequest()

    def test_step_up_start_scope_bounds(self):
        with pytest.raises(Exception):
            routes.WebauthnStepUpStartRequest(scope="")
        with pytest.raises(Exception):
            routes.WebauthnStepUpStartRequest(scope="x" * 65)

    def test_step_up_finish_requires_response(self):
        with pytest.raises(Exception):
            routes.WebauthnStepUpFinishRequest()

    def test_disable_request_defaults(self):
        req = routes.WebauthnDisableRequest()
        assert req.reason == "user_request"
        assert req.acknowledge_lockout is False

    def test_disable_request_explicit_ack(self):
        req = routes.WebauthnDisableRequest(reason="lost key", acknowledge_lockout=True)
        assert req.acknowledge_lockout is True
        assert req.reason == "lost key"


# ===========================================================================
# Step-up scope constant
# ===========================================================================


class TestConstants:
    def test_register_scope_matches_design_doc(self):
        """Design doc §7 names the register-gate step-up scope
        ``webauthn_register``. Keep it stable; 3b's admin PATCH and
        the smoke script will reference this constant."""
        assert routes.STEP_UP_SCOPE_REGISTER == "webauthn_register"


# ===========================================================================
# Exception → HTTP mapping via _wa_error helper
# ===========================================================================


class TestExceptionMapping:
    @pytest.mark.parametrize(
        "exc_cls, http_status, expected_code",
        [
            (wa_svc.ChallengeExpired, 410, "webauthn_challenge_expired"),
            (wa_svc.ChallengeReplayBlocked, 409, "webauthn_challenge_already_used"),
            (wa_svc.CredentialCapExceeded, 409, "webauthn_credential_cap_exceeded"),
            (wa_svc.CredentialNotFound, 404, "webauthn_credential_not_found"),
            (wa_svc.CounterRollbackDetected, 403, "webauthn_counter_rollback"),
            (wa_svc.InvalidAttestation, 422, "webauthn_invalid_attestation"),
            (wa_svc.InvalidAssertion, 403, "webauthn_invalid_assertion"),
            (wa_svc.WebauthnNotConfigured, 500, "webauthn_not_configured"),
            (wa_svc.WouldCreateLockoutWebauthn, 409, "would_create_lockout_webauthn"),
        ],
    )
    def test_wa_error_helper(self, exc_cls, http_status, expected_code):
        exc = exc_cls("test message")
        http = routes._wa_error(exc, http_status=http_status)
        assert http.status_code == http_status
        assert http.detail["code"] == expected_code
        assert "test message" in http.detail["message"]


# ===========================================================================
# Route handler exercises — register_start
# ===========================================================================


def _actor():
    return {
        "user_id": "u_super_admin",
        "tenant_id": "org_main",
        "role": "super_admin",
        "username": "admin",
    }


def _mock_request():
    req = MagicMock()
    req.client.host = "1.2.3.4"
    req.headers = {"user-agent": "TestUA"}
    return req


def _mock_db_session():
    """Patch SessionLocal so every call returns the same MagicMock."""
    db = MagicMock()
    db.commit = MagicMock()
    db.close = MagicMock()
    return db


def _mock_user(*, webauthn_policy: str | None = None):
    user = MagicMock()
    user.id = "u_super_admin"
    user.org_id = "org_main"
    user.username = "admin"
    user.full_name = "Admin"
    if webauthn_policy is None:
        del user.webauthn_policy
    else:
        user.webauthn_policy = webauthn_policy
    return user


class TestRegisterStart:
    @pytest.mark.asyncio
    async def test_refuses_without_step_up(self, monkeypatch):
        """Without a valid step-up grant, register/start returns 403."""
        db = _mock_db_session()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)
        monkeypatch.setattr(routes, "has_valid_step_up", lambda *a, **k: False)

        req = routes.WebauthnRegisterStartRequest(label="My Key")
        with pytest.raises(routes.HTTPException) as exc_info:
            await routes.register_start(req=req, request=_mock_request(), actor=_actor())
        assert exc_info.value.status_code == 403
        assert exc_info.value.detail["code"] == "step_up_required"
        assert exc_info.value.detail["scope"] == routes.STEP_UP_SCOPE_REGISTER

    @pytest.mark.asyncio
    async def test_calls_service_when_step_up_present(self, monkeypatch):
        db = _mock_db_session()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)
        monkeypatch.setattr(routes, "has_valid_step_up", lambda *a, **k: True)
        monkeypatch.setattr(routes, "_load_user", lambda db_, uid: _mock_user())

        result_obj = MagicMock()
        result_obj.options = {"publicKey": {"challenge": "abc"}}
        result_obj.challenge_id = "ch_123"
        start = MagicMock(return_value=result_obj)
        monkeypatch.setattr(wa_svc, "start_registration", start)

        req = routes.WebauthnRegisterStartRequest(label="My YubiKey")
        body = await routes.register_start(req=req, request=_mock_request(), actor=_actor())
        assert body["challenge_id"] == "ch_123"
        assert body["label"] == "My YubiKey"
        assert "publicKey" in body
        start.assert_called_once()
        assert db.commit.called

    @pytest.mark.asyncio
    async def test_credential_cap_exceeded_returns_409(self, monkeypatch):
        db = _mock_db_session()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)
        monkeypatch.setattr(routes, "has_valid_step_up", lambda *a, **k: True)
        monkeypatch.setattr(routes, "_load_user", lambda db_, uid: _mock_user())
        monkeypatch.setattr(
            wa_svc,
            "start_registration",
            MagicMock(side_effect=wa_svc.CredentialCapExceeded("cap reached")),
        )

        req = routes.WebauthnRegisterStartRequest(label="X")
        with pytest.raises(routes.HTTPException) as exc_info:
            await routes.register_start(req=req, request=_mock_request(), actor=_actor())
        assert exc_info.value.status_code == 409
        assert exc_info.value.detail["code"] == "webauthn_credential_cap_exceeded"


# ===========================================================================
# Route handler exercises — register_finish
# ===========================================================================


class TestRegisterFinish:
    @pytest.mark.asyncio
    async def test_happy_path_returns_credential_metadata(self, monkeypatch):
        db = _mock_db_session()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)
        monkeypatch.setattr(routes, "_load_user", lambda db_, uid: _mock_user())

        credential = MagicMock()
        credential.id = "cred_99"
        credential.label = "YubiKey 5"
        credential.aaguid = b"\x01" * 16
        credential.created_at = datetime.now(timezone.utc)
        monkeypatch.setattr(
            wa_svc,
            "finish_registration",
            MagicMock(return_value=credential),
        )

        req = routes.WebauthnRegisterFinishRequest(
            label="YubiKey 5",
            registration_response={"id": "abc", "response": {}},
        )
        body = await routes.register_finish(req=req, request=_mock_request(), actor=_actor())
        assert body["credential_pk"] == "cred_99"
        assert body["label"] == "YubiKey 5"
        assert body["aaguid_hex"] == "01" * 16

    @pytest.mark.asyncio
    async def test_challenge_replay_returns_409(self, monkeypatch):
        db = _mock_db_session()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)
        monkeypatch.setattr(routes, "_load_user", lambda db_, uid: _mock_user())
        monkeypatch.setattr(
            wa_svc,
            "finish_registration",
            MagicMock(side_effect=wa_svc.ChallengeReplayBlocked("dup")),
        )

        req = routes.WebauthnRegisterFinishRequest(label="X", registration_response={})
        with pytest.raises(routes.HTTPException) as exc_info:
            await routes.register_finish(req=req, request=_mock_request(), actor=_actor())
        assert exc_info.value.status_code == 409
        assert exc_info.value.detail["code"] == "webauthn_challenge_already_used"

    @pytest.mark.asyncio
    async def test_invalid_attestation_returns_422(self, monkeypatch):
        db = _mock_db_session()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)
        monkeypatch.setattr(routes, "_load_user", lambda db_, uid: _mock_user())
        monkeypatch.setattr(
            wa_svc,
            "finish_registration",
            MagicMock(side_effect=wa_svc.InvalidAttestation("bad")),
        )

        req = routes.WebauthnRegisterFinishRequest(label="X", registration_response={})
        with pytest.raises(routes.HTTPException) as exc_info:
            await routes.register_finish(req=req, request=_mock_request(), actor=_actor())
        assert exc_info.value.status_code == 422
        assert exc_info.value.detail["code"] == "webauthn_invalid_attestation"


# ===========================================================================
# Route handler exercises — step-up finish (the security-critical path)
# ===========================================================================


class TestStepUpFinish:
    @pytest.mark.asyncio
    async def test_happy_path_returns_grant_metadata(self, monkeypatch):
        db = _mock_db_session()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)
        monkeypatch.setattr(routes, "_load_user", lambda db_, uid: _mock_user())

        credential = MagicMock(id="cred_99")
        grant = MagicMock()
        grant.scope = "super_admin_action"
        grant.expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
        grant.granted_at = datetime.now(timezone.utc)
        monkeypatch.setattr(
            wa_svc,
            "finish_authentication",
            MagicMock(return_value=(credential, grant)),
        )

        req = routes.WebauthnStepUpFinishRequest(authentication_response={"id": "xyz"})
        body = await routes.step_up_finish(req=req, request=_mock_request(), actor=_actor())
        assert body["ok"] is True
        assert body["scope"] == "super_admin_action"
        assert body["credential_pk"] == "cred_99"

    @pytest.mark.asyncio
    async def test_counter_rollback_returns_403(self, monkeypatch):
        """Cloned-authenticator defence — counter rollback raises
        CounterRollbackDetected which maps to 403 (not a more specific
        code, to avoid leaking the auto-disable signal). The service
        layer already audited."""
        db = _mock_db_session()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)
        monkeypatch.setattr(routes, "_load_user", lambda db_, uid: _mock_user())
        monkeypatch.setattr(
            wa_svc,
            "finish_authentication",
            MagicMock(side_effect=wa_svc.CounterRollbackDetected("rollback")),
        )

        req = routes.WebauthnStepUpFinishRequest(authentication_response={"id": "x"})
        with pytest.raises(routes.HTTPException) as exc_info:
            await routes.step_up_finish(req=req, request=_mock_request(), actor=_actor())
        assert exc_info.value.status_code == 403
        assert exc_info.value.detail["code"] == "webauthn_counter_rollback"

    @pytest.mark.asyncio
    async def test_credential_not_found_returns_404(self, monkeypatch):
        db = _mock_db_session()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)
        monkeypatch.setattr(routes, "_load_user", lambda db_, uid: _mock_user())
        monkeypatch.setattr(
            wa_svc,
            "finish_authentication",
            MagicMock(side_effect=wa_svc.CredentialNotFound("none")),
        )

        req = routes.WebauthnStepUpFinishRequest(authentication_response={"id": "x"})
        with pytest.raises(routes.HTTPException) as exc_info:
            await routes.step_up_finish(req=req, request=_mock_request(), actor=_actor())
        assert exc_info.value.status_code == 404


# ===========================================================================
# Route handler exercises — disable_credential_route
# ===========================================================================


class TestDisableCredentialRoute:
    @pytest.mark.asyncio
    async def test_happy_path(self, monkeypatch):
        db = _mock_db_session()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)
        monkeypatch.setattr(routes, "_load_user", lambda db_, uid: _mock_user())

        cred = MagicMock()
        cred.id = "cred_77"
        cred.status = "disabled"
        cred.disabled_at = datetime.now(timezone.utc)
        cred.disabled_reason = "user_request"
        monkeypatch.setattr(wa_svc, "disable_credential", MagicMock(return_value=cred))

        req = routes.WebauthnDisableRequest()
        body = await routes.disable_credential_route(
            credential_pk="cred_77",
            req=req,
            request=_mock_request(),
            actor=_actor(),
        )
        assert body["credential_pk"] == "cred_77"
        assert body["status"] == "disabled"
        assert body["disabled_reason"] == "user_request"

    @pytest.mark.asyncio
    async def test_not_found_returns_404(self, monkeypatch):
        db = _mock_db_session()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)
        monkeypatch.setattr(routes, "_load_user", lambda db_, uid: _mock_user())
        monkeypatch.setattr(
            wa_svc,
            "disable_credential",
            MagicMock(side_effect=wa_svc.CredentialNotFound("missing")),
        )
        req = routes.WebauthnDisableRequest()
        with pytest.raises(routes.HTTPException) as exc_info:
            await routes.disable_credential_route(
                credential_pk="missing",
                req=req,
                request=_mock_request(),
                actor=_actor(),
            )
        assert exc_info.value.status_code == 404
        assert exc_info.value.detail["code"] == "webauthn_credential_not_found"

    @pytest.mark.asyncio
    async def test_lockout_returns_409(self, monkeypatch):
        """Last-credential delete with policy=required → 409 unless
        acknowledge_lockout=True."""
        db = _mock_db_session()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)
        monkeypatch.setattr(routes, "_load_user", lambda db_, uid: _mock_user())
        monkeypatch.setattr(
            wa_svc,
            "disable_credential",
            MagicMock(side_effect=wa_svc.WouldCreateLockoutWebauthn("last")),
        )
        req = routes.WebauthnDisableRequest()
        with pytest.raises(routes.HTTPException) as exc_info:
            await routes.disable_credential_route(
                credential_pk="cred_77",
                req=req,
                request=_mock_request(),
                actor=_actor(),
            )
        assert exc_info.value.status_code == 409
        assert exc_info.value.detail["code"] == "would_create_lockout_webauthn"

    @pytest.mark.asyncio
    async def test_acknowledge_lockout_passthrough(self, monkeypatch):
        """When acknowledge_lockout=True is in the body, the route
        passes it through to the service so the service can decide."""
        db = _mock_db_session()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)
        monkeypatch.setattr(routes, "_load_user", lambda db_, uid: _mock_user())

        captured = {}

        def fake_disable(
            db, *, user, credential_pk, disabled_by_user_id, reason, acknowledge_lockout, ip, ua
        ):
            captured["acknowledge_lockout"] = acknowledge_lockout
            captured["reason"] = reason
            cred = MagicMock(id=credential_pk, status="disabled")
            cred.disabled_at = datetime.now(timezone.utc)
            cred.disabled_reason = reason
            return cred

        monkeypatch.setattr(wa_svc, "disable_credential", fake_disable)
        req = routes.WebauthnDisableRequest(reason="lost key", acknowledge_lockout=True)
        await routes.disable_credential_route(
            credential_pk="cred_77",
            req=req,
            request=_mock_request(),
            actor=_actor(),
        )
        assert captured["acknowledge_lockout"] is True
        assert captured["reason"] == "lost key"


# ===========================================================================
# list_credentials shape
# ===========================================================================


class TestListCredentials:
    @pytest.mark.asyncio
    async def test_projects_thin_payload(self, monkeypatch):
        db = _mock_db_session()
        monkeypatch.setattr(routes, "SessionLocal", lambda: db)

        c1 = MagicMock()
        c1.id = "c1"
        c1.label = "YubiKey"
        c1.aaguid = b"\xab" * 16
        c1.transports = ["usb", "nfc"]
        c1.sign_count = 7
        c1.created_at = datetime.now(timezone.utc)
        c1.last_used_at = datetime.now(timezone.utc)
        c2 = MagicMock()
        c2.id = "c2"
        c2.label = "Touch ID"
        c2.aaguid = None
        c2.transports = None
        c2.sign_count = 0
        c2.created_at = datetime.now(timezone.utc)
        c2.last_used_at = None
        monkeypatch.setattr(wa_svc, "list_credentials_for_user", MagicMock(return_value=[c1, c2]))

        body = await routes.list_credentials(actor=_actor())
        assert len(body["credentials"]) == 2
        assert body["credentials"][0]["credential_pk"] == "c1"
        assert body["credentials"][0]["aaguid_hex"] == "ab" * 16
        assert body["credentials"][1]["aaguid_hex"] is None
        assert body["credentials"][1]["transports"] is None


# ===========================================================================
# Router meta — confirm the prefix + presence of all 6 routes
# ===========================================================================


class TestRouterMeta:
    def test_prefix_and_tags(self):
        assert routes.webauthn_router.prefix == "/v1/auth/webauthn"
        assert "webauthn" in routes.webauthn_router.tags

    def test_all_six_routes_registered(self):
        paths = {(r.path, tuple(sorted(r.methods))) for r in routes.webauthn_router.routes}
        # Note: APIRouter prefix is NOT auto-prepended on .path; we
        # match the route-relative paths.
        expected = {
            ("/v1/auth/webauthn/register/start", ("POST",)),
            ("/v1/auth/webauthn/register/finish", ("POST",)),
            ("/v1/auth/webauthn/step-up/start", ("POST",)),
            ("/v1/auth/webauthn/step-up/finish", ("POST",)),
            ("/v1/auth/webauthn/credentials", ("GET",)),
            ("/v1/auth/webauthn/credentials/{credential_pk}", ("DELETE",)),
        }
        # Each path should appear; we use issubset because APIRouter
        # may report HEAD alongside GET.
        observed_paths = {p for p, _ in paths}
        expected_paths = {p for p, _ in expected}
        missing = expected_paths - observed_paths
        assert not missing, f"missing routes: {missing}"
