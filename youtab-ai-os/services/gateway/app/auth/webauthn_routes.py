"""Phase 5.F.1.4.c Commit 3a — WebAuthn ceremony routes.

Six new routes under ``/v1/auth/webauthn/*`` that wrap the service
module from Commit 2:

  POST   /v1/auth/webauthn/register/start        — mint registration challenge
  POST   /v1/auth/webauthn/register/finish       — verify attestation, store credential
  POST   /v1/auth/webauthn/step-up/start         — mint authentication challenge
  POST   /v1/auth/webauthn/step-up/finish        — verify assertion, grant step-up
  GET    /v1/auth/webauthn/credentials           — list caller's active credentials
  DELETE /v1/auth/webauthn/credentials/{pk}      — soft-disable a credential

**DORMANT IN PRODUCTION** (low-blast-radius rollout, per Commit 3a
plan locked 2026-05-14):

  * No admin endpoint can flip ``users.webauthn_policy`` to ``required``
    yet — that ships in Commit 3b along with the two-credential
    minimum invariant (§5 #9) at the same-transaction DB layer.
  * The ``/verify`` endpoint in ``mfa_routes.py`` IS modified in 3a
    to refuse TOTP when ``policy='required' AND user has ≥1 active
    credential``, but since no user can reach that state without
    3b's PATCH endpoint, this is a no-op for every existing user.
  * Bootstrap-via-TOTP enforcement (§5 #7 — subsequent enrolments
    require a WebAuthn step-up rather than TOTP) is **NOT** enforced
    in 3a. 3a accepts any valid step-up grant for the
    ``webauthn_register`` scope. Tracking via the audit payload's
    ``step_up_method`` field (recorded by the service layer in
    Commit 2). Full enforcement moves to a future commit alongside
    a ``method`` column on ``mfa_step_up_grants``.

**Design-doc mismatch note (recorded 2026-05-14):** the design doc §7
named the existing TOTP step-up endpoint as ``POST /v1/auth/mfa/step-up``
but the real route is ``POST /v1/auth/mfa/verify`` (see
``mfa_routes.py``). Pre-existing inconsistency carried by the
smoke scripts; not corrected in 3a. Operator decision is to update the
design doc rather than rename the endpoint (breaking change for any
caller using the correct name).

Exception → HTTP mapping uses ``exc.error_code`` set on each domain
exception in Commit 2.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.auth import webauthn_service as wa_svc
from app.auth.dependencies import (
    ROLE_OPERATOR,
    ROLE_SUPER_ADMIN,
    ROLE_TENANT_ADMIN,
    ROLE_VIEWER,
    require_any_role,
)
from app.auth.mfa_service import has_valid_step_up
from app.db.database import SessionLocal
from app.db.user_models import User


webauthn_router = APIRouter(prefix="/v1/auth/webauthn", tags=["webauthn"])


# ---------------------------------------------------------------------------
# Step-up scope used to gate registration ceremonies. Matches the design
# doc §7 (``webauthn_register``). Held constant here so changes are
# atomic — both 3a (the ceremony routes) and 3b (any operator-side
# scope updates) reference the same string.
# ---------------------------------------------------------------------------

STEP_UP_SCOPE_REGISTER: str = "webauthn_register"


# ---------------------------------------------------------------------------
# Dependencies + helpers (mirror mfa_routes.py for parity)
# ---------------------------------------------------------------------------


def _any_authenticated():
    return require_any_role(
        ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN, ROLE_OPERATOR, ROLE_VIEWER
    )


def _request_ctx(request: Request) -> dict:
    return {
        "ip": request.client.host if request.client else None,
        "ua": request.headers.get("user-agent"),
    }


def _load_user(db: Session, user_id: str) -> User:
    row = db.query(User).filter(User.id == user_id).first()
    if row is None:
        # Defensive — shouldn't happen because the JWT was valid, but
        # the user could have been deleted between token issue and
        # this call.
        raise HTTPException(status_code=404, detail="user_not_found")
    return row


def _wa_error(exc: wa_svc.WebauthnError, http_status: int) -> HTTPException:
    """Map a domain exception to HTTPException with the
    ``error_code`` from Commit 2 + a human-readable message."""
    return HTTPException(
        status_code=http_status,
        detail={"code": exc.error_code, "message": str(exc)},
    )


def _options_to_dict(options: Any) -> dict:
    """Best-effort serialisation of the fido2 ``CredentialCreationOptions``
    / ``CredentialRequestOptions`` to a JSON-safe dict for the
    client. Falls back to the object's ``__dict__`` if ``dict()`` is
    not supported."""
    if hasattr(options, "to_dict"):
        return options.to_dict()
    try:
        return dict(options)
    except TypeError:
        return getattr(options, "__dict__", {})


# ---------------------------------------------------------------------------
# Pydantic request / response schemas
# ---------------------------------------------------------------------------


class WebauthnRegisterStartRequest(BaseModel):
    """Body for ``POST /v1/auth/webauthn/register/start``.

    The label is captured at start (rather than finish) so the
    operator picks a name BEFORE driving their authenticator —
    avoids a UX where the user finishes the ceremony then has to
    type a label.
    """

    label: str = Field(..., min_length=1, max_length=128)


class WebauthnRegisterFinishRequest(BaseModel):
    """Body for ``POST /v1/auth/webauthn/register/finish``.

    ``registration_response`` is the raw client payload from
    ``navigator.credentials.create()``. The fido2 library parses
    its internal structure; we pass it through.
    """

    label: str = Field(..., min_length=1, max_length=128)
    registration_response: dict = Field(...)


class WebauthnStepUpStartRequest(BaseModel):
    """Body for ``POST /v1/auth/webauthn/step-up/start``."""

    scope: str = Field(..., min_length=1, max_length=64)


class WebauthnStepUpFinishRequest(BaseModel):
    """Body for ``POST /v1/auth/webauthn/step-up/finish``."""

    authentication_response: dict = Field(...)


class WebauthnDisableRequest(BaseModel):
    """Body for ``DELETE /v1/auth/webauthn/credentials/{pk}``."""

    reason: str = Field(default="user_request", min_length=1, max_length=128)
    acknowledge_lockout: bool = Field(default=False)


# ---------------------------------------------------------------------------
# 1. POST /v1/auth/webauthn/register/start
# ---------------------------------------------------------------------------


@webauthn_router.post("/register/start")
async def register_start(
    req: WebauthnRegisterStartRequest,
    request: Request,
    actor=Depends(_any_authenticated()),
) -> dict:
    """Mint a registration challenge for the calling user.

    Gates:
      * Auth via JWT (any role).
      * A valid step-up grant for scope ``webauthn_register``. The
        TOTP-only-for-bootstrap escalation per §5 #7 is NOT
        enforced here in 3a — any valid step-up suffices. (3b+
        ratchets this.)

    Returns the publicKey options the browser feeds to
    ``navigator.credentials.create()``, plus our own
    ``challenge_id`` for audit correlation and the operator-supplied
    label echoed back.
    """
    db: Session = SessionLocal()
    ctx = _request_ctx(request)
    try:
        if not has_valid_step_up(
            db, user_id=actor["user_id"], scope=STEP_UP_SCOPE_REGISTER
        ):
            raise HTTPException(
                status_code=403,
                detail={
                    "code": "step_up_required",
                    "scope": STEP_UP_SCOPE_REGISTER,
                    "message": (
                        "WebAuthn registration requires a recent step-up grant"
                        f" for scope='{STEP_UP_SCOPE_REGISTER}'. Mint one via"
                        " POST /v1/auth/mfa/verify (TOTP) first."
                    ),
                },
            )
        user = _load_user(db, actor["user_id"])
        try:
            result = wa_svc.start_registration(db, user=user, ip=ctx["ip"], ua=ctx["ua"])
        except wa_svc.CredentialCapExceeded as exc:
            raise _wa_error(exc, http_status=409)
        except wa_svc.WebauthnNotConfigured as exc:
            raise _wa_error(exc, http_status=500)
        db.commit()
        return {
            "publicKey": _options_to_dict(result.options),
            "challenge_id": result.challenge_id,
            "label": req.label,
        }
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 2. POST /v1/auth/webauthn/register/finish
# ---------------------------------------------------------------------------


@webauthn_router.post("/register/finish")
async def register_finish(
    req: WebauthnRegisterFinishRequest,
    request: Request,
    actor=Depends(_any_authenticated()),
) -> dict:
    """Verify the attestation + persist the credential.

    The challenge row is the stateless gate: a finish call with a
    bad/replayed/expired challenge is rejected by the service
    layer. No additional step-up check at finish time — the start
    endpoint already gated.
    """
    db: Session = SessionLocal()
    ctx = _request_ctx(request)
    try:
        user = _load_user(db, actor["user_id"])
        try:
            credential = wa_svc.finish_registration(
                db,
                user=user,
                registration_response=req.registration_response,
                label=req.label,
                # 3a always passes 'totp' because we don't yet
                # track step-up method on the grant row. The audit
                # row is still useful for "when did this credential
                # get registered" forensics; the method bit moves
                # to a future commit alongside grant-method tracking.
                step_up_method="totp",
                ip=ctx["ip"],
                ua=ctx["ua"],
            )
        except wa_svc.ChallengeExpired as exc:
            raise _wa_error(exc, http_status=410)
        except wa_svc.ChallengeReplayBlocked as exc:
            raise _wa_error(exc, http_status=409)
        except wa_svc.CredentialCapExceeded as exc:
            raise _wa_error(exc, http_status=409)
        except wa_svc.InvalidAttestation as exc:
            raise _wa_error(exc, http_status=422)
        except wa_svc.WebauthnNotConfigured as exc:
            raise _wa_error(exc, http_status=500)
        db.commit()
        return {
            "credential_pk": credential.id,
            "label": credential.label,
            "aaguid_hex": credential.aaguid.hex() if credential.aaguid else None,
            "created_at": credential.created_at.isoformat() if credential.created_at else None,
        }
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 3. POST /v1/auth/webauthn/step-up/start
# ---------------------------------------------------------------------------


@webauthn_router.post("/step-up/start")
async def step_up_start(
    req: WebauthnStepUpStartRequest,
    request: Request,
    actor=Depends(_any_authenticated()),
) -> dict:
    """Mint an authentication challenge for ``scope``.

    Returns the publicKey assertion options. The user's active
    credentials populate ``allowCredentials`` so the browser can
    pick the right key.
    """
    db: Session = SessionLocal()
    ctx = _request_ctx(request)
    try:
        user = _load_user(db, actor["user_id"])
        try:
            result = wa_svc.start_authentication(
                db, user=user, scope=req.scope, ip=ctx["ip"], ua=ctx["ua"]
            )
        except wa_svc.WebauthnNotConfigured as exc:
            raise _wa_error(exc, http_status=500)
        db.commit()
        return {
            "publicKey": _options_to_dict(result.options),
            "challenge_id": result.challenge_id,
            "scope": req.scope,
        }
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 4. POST /v1/auth/webauthn/step-up/finish
# ---------------------------------------------------------------------------


@webauthn_router.post("/step-up/finish")
async def step_up_finish(
    req: WebauthnStepUpFinishRequest,
    request: Request,
    actor=Depends(_any_authenticated()),
) -> dict:
    """Verify the assertion + grant the step-up.

    The service layer calls ``grant_step_up`` internally on success;
    we return the resulting grant's metadata so the client can
    cache the TTL.
    """
    db: Session = SessionLocal()
    ctx = _request_ctx(request)
    try:
        user = _load_user(db, actor["user_id"])
        try:
            credential, grant = wa_svc.finish_authentication(
                db,
                user=user,
                authentication_response=req.authentication_response,
                ip=ctx["ip"],
                ua=ctx["ua"],
            )
        except wa_svc.ChallengeExpired as exc:
            raise _wa_error(exc, http_status=410)
        except wa_svc.ChallengeReplayBlocked as exc:
            raise _wa_error(exc, http_status=409)
        except wa_svc.CredentialNotFound as exc:
            raise _wa_error(exc, http_status=404)
        except wa_svc.CounterRollbackDetected as exc:
            # Service layer auto-disabled the credential + audited.
            # 403 communicates "your credential is no longer usable"
            # without leaking the exact reason in the message.
            raise _wa_error(exc, http_status=403)
        except wa_svc.InvalidAssertion as exc:
            raise _wa_error(exc, http_status=403)
        except wa_svc.WebauthnNotConfigured as exc:
            raise _wa_error(exc, http_status=500)
        db.commit()
        return {
            "ok": True,
            "scope": grant.scope,
            "credential_pk": credential.id,
            "expires_at": grant.expires_at.isoformat() if grant.expires_at else None,
            "granted_at": grant.granted_at.isoformat() if grant.granted_at else None,
        }
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 5. GET /v1/auth/webauthn/credentials
# ---------------------------------------------------------------------------


@webauthn_router.get("/credentials")
async def list_credentials(actor=Depends(_any_authenticated())) -> dict:
    """List the caller's own active credentials (newest first).

    Returns a thin projection — no public_key bytes, no AAGUID
    blob. Just the fields a user-facing UI needs to render the
    "your registered keys" list.
    """
    db: Session = SessionLocal()
    try:
        rows = wa_svc.list_credentials_for_user(db, user_id=actor["user_id"])
        return {
            "credentials": [
                {
                    "credential_pk": r.id,
                    "label": r.label,
                    "aaguid_hex": r.aaguid.hex() if r.aaguid else None,
                    "transports": r.transports,
                    "sign_count": int(r.sign_count or 0),
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                    "last_used_at": r.last_used_at.isoformat() if r.last_used_at else None,
                }
                for r in rows
            ]
        }
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 6. DELETE /v1/auth/webauthn/credentials/{credential_pk}
# ---------------------------------------------------------------------------


@webauthn_router.delete("/credentials/{credential_pk}")
async def disable_credential_route(
    credential_pk: str,
    req: WebauthnDisableRequest,
    request: Request,
    actor=Depends(_any_authenticated()),
) -> dict:
    """Soft-disable one of the caller's own credentials.

    Last-credential protection (§5 #4): if the user's policy is
    ``webauthn_required`` and this would drop them below one active
    credential, the service refuses unless ``acknowledge_lockout=True``.
    In 3a no user has ``policy=required`` yet (admin PATCH for that
    ships in 3b), so the protection is dormant — but the code path
    is exercised by tests.
    """
    db: Session = SessionLocal()
    ctx = _request_ctx(request)
    try:
        user = _load_user(db, actor["user_id"])
        try:
            credential = wa_svc.disable_credential(
                db,
                user=user,
                credential_pk=credential_pk,
                disabled_by_user_id=actor["user_id"],
                reason=req.reason,
                acknowledge_lockout=req.acknowledge_lockout,
                ip=ctx["ip"],
                ua=ctx["ua"],
            )
        except wa_svc.CredentialNotFound as exc:
            raise _wa_error(exc, http_status=404)
        except wa_svc.WouldCreateLockoutWebauthn as exc:
            raise _wa_error(exc, http_status=409)
        db.commit()
        return {
            "credential_pk": credential.id,
            "status": credential.status,
            "disabled_at": credential.disabled_at.isoformat() if credential.disabled_at else None,
            "disabled_reason": credential.disabled_reason,
        }
    finally:
        db.close()


__all__ = ["webauthn_router", "STEP_UP_SCOPE_REGISTER"]
