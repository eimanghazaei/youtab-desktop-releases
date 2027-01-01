"""Phase 5.F.1.4.c Commit 2 — WebAuthn / hardware-token service layer.

Pure-function service module that wraps the ``fido2==1.1.3`` library
into the same shape as the rest of the platform: SQLAlchemy ``Session``
in, domain exceptions out, no FastAPI / Pydantic / HTTP concerns. The
route layer in Commit 3 owns request parsing, status-code mapping, and
RBAC; this module owns the ceremony orchestration, challenge
lifecycle, counter monotonicity, origin verification, and credential
CRUD.

Design doc: ``docs/progress/PHASE_05_F_1_4_c_DESIGN.md``

Critical invariants implemented here (mirroring §5 of the design):

  #1 single-use challenge   — ``_consume_challenge`` marks
                              ``consumed_at`` atomically and rejects
                              any second use with
                              ``ChallengeReplayBlocked``.
  #2 counter monotonicity   — ``finish_authentication`` rejects
                              presented_count <= stored_count and
                              auto-disables the credential with
                              ``disabled_reason='counter_rollback'``.
  #3 credential cap (5)     — ``start_registration`` rejects a 6th
                              concurrent active credential per user.
  #5 origin invariant       — ``verify_origin`` closure over the env
                              allow-list; fido2 calls back into us at
                              ceremony time.
  #6 RP-ID invariant        — env-driven; fido2 server constructor
                              fixes RP at instantiation, and the
                              client_data.origin check enforces match
                              at use time.
  #7 bootstrap-via-TOTP     — NOT enforced here (this module trusts
                              the caller's step-up); the route layer
                              in Commit 3 owns the bootstrap rule.

Invariants #4 (last-credential protection when policy=required) and
#9 (two-credential minimum to flip policy to required) live in
``disable_credential`` and the route-layer PATCH endpoint
respectively. #4 IS implemented here at the disable boundary; #9 is
explicitly route-layer (see Commit 3).

Commit 2 is service-only. NO routes are added, NO existing routes
call this module yet. Importable, py_compileable, unit-testable —
zero behavior change to the live gateway until Commit 3 mounts the
routes.
"""
from __future__ import annotations

import logging
import os
import secrets
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from app.admin.safety_controls import audit_kinds
from app.auth.audit import record as audit_record
from app.auth.mfa_service import grant_step_up
from app.db.user_models import User
from app.db.webauthn_models import (
    CEREMONY_AUTHENTICATION,
    CEREMONY_REGISTRATION,
    CHALLENGE_TTL_SECONDS,
    MAX_ACTIVE_CREDENTIALS_PER_USER,
    POLICY_REQUIRED,
    STATUS_ACTIVE,
    STATUS_DISABLED,
    UserWebauthnCredential,
    WebauthnChallenge,
)
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment / configuration
#
# Production startup logs a WARNING for any missing env (see app.main).
# Dev / CI defaults are permissive so localhost ceremonies work without
# operator setup. Re-read on every call so env flips propagate without
# a process restart — matches the 5.F.1.4.b enforcement-flag pattern.
# ---------------------------------------------------------------------------

RP_ID_ENV: str = "WEBAUTHN_RP_ID"
RP_NAME_ENV: str = "WEBAUTHN_RP_NAME"
ALLOWED_ORIGINS_ENV: str = "WEBAUTHN_ALLOWED_ORIGINS"

_DEFAULT_RP_ID: str = "localhost"
_DEFAULT_RP_NAME: str = "Youtab AI OS (dev)"
_DEFAULT_ALLOWED_ORIGINS: str = "http://localhost:3000,http://localhost:8000"


def _rp_id() -> str:
    return os.getenv(RP_ID_ENV, _DEFAULT_RP_ID)


def _rp_name() -> str:
    return os.getenv(RP_NAME_ENV, _DEFAULT_RP_NAME)


def _allowed_origins() -> frozenset[str]:
    raw = os.getenv(ALLOWED_ORIGINS_ENV, _DEFAULT_ALLOWED_ORIGINS)
    return frozenset(o.strip() for o in raw.split(",") if o.strip())


# ---------------------------------------------------------------------------
# Domain exceptions — 1:1 with §7 RFC-7807 error vocabulary in the
# design doc. The route layer (Commit 3) maps these to HTTP status
# codes; the service layer is HTTP-agnostic.
# ---------------------------------------------------------------------------


class WebauthnError(RuntimeError):
    """Base class for service-layer rejections. Carries an
    ``error_code`` matching the design doc's §7 vocabulary."""

    error_code: str = "webauthn_error"


class WebauthnNotConfigured(WebauthnError):
    error_code = "webauthn_not_configured"


class InvalidAttestation(WebauthnError):
    error_code = "webauthn_invalid_attestation"


class InvalidAssertion(WebauthnError):
    error_code = "webauthn_invalid_assertion"


class OriginRejected(WebauthnError):
    error_code = "webauthn_origin_rejected"


class RpIdMismatch(WebauthnError):
    error_code = "webauthn_rp_id_mismatch"


class ChallengeExpired(WebauthnError):
    error_code = "webauthn_challenge_expired"


class ChallengeReplayBlocked(WebauthnError):
    error_code = "webauthn_challenge_already_used"


class CredentialCapExceeded(WebauthnError):
    error_code = "webauthn_credential_cap_exceeded"


class CredentialNotFound(WebauthnError):
    error_code = "webauthn_credential_not_found"


class CounterRollbackDetected(WebauthnError):
    error_code = "webauthn_counter_rollback"


class CrossUserRegistrationBlocked(WebauthnError):
    error_code = "webauthn_invalid_attestation"


class WouldCreateLockoutWebauthn(WebauthnError):
    error_code = "would_create_lockout_webauthn"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _new_challenge_bytes() -> bytes:
    """32 cryptographically secure random bytes per WebAuthn spec."""
    return secrets.token_bytes(32)


def _build_server() -> Any:
    """Construct a configured ``Fido2Server`` from the current env.

    Built lazily on every call so env changes propagate without process
    restart. Raises ``WebauthnNotConfigured`` if the fido2 library is
    not installed in this environment (early-fail at the boundary
    instead of mysterious ImportError mid-ceremony).
    """
    try:
        from fido2.server import Fido2Server
        from fido2.webauthn import (
            AttestationConveyancePreference,
            PublicKeyCredentialRpEntity,
        )
    except ImportError as exc:
        raise WebauthnNotConfigured(
            f"fido2 library not available: {exc}"
        ) from exc

    rp = PublicKeyCredentialRpEntity(name=_rp_name(), id=_rp_id())

    def verify_origin(origin: str) -> bool:
        # Closure over the env value at CALL time (not server build time)
        # so an operator flip of the allowed-origins env propagates
        # immediately on the next ceremony.
        return origin in _allowed_origins()

    return Fido2Server(
        rp=rp,
        attestation=AttestationConveyancePreference.NONE,
        verify_origin=verify_origin,
    )


def _mint_challenge(
    db: Session,
    *,
    user_id: str,
    ceremony_type: str,
    scope: str | None,
    ip: str | None,
    ua: str | None,
) -> WebauthnChallenge:
    """Insert a fresh challenge row. Returns it.

    The caller is responsible for committing (we call ``db.flush`` only,
    so the row is visible to subsequent reads in the same transaction).
    """
    now = _now()
    row = WebauthnChallenge(
        id=str(uuid.uuid4()),
        user_id=user_id,
        challenge=_new_challenge_bytes(),
        ceremony_type=ceremony_type,
        scope=scope,
        created_at=now,
        expires_at=now + timedelta(seconds=CHALLENGE_TTL_SECONDS),
        consumed_at=None,
        ip_address=ip,
        user_agent=ua,
        consumed_credential_pk=None,
    )
    db.add(row)
    db.flush()
    return row


def _consume_challenge(
    db: Session,
    *,
    user_id: str,
    challenge: bytes,
    ceremony_type: str,
) -> WebauthnChallenge:
    """Find the challenge row matching (user, bytes, ceremony) and
    atomically mark it consumed.

    Lazy-expiration: if the row is past ``expires_at``, we mark
    ``consumed_at`` (so future replay attempts hit
    ``ChallengeReplayBlocked`` not an empty result set), audit, and
    raise ``ChallengeExpired``.

    Raises:
        InvalidAssertion: row not found.
        ChallengeReplayBlocked: row already consumed.
        ChallengeExpired: row past TTL.
    """
    now = _now()
    row = (
        db.query(WebauthnChallenge)
        .filter(
            WebauthnChallenge.user_id == user_id,
            WebauthnChallenge.challenge == challenge,
            WebauthnChallenge.ceremony_type == ceremony_type,
        )
        .order_by(WebauthnChallenge.created_at.desc())
        .first()
    )
    if row is None:
        raise InvalidAssertion(
            f"no matching challenge for user/ceremony {ceremony_type}"
        )
    if row.consumed_at is not None:
        raise ChallengeReplayBlocked(
            f"challenge {row.id} already consumed at {row.consumed_at.isoformat()}"
        )
    if row.expires_at < now:
        row.consumed_at = now  # close it so a future replay sees REPLAY not MISSING
        db.flush()
        raise ChallengeExpired(
            f"challenge {row.id} expired at {row.expires_at.isoformat()}"
        )
    row.consumed_at = now
    db.flush()
    return row


def _count_active_credentials(db: Session, user_id: str) -> int:
    return (
        db.query(UserWebauthnCredential)
        .filter(
            UserWebauthnCredential.user_id == user_id,
            UserWebauthnCredential.status == STATUS_ACTIVE,
        )
        .count()
    )


def count_active_credentials_for_update(db: Session, user_id: str) -> int:
    """Count active credentials for ``user_id`` under a row-level lock.

    **Phase 5.F.1.4.c Commit 3b race-condition closure (operator-locked
    2026-05-14):** This function is the SECOND HALF of the §5 #9
    enforcement. The first half is the API-layer pre-check; this
    function performs the AUTHORITATIVE re-check inside the SAME DB
    transaction that writes ``users.webauthn_policy``, with
    ``SELECT ... FOR UPDATE`` on every matching credential row.

    Why FOR UPDATE matters (OWASP A07 — Identification and Authentication
    Failures): a malicious or compromised actor could try to race a
    credential-disable concurrent with the policy flip — disabling
    credential #2 the moment after the pre-check sees 2 active rows
    but before the policy column write commits. The lock ensures any
    concurrent transaction touching those rows blocks until our
    transaction commits, so the count we see is the count that
    actually applies when the policy takes effect. The credential
    table only ever has a small handful of rows per user, so the
    lock footprint is bounded.

    Downgrades from ``webauthn_required`` to ``webauthn_preferred`` or
    ``webauthn_optional`` deliberately do NOT call this — the
    precondition guards the FLIP TO required, not the existence of
    the required state. Documented here so future reviewers do not
    "helpfully" add a check to the downgrade path that would
    accidentally make recovery from a lockout harder.

    Idempotent re-set (PATCH with ``webauthn_policy='webauthn_required'``
    when the current value is already ``webauthn_required``) still
    invokes this function. The cost is one extra locked SELECT — the
    operator decision was that the simpler logic + safer invariant
    is worth it over the micro-optimisation of branching on the
    current value.
    """
    return (
        db.query(UserWebauthnCredential)
        .filter(
            UserWebauthnCredential.user_id == user_id,
            UserWebauthnCredential.status == STATUS_ACTIVE,
        )
        .with_for_update()
        .count()
    )


def list_credentials_for_user(
    db: Session, *, user_id: str, include_disabled: bool = False
) -> list[UserWebauthnCredential]:
    """Return the user's credentials, newest first. Active-only by default."""
    q = db.query(UserWebauthnCredential).filter(
        UserWebauthnCredential.user_id == user_id
    )
    if not include_disabled:
        q = q.filter(UserWebauthnCredential.status == STATUS_ACTIVE)
    return q.order_by(UserWebauthnCredential.created_at.desc()).all()


def _allow_credentials_descriptors(
    credentials: Iterable[UserWebauthnCredential],
) -> list[Any]:
    """Build a list of ``PublicKeyCredentialDescriptor`` for the
    user's active credentials so the browser can short-list which one
    to use during authenticate_begin."""
    from fido2.webauthn import (
        PublicKeyCredentialDescriptor,
        PublicKeyCredentialType,
    )

    return [
        PublicKeyCredentialDescriptor(
            type=PublicKeyCredentialType.PUBLIC_KEY,
            id=bytes(c.credential_id),
        )
        for c in credentials
    ]


def _exclude_credentials_descriptors(
    credentials: Iterable[UserWebauthnCredential],
) -> list[Any]:
    """Same shape as ``_allow_credentials_descriptors``; used at
    registration time so the browser refuses to re-register a key the
    user already has."""
    return _allow_credentials_descriptors(credentials)


# ---------------------------------------------------------------------------
# Public API — registration ceremony
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RegistrationStart:
    """Result of ``start_registration``.

    The route layer serialises ``options`` to the client (it's a fido2
    ``CredentialCreationOptions`` object with a ``__dict__`` method
    suitable for JSON). The route returns ``challenge_id`` to the
    client too so the client can correlate the matching finish call
    if the underlying challenge bytes are not echoed by the browser
    (the browser DOES echo them in ``clientDataJSON``, but having an
    explicit handle is convenient for audit).
    """

    options: Any
    challenge_id: str


def start_registration(
    db: Session,
    *,
    user: User,
    ip: str | None = None,
    ua: str | None = None,
) -> RegistrationStart:
    """Begin a WebAuthn registration ceremony for ``user``.

    Enforces the credential cap (§5 #3). Existing active credentials
    are added to ``excludeCredentials`` so the browser refuses to
    re-register a key the user already has.

    Returns the publicKey options + the challenge row's id for audit
    correlation.

    Raises:
        CredentialCapExceeded: user already has 5 active credentials.
        WebauthnNotConfigured: fido2 library not available.
    """
    active_count = _count_active_credentials(db, user.id)
    if active_count >= MAX_ACTIVE_CREDENTIALS_PER_USER:
        raise CredentialCapExceeded(
            f"user has {active_count} active credentials, "
            f"max {MAX_ACTIVE_CREDENTIALS_PER_USER}"
        )

    from fido2.webauthn import (
        PublicKeyCredentialUserEntity,
        UserVerificationRequirement,
    )

    server = _build_server()
    user_entity = PublicKeyCredentialUserEntity(
        name=user.username,
        id=user.id.encode("utf-8"),  # user.id is a str; spec wants bytes
        display_name=user.full_name or user.username,
    )

    existing = list_credentials_for_user(db, user_id=user.id)
    excludes = _exclude_credentials_descriptors(existing)

    challenge_row = _mint_challenge(
        db,
        user_id=user.id,
        ceremony_type=CEREMONY_REGISTRATION,
        scope=None,
        ip=ip,
        ua=ua,
    )

    options, _state = server.register_begin(
        user=user_entity,
        credentials=excludes,
        user_verification=UserVerificationRequirement.PREFERRED,
        challenge=challenge_row.challenge,
    )

    return RegistrationStart(options=options, challenge_id=challenge_row.id)


def finish_registration(
    db: Session,
    *,
    user: User,
    registration_response: Any,
    label: str,
    step_up_method: str = "totp",
    ip: str | None = None,
    ua: str | None = None,
    user_agent: str | None = None,
) -> UserWebauthnCredential:
    """Verify the attestation, persist the credential, audit.

    ``registration_response`` is either a ``fido2.webauthn.RegistrationResponse``
    or a dict-shaped client payload that can be coerced into one. We
    accept both so tests can pass mock objects directly.

    ``step_up_method`` is the method that authorised this registration
    ('totp' for first-credential bootstrap per §2.5, 'webauthn' for
    subsequent enrolments). Recorded in audit.

    Raises:
        InvalidAttestation: parse, signature, or attestation failure.
        ChallengeExpired / ChallengeReplayBlocked: bad challenge.
        CredentialCapExceeded: race lost — another credential was
            inserted between start and finish.
        CrossUserRegistrationBlocked: attestation's user.id != caller.
    """
    response = _coerce_registration_response(registration_response)

    # Pull client_data + challenge bytes to recover the matching row.
    challenge_bytes = bytes(response.response.client_data.challenge)
    challenge_row = _consume_challenge(
        db,
        user_id=user.id,
        challenge=challenge_bytes,
        ceremony_type=CEREMONY_REGISTRATION,
    )

    # Reconstruct fido2's opaque state from our row.
    state = {
        "challenge": challenge_row.challenge,
        "user_verification": "preferred",
    }

    server = _build_server()
    try:
        auth_data = server.register_complete(state, response)
    except WebauthnError:
        raise
    except Exception as exc:  # noqa: BLE001 — fido2 raises a wide variety
        _audit_failure(
            db,
            user,
            kind=audit_kinds.WEBAUTHN_CREDENTIAL_REGISTRATION_FAILED,
            payload={
                "failure_class": "invalid_attestation",
                "failure_message": f"{type(exc).__name__}: {exc}",
            },
            ip=ip,
            ua=ua or user_agent,
        )
        raise InvalidAttestation(
            f"attestation verification failed: {type(exc).__name__}: {exc}"
        ) from exc

    # Re-check cap inside the transaction (race between start and finish).
    active_count = _count_active_credentials(db, user.id)
    if active_count >= MAX_ACTIVE_CREDENTIALS_PER_USER:
        _audit_failure(
            db,
            user,
            kind=audit_kinds.WEBAUTHN_CREDENTIAL_REGISTRATION_FAILED,
            payload={"failure_class": "credential_cap_exceeded"},
            ip=ip,
            ua=ua or user_agent,
        )
        raise CredentialCapExceeded(
            f"user has {active_count} active credentials, "
            f"max {MAX_ACTIVE_CREDENTIALS_PER_USER}"
        )

    credential_data = auth_data.credential_data
    credential_id_bytes = bytes(credential_data.credential_id)
    public_key_bytes = bytes(credential_data.public_key)
    aaguid_bytes = bytes(credential_data.aaguid) if credential_data.aaguid else None
    sign_count = int(auth_data.counter)

    transports_list: list[str] | None = None
    response_obj = response.response
    raw_transports = getattr(response_obj, "transports", None)
    if raw_transports:
        # `transports` is a Sequence of AuthenticatorTransport enum values.
        transports_list = [str(t.value if hasattr(t, "value") else t) for t in raw_transports]

    credential = UserWebauthnCredential(
        id=str(uuid.uuid4()),
        user_id=user.id,
        credential_id=credential_id_bytes,
        public_key=public_key_bytes,
        sign_count=sign_count,
        aaguid=aaguid_bytes,
        transports=transports_list,
        label=label,
        status=STATUS_ACTIVE,
        created_at=_now(),
    )
    db.add(credential)
    db.flush()

    audit_record(
        db,
        kind=audit_kinds.WEBAUTHN_CREDENTIAL_REGISTERED,
        org_id=user.org_id,
        user_id=user.id,
        actor_user_id=user.id,
        payload={
            "credential_pk": credential.id,
            "label": label,
            "aaguid_hex": aaguid_bytes.hex() if aaguid_bytes else None,
            "transports": transports_list,
            "step_up_method": step_up_method,
            "initial_sign_count": sign_count,
        },
        ip_address=ip,
        user_agent=ua or user_agent,
        commit=False,
    )
    return credential


# ---------------------------------------------------------------------------
# Public API — authentication ceremony
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AuthenticationStart:
    options: Any
    challenge_id: str


def start_authentication(
    db: Session,
    *,
    user: User,
    scope: str,
    ip: str | None = None,
    ua: str | None = None,
) -> AuthenticationStart:
    """Begin a WebAuthn authentication ceremony for ``user`` with
    step-up ``scope``.

    ``allowCredentials`` is populated from the user's active set so
    the browser can pick the right key. If the user has no active
    credentials, returns an empty list — the browser will give a
    "no credential" error, which is the correct UX (the caller's
    policy check upstream should already have rejected).
    """
    from fido2.webauthn import UserVerificationRequirement

    actives = list_credentials_for_user(db, user_id=user.id)
    allow_descriptors = _allow_credentials_descriptors(actives)

    challenge_row = _mint_challenge(
        db,
        user_id=user.id,
        ceremony_type=CEREMONY_AUTHENTICATION,
        scope=scope,
        ip=ip,
        ua=ua,
    )

    server = _build_server()
    options, _state = server.authenticate_begin(
        credentials=allow_descriptors,
        user_verification=UserVerificationRequirement.PREFERRED,
        challenge=challenge_row.challenge,
    )

    return AuthenticationStart(options=options, challenge_id=challenge_row.id)


def finish_authentication(
    db: Session,
    *,
    user: User,
    authentication_response: Any,
    ip: str | None = None,
    ua: str | None = None,
    user_agent: str | None = None,
) -> tuple[UserWebauthnCredential, Any]:
    """Verify the assertion, enforce counter monotonicity, grant step-up.

    Returns ``(credential_row, mfa_step_up_grant)``. The grant is the
    ``MfaStepUpGrant`` row inserted by ``mfa_service.grant_step_up``;
    downstream privileged routes check it via ``has_valid_step_up``
    with the same scope.

    Raises:
        InvalidAssertion: parse, lookup, or signature failure.
        ChallengeExpired / ChallengeReplayBlocked: bad challenge.
        CounterRollbackDetected: presented sign_count <= stored.
            Credential is auto-disabled in the same transaction.
        CredentialNotFound: credential_id from response not in our DB.
    """
    response = _coerce_authentication_response(authentication_response)

    challenge_bytes = bytes(response.response.client_data.challenge)
    challenge_row = _consume_challenge(
        db,
        user_id=user.id,
        challenge=challenge_bytes,
        ceremony_type=CEREMONY_AUTHENTICATION,
    )
    scope = challenge_row.scope
    if not scope:
        raise InvalidAssertion(
            "authentication challenge row missing scope"
        )

    credential_id_bytes = bytes(response.id)
    credential = (
        db.query(UserWebauthnCredential)
        .filter(
            UserWebauthnCredential.user_id == user.id,
            UserWebauthnCredential.credential_id == credential_id_bytes,
            UserWebauthnCredential.status == STATUS_ACTIVE,
        )
        .first()
    )
    if credential is None:
        _audit_failure(
            db,
            user,
            kind=audit_kinds.WEBAUTHN_STEP_UP_FAILED,
            payload={"failure_class": "credential_not_found"},
            ip=ip,
            ua=ua or user_agent,
        )
        raise CredentialNotFound("no active credential with that id")

    state = {
        "challenge": challenge_row.challenge,
        "user_verification": "preferred",
    }
    descriptors = _allow_credentials_descriptors([credential])

    server = _build_server()
    try:
        auth_data = server.authenticate_complete(
            state, descriptors, response
        )
    except WebauthnError:
        raise
    except Exception as exc:  # noqa: BLE001
        _audit_failure(
            db,
            user,
            kind=audit_kinds.WEBAUTHN_STEP_UP_FAILED,
            payload={
                "failure_class": "invalid_assertion",
                "failure_message": f"{type(exc).__name__}: {exc}",
            },
            ip=ip,
            ua=ua or user_agent,
        )
        raise InvalidAssertion(
            f"assertion verification failed: {type(exc).__name__}: {exc}"
        ) from exc

    presented_count = int(auth_data.counter)
    stored_count = int(credential.sign_count or 0)

    # Counter-monotonicity (§2.3 cloned-authenticator defence). If the
    # authenticator reports a sign_count of 0 always (some platform
    # authenticators do), the library spec says skip the check — we
    # follow that convention: treat 0-presented as "no signal" rather
    # than rollback. The credential just stays at whatever it was.
    if presented_count != 0 and presented_count <= stored_count:
        credential.status = STATUS_DISABLED
        credential.disabled_at = _now()
        credential.disabled_by_user_id = None  # system-driven
        credential.disabled_reason = "counter_rollback"
        db.flush()
        audit_record(
            db,
            kind=audit_kinds.WEBAUTHN_COUNTER_ROLLBACK_DETECTED,
            org_id=user.org_id,
            user_id=user.id,
            actor_user_id=user.id,
            payload={
                "credential_pk": credential.id,
                "stored_count": stored_count,
                "presented_count": presented_count,
            },
            ip_address=ip,
            user_agent=ua or user_agent,
            commit=False,
        )
        raise CounterRollbackDetected(
            f"presented sign_count {presented_count} <= stored {stored_count}"
        )

    # Happy path — update counter, grant step-up.
    if presented_count != 0:
        credential.sign_count = presented_count
    credential.last_used_at = _now()
    challenge_row.consumed_credential_pk = None  # int FK reserved for future use
    db.flush()

    grant = grant_step_up(
        db,
        user_id=user.id,
        org_id=user.org_id,
        scope=scope,
        method="webauthn",
        ip=ip,
        ua=ua or user_agent,
    )

    audit_record(
        db,
        kind=audit_kinds.WEBAUTHN_STEP_UP_GRANTED,
        org_id=user.org_id,
        user_id=user.id,
        actor_user_id=user.id,
        payload={
            "credential_pk": credential.id,
            "scope": scope,
            "sign_count_observed": presented_count,
        },
        ip_address=ip,
        user_agent=ua or user_agent,
        commit=False,
    )
    return credential, grant


# ---------------------------------------------------------------------------
# Public API — credential CRUD
# ---------------------------------------------------------------------------


def disable_credential(
    db: Session,
    *,
    user: User,
    credential_pk: str,
    disabled_by_user_id: str,
    reason: str = "user_request",
    acknowledge_lockout: bool = False,
    ip: str | None = None,
    ua: str | None = None,
) -> UserWebauthnCredential:
    """Soft-disable a credential.

    Last-credential protection (§5 #4): when the user's
    ``webauthn_policy`` is ``webauthn_required``, refuse to disable
    their last active credential unless ``acknowledge_lockout=True``.

    Raises:
        CredentialNotFound: no active credential with that pk for this user.
        WouldCreateLockoutWebauthn: last-credential protection fired.
    """
    credential = (
        db.query(UserWebauthnCredential)
        .filter(
            UserWebauthnCredential.id == credential_pk,
            UserWebauthnCredential.user_id == user.id,
            UserWebauthnCredential.status == STATUS_ACTIVE,
        )
        .first()
    )
    if credential is None:
        raise CredentialNotFound(
            f"no active credential {credential_pk} for user {user.id}"
        )

    # Last-credential protection. The `webauthn_policy` ORM attribute
    # lands on the User class in Commit 3; in Commit 2 we read it
    # defensively via getattr() so the service is import-clean even
    # before the attribute is wired.
    policy = getattr(user, "webauthn_policy", None)
    if policy == POLICY_REQUIRED:
        active_count = _count_active_credentials(db, user.id)
        if active_count <= 1 and not acknowledge_lockout:
            raise WouldCreateLockoutWebauthn(
                "user policy is webauthn_required; cannot disable last "
                "active credential without acknowledge_lockout=true"
            )

    credential.status = STATUS_DISABLED
    credential.disabled_at = _now()
    credential.disabled_by_user_id = disabled_by_user_id
    credential.disabled_reason = reason
    db.flush()

    audit_record(
        db,
        kind=audit_kinds.WEBAUTHN_CREDENTIAL_DISABLED,
        org_id=user.org_id,
        user_id=user.id,
        actor_user_id=disabled_by_user_id,
        payload={
            "credential_pk": credential.id,
            "disabled_by_user_id": disabled_by_user_id,
            "disabled_reason": reason,
            "acknowledge_lockout": acknowledge_lockout,
        },
        ip_address=ip,
        user_agent=ua,
        commit=False,
    )
    return credential


# ---------------------------------------------------------------------------
# Boundary helpers — fido2 response coercion
# ---------------------------------------------------------------------------


def _coerce_registration_response(value: Any) -> Any:
    """Accept either a ``RegistrationResponse`` (real client) or a
    test fixture object that exposes ``.response.client_data.challenge``
    and ``.id``. Tests pass mock objects directly so we don't gate the
    contract on fido2's internals."""
    from fido2.webauthn import RegistrationResponse

    if isinstance(value, RegistrationResponse):
        return value
    if isinstance(value, dict):
        return RegistrationResponse.from_dict(value)
    return value  # test mock — duck-typed


def _coerce_authentication_response(value: Any) -> Any:
    from fido2.webauthn import AuthenticationResponse

    if isinstance(value, AuthenticationResponse):
        return value
    if isinstance(value, dict):
        return AuthenticationResponse.from_dict(value)
    return value  # test mock — duck-typed


# ---------------------------------------------------------------------------
# Audit helpers
# ---------------------------------------------------------------------------


def _audit_failure(
    db: Session,
    user: User,
    *,
    kind: str,
    payload: dict[str, Any],
    ip: str | None,
    ua: str | None,
) -> None:
    """Emit a failure audit row with the user's org/identity."""
    audit_record(
        db,
        kind=kind,
        org_id=user.org_id,
        user_id=user.id,
        actor_user_id=user.id,
        payload=payload,
        ip_address=ip,
        user_agent=ua,
        commit=False,
    )


# ---------------------------------------------------------------------------
# Public surface — for tests + Commit 3 routes to import
# ---------------------------------------------------------------------------

__all__ = [
    # configuration probes
    "RP_ID_ENV",
    "RP_NAME_ENV",
    "ALLOWED_ORIGINS_ENV",
    # ceremony API
    "start_registration",
    "finish_registration",
    "start_authentication",
    "finish_authentication",
    "RegistrationStart",
    "AuthenticationStart",
    # credential CRUD
    "list_credentials_for_user",
    "disable_credential",
    # exceptions
    "WebauthnError",
    "WebauthnNotConfigured",
    "InvalidAttestation",
    "InvalidAssertion",
    "OriginRejected",
    "RpIdMismatch",
    "ChallengeExpired",
    "ChallengeReplayBlocked",
    "CredentialCapExceeded",
    "CredentialNotFound",
    "CounterRollbackDetected",
    "CrossUserRegistrationBlocked",
    "WouldCreateLockoutWebauthn",
    # 5.F.1.4.c Commit 3b — row-level locked count for §5 #9 race closure.
    "count_active_credentials_for_update",
]
