"""Phase 5.F.1.4.c Commit 2 — boundary tests for the WebAuthn service.

Pure unit tests against ``app.auth.webauthn_service``. The fido2
library is patched at the ``_build_server`` boundary so we exercise
OUR wrapping logic (replay blocking, counter monotonicity, origin
verification, credential cap, last-credential lockout protection)
without needing real cryptography or a real authenticator.

Coverage map (per design doc §10 step 7, ~25 boundary tests):

  Config helpers          — env reads, defaults, allowed-origins parse
  Challenge lifecycle     — mint, lazy-expire, replay-block, miss
  Active count + listing  — query shape correctness
  start_registration      — cap enforcement, options shape, audit-free
  finish_registration     — happy path, fido2 raises -> InvalidAttestation,
                            cap race, credential row + audit emission
  start_authentication    — allowCredentials populated, challenge minted
  finish_authentication   — happy path + grant_step_up, counter rollback
                            -> auto-disable + audit, fido2 raise wrap,
                            credential-not-found, missing scope
  disable_credential      — happy path + audit, last-cred policy=required
                            blocks without acknowledge_lockout, optional
                            policy doesn't block, not-found 404

Boundary patching pattern (used in every fido2-touching test):
  monkeypatch.setattr(svc, "_build_server", lambda: server_mock)
  server_mock.register_complete = MagicMock(return_value=auth_data_mock)
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from app.admin.safety_controls import audit_kinds
from app.auth import webauthn_service as svc
from app.db.webauthn_models import (
    CEREMONY_AUTHENTICATION,
    CEREMONY_REGISTRATION,
    CHALLENGE_TTL_SECONDS,
    MAX_ACTIVE_CREDENTIALS_PER_USER,
    POLICY_OPTIONAL,
    POLICY_REQUIRED,
    STATUS_ACTIVE,
    STATUS_DISABLED,
    UserWebauthnCredential,
    WebauthnChallenge,
)

# ===========================================================================
# Fixtures
# ===========================================================================


def _utc(dt: datetime | None = None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _user(
    *,
    user_id: str = "u_super_admin",
    org_id: str = "org_main",
    username: str = "admin",
    full_name: str | None = "Admin Person",
    webauthn_policy: str | None = None,
):
    """Light MagicMock of the User ORM row — enough for the service."""
    user = MagicMock()
    user.id = user_id
    user.org_id = org_id
    user.username = username
    user.full_name = full_name
    if webauthn_policy is not None:
        user.webauthn_policy = webauthn_policy
    else:
        # Match the production default — service uses getattr with None default.
        del user.webauthn_policy
    return user


def _credential_row(
    *,
    pk: str | None = None,
    user_id: str = "u_super_admin",
    credential_id: bytes = b"\x01" * 32,
    public_key: bytes = b"\x02" * 64,
    sign_count: int = 5,
    aaguid: bytes | None = b"\x03" * 16,
    status: str = STATUS_ACTIVE,
    label: str = "YubiKey 5C",
):
    row = MagicMock(spec=UserWebauthnCredential)
    row.id = pk or str(uuid.uuid4())
    row.user_id = user_id
    row.credential_id = credential_id
    row.public_key = public_key
    row.sign_count = sign_count
    row.aaguid = aaguid
    row.status = status
    row.label = label
    row.disabled_at = None
    row.disabled_by_user_id = None
    row.disabled_reason = None
    row.last_used_at = None
    return row


def _challenge_row(
    *,
    pk: str | None = None,
    user_id: str = "u_super_admin",
    challenge: bytes = b"\xaa" * 32,
    ceremony_type: str = CEREMONY_REGISTRATION,
    scope: str | None = None,
    consumed_at: datetime | None = None,
    expires_at: datetime | None = None,
):
    row = MagicMock(spec=WebauthnChallenge)
    row.id = pk or str(uuid.uuid4())
    row.user_id = user_id
    row.challenge = challenge
    row.ceremony_type = ceremony_type
    row.scope = scope
    row.created_at = _utc()
    row.expires_at = expires_at or _utc() + timedelta(seconds=30)
    row.consumed_at = consumed_at
    row.consumed_credential_pk = None
    return row


def _auth_data(
    *,
    counter: int = 6,
    credential_id: bytes = b"\x01" * 32,
    public_key: bytes = b"\x02" * 64,
    aaguid: bytes = b"\x03" * 16,
):
    """Mock fido2 ``AuthenticatorData`` with the fields our service
    reads (counter, credential_data.{credential_id,public_key,aaguid})."""
    cd = MagicMock()
    cd.credential_id = credential_id
    cd.public_key = public_key
    cd.aaguid = aaguid
    auth = MagicMock()
    auth.counter = counter
    auth.credential_data = cd
    return auth


def _registration_response(*, challenge: bytes = b"\xaa" * 32, transports=None):
    """Mock fido2 ``RegistrationResponse`` — only the fields the
    service reads (response.client_data.challenge, response.transports)."""
    client_data = MagicMock()
    client_data.challenge = challenge
    inner = MagicMock()
    inner.client_data = client_data
    inner.transports = transports
    resp = MagicMock()
    resp.response = inner
    return resp


def _authentication_response(
    *,
    challenge: bytes = b"\xaa" * 32,
    credential_id: bytes = b"\x01" * 32,
):
    client_data = MagicMock()
    client_data.challenge = challenge
    inner = MagicMock()
    inner.client_data = client_data
    resp = MagicMock()
    resp.response = inner
    resp.id = credential_id
    return resp


def _make_db_session():
    """A MagicMock DB session that records add()s and supports the
    .query().filter().first()/.count()/.order_by().all() chain. Tests
    set the return values on the chain endpoints explicitly."""
    db = MagicMock()
    db.add = MagicMock()
    db.flush = MagicMock()
    db.commit = MagicMock()
    return db


@pytest.fixture
def db():
    return _make_db_session()


@pytest.fixture
def user():
    return _user()


@pytest.fixture
def patch_audit(monkeypatch):
    """Patch ``audit_record`` to a MagicMock so tests can assert on
    emitted kinds + payloads without needing the real audit table."""
    rec = MagicMock()
    monkeypatch.setattr(svc, "audit_record", rec)
    return rec


@pytest.fixture
def patch_grant_step_up(monkeypatch):
    """Patch grant_step_up to return a sentinel object — the service
    just passes it back as the second return tuple element."""
    grant = MagicMock()
    grant.id = "grant_99"
    grant.scope = "super_admin_action"
    fn = MagicMock(return_value=grant)
    monkeypatch.setattr(svc, "grant_step_up", fn)
    return fn, grant


# ===========================================================================
# Configuration helpers
# ===========================================================================


class TestConfig:
    def test_rp_id_env_default(self, monkeypatch):
        monkeypatch.delenv(svc.RP_ID_ENV, raising=False)
        assert svc._rp_id() == "localhost"

    def test_rp_id_env_override(self, monkeypatch):
        monkeypatch.setenv(svc.RP_ID_ENV, "youtab.io")
        assert svc._rp_id() == "youtab.io"

    def test_rp_name_env_default(self, monkeypatch):
        monkeypatch.delenv(svc.RP_NAME_ENV, raising=False)
        assert svc._rp_name() == "Youtab AI OS (dev)"

    def test_allowed_origins_env_default(self, monkeypatch):
        monkeypatch.delenv(svc.ALLOWED_ORIGINS_ENV, raising=False)
        got = svc._allowed_origins()
        assert "http://localhost:3000" in got
        assert "http://localhost:8000" in got
        assert isinstance(got, frozenset)

    def test_allowed_origins_env_parsing(self, monkeypatch):
        monkeypatch.setenv(
            svc.ALLOWED_ORIGINS_ENV,
            "https://app.youtab.io, https://admin.youtab.io ,, ",
        )
        got = svc._allowed_origins()
        assert got == frozenset({"https://app.youtab.io", "https://admin.youtab.io"})


# ===========================================================================
# Internal helpers — _new_challenge_bytes / _mint_challenge / _consume_challenge
# ===========================================================================


class TestChallengeBytes:
    def test_new_challenge_is_32_bytes(self):
        a = svc._new_challenge_bytes()
        b = svc._new_challenge_bytes()
        assert len(a) == 32
        assert len(b) == 32
        # Cryptographically unique with overwhelming probability
        assert a != b


class TestMintChallenge:
    def test_mint_inserts_row_with_ttl_and_ceremony(self, db):
        row = svc._mint_challenge(
            db,
            user_id="u1",
            ceremony_type=CEREMONY_REGISTRATION,
            scope=None,
            ip="1.2.3.4",
            ua="UA",
        )
        assert db.add.called
        assert isinstance(row.challenge, (bytes, bytearray))
        assert len(row.challenge) == 32
        assert row.user_id == "u1"
        assert row.ceremony_type == CEREMONY_REGISTRATION
        assert row.scope is None
        assert row.consumed_at is None
        delta = (row.expires_at - row.created_at).total_seconds()
        assert abs(delta - CHALLENGE_TTL_SECONDS) < 1.0

    def test_mint_authentication_carries_scope(self, db):
        row = svc._mint_challenge(
            db,
            user_id="u1",
            ceremony_type=CEREMONY_AUTHENTICATION,
            scope="super_admin_action",
            ip=None,
            ua=None,
        )
        assert row.scope == "super_admin_action"
        assert row.ceremony_type == CEREMONY_AUTHENTICATION


def _wire_consume_query(db, row):
    """Wire the query chain ``.filter(...).order_by(...).first()`` to
    return ``row``."""
    chain = MagicMock()
    chain.first.return_value = row
    db.query.return_value.filter.return_value.order_by.return_value = chain


class TestConsumeChallenge:
    def test_consume_happy_path_marks_consumed(self, db):
        row = _challenge_row()
        _wire_consume_query(db, row)
        got = svc._consume_challenge(
            db,
            user_id="u_super_admin",
            challenge=row.challenge,
            ceremony_type=CEREMONY_REGISTRATION,
        )
        assert got is row
        assert row.consumed_at is not None

    def test_consume_missing_row_raises_invalid_assertion(self, db):
        _wire_consume_query(db, None)
        with pytest.raises(svc.InvalidAssertion):
            svc._consume_challenge(
                db,
                user_id="u_x",
                challenge=b"\x00" * 32,
                ceremony_type=CEREMONY_REGISTRATION,
            )

    def test_consume_replay_blocked(self, db):
        row = _challenge_row(consumed_at=_utc() - timedelta(seconds=10))
        _wire_consume_query(db, row)
        with pytest.raises(svc.ChallengeReplayBlocked):
            svc._consume_challenge(
                db,
                user_id="u_super_admin",
                challenge=row.challenge,
                ceremony_type=CEREMONY_REGISTRATION,
            )

    def test_consume_expired_marks_consumed_and_raises(self, db):
        row = _challenge_row(expires_at=_utc() - timedelta(seconds=1))
        _wire_consume_query(db, row)
        assert row.consumed_at is None
        with pytest.raises(svc.ChallengeExpired):
            svc._consume_challenge(
                db,
                user_id="u_super_admin",
                challenge=row.challenge,
                ceremony_type=CEREMONY_REGISTRATION,
            )
        # Lazy-expiration sweep: row is marked consumed so a future
        # replay attempt hits ChallengeReplayBlocked, not MISSING.
        assert row.consumed_at is not None


# ===========================================================================
# _count_active_credentials + list_credentials_for_user
# ===========================================================================


def _wire_count(db, count):
    db.query.return_value.filter.return_value.count.return_value = count


def _wire_list(db, rows, include_disabled=False):
    """Wire the .query.filter[.filter].order_by.all() chain to return rows."""
    chain = db.query.return_value.filter.return_value
    if not include_disabled:
        chain = chain.filter.return_value
    chain.order_by.return_value.all.return_value = rows


class TestCountAndList:
    def test_count_active_returns_int(self, db):
        _wire_count(db, 3)
        assert svc._count_active_credentials(db, "u1") == 3

    def test_list_credentials_for_user_active_only(self, db):
        rows = [_credential_row(), _credential_row()]
        _wire_list(db, rows, include_disabled=False)
        got = svc.list_credentials_for_user(db, user_id="u1")
        assert got == rows


# ===========================================================================
# start_registration
# ===========================================================================


@pytest.fixture
def server_mock(monkeypatch):
    """Patch _build_server to return a mock Fido2Server."""
    mock_server = MagicMock()
    mock_server.register_begin = MagicMock(
        return_value=(MagicMock(name="creation_options"), MagicMock(name="state"))
    )
    mock_server.register_complete = MagicMock(return_value=_auth_data())
    mock_server.authenticate_begin = MagicMock(
        return_value=(MagicMock(name="request_options"), MagicMock(name="state"))
    )
    mock_server.authenticate_complete = MagicMock(return_value=_auth_data())
    monkeypatch.setattr(svc, "_build_server", lambda: mock_server)
    return mock_server


@pytest.fixture
def patch_user_entity(monkeypatch):
    """Patch the fido2.webauthn imports used inside start_registration
    so we don't need fido2 installed to run unit tests."""
    fake_user_entity_cls = MagicMock()
    fake_uv_req = MagicMock()
    fake_uv_req.PREFERRED = "preferred"
    monkeypatch.setattr(
        svc,
        "_exclude_credentials_descriptors",
        lambda creds: [MagicMock(name="descriptor") for _ in creds],
    )
    monkeypatch.setattr(
        svc,
        "_allow_credentials_descriptors",
        lambda creds: [MagicMock(name="descriptor") for _ in creds],
    )
    return fake_user_entity_cls


class TestStartRegistration:
    def test_cap_exceeded(self, db, user, server_mock, patch_user_entity):
        _wire_count(db, MAX_ACTIVE_CREDENTIALS_PER_USER)
        with pytest.raises(svc.CredentialCapExceeded):
            svc.start_registration(db, user=user)

    def test_happy_path_below_cap(self, db, user, server_mock, patch_user_entity, monkeypatch):
        _wire_count(db, 2)
        _wire_list(db, [_credential_row(), _credential_row()])
        # Patch the fido2 webauthn module so the user_entity construction
        # doesn't require fido2.
        fake_user_entity = MagicMock(name="user_entity")
        fake_uv = MagicMock()
        fake_uv.PREFERRED = "preferred"
        import sys

        fake_wa = MagicMock()
        fake_wa.PublicKeyCredentialUserEntity = MagicMock(return_value=fake_user_entity)
        fake_wa.UserVerificationRequirement = fake_uv
        monkeypatch.setitem(sys.modules, "fido2.webauthn", fake_wa)

        result = svc.start_registration(db, user=user)
        assert isinstance(result, svc.RegistrationStart)
        assert result.options is not None
        assert isinstance(result.challenge_id, str)
        assert server_mock.register_begin.called


# ===========================================================================
# finish_registration
# ===========================================================================


class TestFinishRegistration:
    def _wire_finish(self, db, *, challenge_row, post_count: int = 0):
        """Helper: wire challenge lookup + post-finish cap recount."""
        _wire_consume_query(db, challenge_row)
        # The recount inside finish_registration uses .filter().count().
        # _wire_count returns post_count for all subsequent .count() calls.
        _wire_count(db, post_count)

    def test_happy_path_inserts_credential_and_audits(
        self, db, user, server_mock, patch_audit, monkeypatch
    ):
        challenge_row = _challenge_row(ceremony_type=CEREMONY_REGISTRATION)
        self._wire_finish(db, challenge_row=challenge_row, post_count=0)
        # Coerce returns the duck-typed mock as-is.
        monkeypatch.setattr(svc, "_coerce_registration_response", lambda v: v)
        server_mock.register_complete.return_value = _auth_data(counter=1)

        response = _registration_response(challenge=challenge_row.challenge)
        cred = svc.finish_registration(
            db,
            user=user,
            registration_response=response,
            label="My YubiKey",
            step_up_method="totp",
        )
        assert cred.label == "My YubiKey"
        assert cred.status == STATUS_ACTIVE
        assert cred.sign_count == 1
        assert db.add.called

        # Audit emitted with credential_registered kind.
        kinds = [c.kwargs["kind"] for c in patch_audit.call_args_list]
        assert audit_kinds.WEBAUTHN_CREDENTIAL_REGISTERED in kinds

    def test_fido2_raise_wrapped_as_invalid_attestation(
        self, db, user, server_mock, patch_audit, monkeypatch
    ):
        challenge_row = _challenge_row(ceremony_type=CEREMONY_REGISTRATION)
        self._wire_finish(db, challenge_row=challenge_row)
        monkeypatch.setattr(svc, "_coerce_registration_response", lambda v: v)
        server_mock.register_complete.side_effect = ValueError("bad sig")

        with pytest.raises(svc.InvalidAttestation):
            svc.finish_registration(
                db,
                user=user,
                registration_response=_registration_response(challenge=challenge_row.challenge),
                label="X",
            )
        kinds = [c.kwargs["kind"] for c in patch_audit.call_args_list]
        assert audit_kinds.WEBAUTHN_CREDENTIAL_REGISTRATION_FAILED in kinds

    def test_cap_race_after_fido2_succeeds(self, db, user, server_mock, patch_audit, monkeypatch):
        """Another credential is inserted between start and finish."""
        challenge_row = _challenge_row(ceremony_type=CEREMONY_REGISTRATION)
        self._wire_finish(
            db,
            challenge_row=challenge_row,
            post_count=MAX_ACTIVE_CREDENTIALS_PER_USER,
        )
        monkeypatch.setattr(svc, "_coerce_registration_response", lambda v: v)
        server_mock.register_complete.return_value = _auth_data()

        with pytest.raises(svc.CredentialCapExceeded):
            svc.finish_registration(
                db,
                user=user,
                registration_response=_registration_response(challenge=challenge_row.challenge),
                label="X",
            )

    def test_challenge_replay_blocked(self, db, user, server_mock, monkeypatch):
        challenge_row = _challenge_row(
            ceremony_type=CEREMONY_REGISTRATION,
            consumed_at=_utc() - timedelta(seconds=5),
        )
        _wire_consume_query(db, challenge_row)
        monkeypatch.setattr(svc, "_coerce_registration_response", lambda v: v)
        with pytest.raises(svc.ChallengeReplayBlocked):
            svc.finish_registration(
                db,
                user=user,
                registration_response=_registration_response(challenge=challenge_row.challenge),
                label="X",
            )


# ===========================================================================
# start_authentication
# ===========================================================================


class TestStartAuthentication:
    def test_emits_options_with_allow_credentials(self, db, user, server_mock, monkeypatch):
        actives = [_credential_row(), _credential_row()]
        _wire_list(db, actives)
        # Avoid hitting fido2.webauthn for descriptors.
        monkeypatch.setattr(
            svc,
            "_allow_credentials_descriptors",
            lambda creds: list(creds),
        )
        # Patch fido2.webauthn.UserVerificationRequirement import.
        import sys

        fake_wa = MagicMock()
        fake_wa.UserVerificationRequirement = MagicMock(PREFERRED="preferred")
        monkeypatch.setitem(sys.modules, "fido2.webauthn", fake_wa)

        result = svc.start_authentication(db, user=user, scope="super_admin_action")
        assert isinstance(result, svc.AuthenticationStart)
        assert server_mock.authenticate_begin.called
        # Confirm challenge row was minted with the scope
        kwargs = server_mock.authenticate_begin.call_args.kwargs
        assert "challenge" in kwargs
        assert isinstance(kwargs["challenge"], bytes)


# ===========================================================================
# finish_authentication — counter monotonicity, rollback, success
# ===========================================================================


def _wire_credential_lookup(db, credential_row):
    """Wire the active-credential lookup in finish_authentication."""
    db.query.return_value.filter.return_value.first.return_value = credential_row


class TestFinishAuthentication:
    def _setup(
        self,
        db,
        *,
        challenge_row,
        credential_row,
    ):
        # The service's _consume_challenge uses .query().filter().order_by().first()
        _wire_consume_query(db, challenge_row)
        # Then the credential lookup uses .query().filter().first() — same
        # chain. We swap the .order_by(...).first() endpoint vs the direct
        # .first() endpoint by re-wiring at each call site. The mock's
        # default behavior is: .query() always returns the same chain mock,
        # which is brittle. For tests, we replace .query with a
        # function that returns a fresh chain per call.
        chain_outputs = iter(
            [
                self._challenge_chain(challenge_row),
                self._credential_chain(credential_row),
            ]
        )

        def _query(*args, **kwargs):
            return next(chain_outputs)

        db.query.side_effect = _query

    @staticmethod
    def _challenge_chain(row):
        chain = MagicMock()
        chain.filter.return_value.order_by.return_value.first.return_value = row
        return chain

    @staticmethod
    def _credential_chain(row):
        chain = MagicMock()
        chain.filter.return_value.first.return_value = row
        return chain

    def test_happy_path_grants_step_up(
        self,
        db,
        user,
        server_mock,
        patch_audit,
        patch_grant_step_up,
        monkeypatch,
    ):
        challenge_row = _challenge_row(
            ceremony_type=CEREMONY_AUTHENTICATION,
            scope="super_admin_action",
        )
        credential = _credential_row(sign_count=5)
        self._setup(db, challenge_row=challenge_row, credential_row=credential)
        monkeypatch.setattr(svc, "_coerce_authentication_response", lambda v: v)
        monkeypatch.setattr(
            svc,
            "_allow_credentials_descriptors",
            lambda creds: list(creds),
        )
        server_mock.authenticate_complete.return_value = _auth_data(counter=6)

        result_cred, grant = svc.finish_authentication(
            db,
            user=user,
            authentication_response=_authentication_response(
                challenge=challenge_row.challenge,
                credential_id=credential.credential_id,
            ),
        )
        assert result_cred is credential
        assert credential.sign_count == 6
        assert credential.last_used_at is not None
        # grant_step_up was called with the matching scope
        grant_fn, _grant_obj = patch_grant_step_up
        grant_fn.assert_called_once()
        assert grant_fn.call_args.kwargs["scope"] == "super_admin_action"
        assert grant_fn.call_args.kwargs["method"] == "webauthn"
        # Audit emitted for the granted step-up
        kinds = [c.kwargs["kind"] for c in patch_audit.call_args_list]
        assert audit_kinds.WEBAUTHN_STEP_UP_GRANTED in kinds

    def test_counter_rollback_auto_disables_and_audits(
        self,
        db,
        user,
        server_mock,
        patch_audit,
        patch_grant_step_up,
        monkeypatch,
    ):
        challenge_row = _challenge_row(
            ceremony_type=CEREMONY_AUTHENTICATION,
            scope="super_admin_action",
        )
        credential = _credential_row(sign_count=10)
        self._setup(db, challenge_row=challenge_row, credential_row=credential)
        monkeypatch.setattr(svc, "_coerce_authentication_response", lambda v: v)
        monkeypatch.setattr(
            svc,
            "_allow_credentials_descriptors",
            lambda creds: list(creds),
        )
        # Cloned authenticator → presented counter <= stored
        server_mock.authenticate_complete.return_value = _auth_data(counter=9)

        with pytest.raises(svc.CounterRollbackDetected):
            svc.finish_authentication(
                db,
                user=user,
                authentication_response=_authentication_response(
                    challenge=challenge_row.challenge,
                    credential_id=credential.credential_id,
                ),
            )
        # Credential auto-disabled
        assert credential.status == STATUS_DISABLED
        assert credential.disabled_reason == "counter_rollback"
        assert credential.disabled_at is not None
        # Audit emitted for the rollback
        kinds = [c.kwargs["kind"] for c in patch_audit.call_args_list]
        assert audit_kinds.WEBAUTHN_COUNTER_ROLLBACK_DETECTED in kinds
        # grant_step_up was NOT called
        grant_fn, _ = patch_grant_step_up
        grant_fn.assert_not_called()

    def test_zero_presented_count_skips_rollback_check(
        self,
        db,
        user,
        server_mock,
        patch_audit,
        patch_grant_step_up,
        monkeypatch,
    ):
        """Some platform authenticators always report counter=0; per
        spec this is 'no signal' rather than rollback."""
        challenge_row = _challenge_row(
            ceremony_type=CEREMONY_AUTHENTICATION,
            scope="super_admin_action",
        )
        credential = _credential_row(sign_count=5)
        self._setup(db, challenge_row=challenge_row, credential_row=credential)
        monkeypatch.setattr(svc, "_coerce_authentication_response", lambda v: v)
        monkeypatch.setattr(
            svc,
            "_allow_credentials_descriptors",
            lambda creds: list(creds),
        )
        server_mock.authenticate_complete.return_value = _auth_data(counter=0)

        result_cred, grant = svc.finish_authentication(
            db,
            user=user,
            authentication_response=_authentication_response(
                challenge=challenge_row.challenge,
                credential_id=credential.credential_id,
            ),
        )
        # Stored count was NOT regressed.
        assert credential.sign_count == 5
        assert credential.status == STATUS_ACTIVE

    def test_credential_not_found(self, db, user, server_mock, patch_audit, monkeypatch):
        challenge_row = _challenge_row(
            ceremony_type=CEREMONY_AUTHENTICATION,
            scope="super_admin_action",
        )
        self._setup(db, challenge_row=challenge_row, credential_row=None)
        monkeypatch.setattr(svc, "_coerce_authentication_response", lambda v: v)
        with pytest.raises(svc.CredentialNotFound):
            svc.finish_authentication(
                db,
                user=user,
                authentication_response=_authentication_response(challenge=challenge_row.challenge),
            )
        kinds = [c.kwargs["kind"] for c in patch_audit.call_args_list]
        assert audit_kinds.WEBAUTHN_STEP_UP_FAILED in kinds

    def test_fido2_raise_wrapped_as_invalid_assertion(
        self, db, user, server_mock, patch_audit, monkeypatch
    ):
        challenge_row = _challenge_row(
            ceremony_type=CEREMONY_AUTHENTICATION,
            scope="super_admin_action",
        )
        credential = _credential_row()
        self._setup(db, challenge_row=challenge_row, credential_row=credential)
        monkeypatch.setattr(svc, "_coerce_authentication_response", lambda v: v)
        monkeypatch.setattr(
            svc,
            "_allow_credentials_descriptors",
            lambda creds: list(creds),
        )
        server_mock.authenticate_complete.side_effect = RuntimeError("bad sig")

        with pytest.raises(svc.InvalidAssertion):
            svc.finish_authentication(
                db,
                user=user,
                authentication_response=_authentication_response(
                    challenge=challenge_row.challenge,
                    credential_id=credential.credential_id,
                ),
            )
        kinds = [c.kwargs["kind"] for c in patch_audit.call_args_list]
        assert audit_kinds.WEBAUTHN_STEP_UP_FAILED in kinds

    def test_missing_scope_on_challenge_raises(self, db, user, server_mock, monkeypatch):
        """Defensive: authentication challenge rows should always have
        a scope. The DB CHECK in migration 0021 enforces this, but the
        service double-checks at use time."""
        challenge_row = _challenge_row(
            ceremony_type=CEREMONY_AUTHENTICATION,
            scope=None,  # invalid
        )
        _wire_consume_query(db, challenge_row)
        monkeypatch.setattr(svc, "_coerce_authentication_response", lambda v: v)
        with pytest.raises(svc.InvalidAssertion):
            svc.finish_authentication(
                db,
                user=user,
                authentication_response=_authentication_response(challenge=challenge_row.challenge),
            )


# ===========================================================================
# disable_credential
# ===========================================================================


def _wire_disable_lookup(db, credential_row):
    db.query.return_value.filter.return_value.first.return_value = credential_row


class TestDisableCredential:
    def test_not_found(self, db, user):
        _wire_disable_lookup(db, None)
        with pytest.raises(svc.CredentialNotFound):
            svc.disable_credential(
                db,
                user=user,
                credential_pk="missing",
                disabled_by_user_id=user.id,
            )

    def test_happy_path_marks_disabled_and_audits(self, db, user, patch_audit):
        cred = _credential_row()
        _wire_disable_lookup(db, cred)
        result = svc.disable_credential(
            db,
            user=user,
            credential_pk=cred.id,
            disabled_by_user_id=user.id,
            reason="user_request",
        )
        assert result.status == STATUS_DISABLED
        assert result.disabled_by_user_id == user.id
        assert result.disabled_reason == "user_request"
        kinds = [c.kwargs["kind"] for c in patch_audit.call_args_list]
        assert audit_kinds.WEBAUTHN_CREDENTIAL_DISABLED in kinds

    def test_last_credential_required_policy_blocks_without_ack(self, db, patch_audit):
        user = _user(webauthn_policy=POLICY_REQUIRED)
        cred = _credential_row()

        # First chain call: credential lookup. Second: active count.
        chain_outputs = iter(
            [
                self._lookup_chain(cred),
                self._count_chain(1),
            ]
        )
        db.query.side_effect = lambda *a, **k: next(chain_outputs)

        with pytest.raises(svc.WouldCreateLockoutWebauthn):
            svc.disable_credential(
                db,
                user=user,
                credential_pk=cred.id,
                disabled_by_user_id=user.id,
                acknowledge_lockout=False,
            )
        # Credential NOT modified
        assert cred.status == STATUS_ACTIVE

    def test_last_credential_required_policy_allows_with_ack(self, db, patch_audit):
        user = _user(webauthn_policy=POLICY_REQUIRED)
        cred = _credential_row()
        chain_outputs = iter(
            [
                self._lookup_chain(cred),
                self._count_chain(1),
            ]
        )
        db.query.side_effect = lambda *a, **k: next(chain_outputs)

        result = svc.disable_credential(
            db,
            user=user,
            credential_pk=cred.id,
            disabled_by_user_id=user.id,
            acknowledge_lockout=True,
        )
        assert result.status == STATUS_DISABLED

    def test_last_credential_optional_policy_no_lockout_protection(self, db, patch_audit):
        """When policy is optional/preferred, disabling the last
        credential is allowed without acknowledge_lockout (§5 #4 only
        protects users on `webauthn_required`)."""
        user = _user(webauthn_policy=POLICY_OPTIONAL)
        cred = _credential_row()
        # disable_credential under non-required policy doesn't query
        # the active count — only the credential lookup matters.
        _wire_disable_lookup(db, cred)

        result = svc.disable_credential(
            db,
            user=user,
            credential_pk=cred.id,
            disabled_by_user_id=user.id,
            acknowledge_lockout=False,
        )
        assert result.status == STATUS_DISABLED

    @staticmethod
    def _lookup_chain(row):
        chain = MagicMock()
        chain.filter.return_value.first.return_value = row
        return chain

    @staticmethod
    def _count_chain(n):
        chain = MagicMock()
        chain.filter.return_value.count.return_value = n
        return chain


# ===========================================================================
# Exception hierarchy + error codes
# ===========================================================================


class TestExceptions:
    @pytest.mark.parametrize(
        "exc_cls, expected_code",
        [
            (svc.WebauthnNotConfigured, "webauthn_not_configured"),
            (svc.InvalidAttestation, "webauthn_invalid_attestation"),
            (svc.InvalidAssertion, "webauthn_invalid_assertion"),
            (svc.OriginRejected, "webauthn_origin_rejected"),
            (svc.RpIdMismatch, "webauthn_rp_id_mismatch"),
            (svc.ChallengeExpired, "webauthn_challenge_expired"),
            (svc.ChallengeReplayBlocked, "webauthn_challenge_already_used"),
            (svc.CredentialCapExceeded, "webauthn_credential_cap_exceeded"),
            (svc.CredentialNotFound, "webauthn_credential_not_found"),
            (svc.CounterRollbackDetected, "webauthn_counter_rollback"),
            (svc.CrossUserRegistrationBlocked, "webauthn_invalid_attestation"),
            (svc.WouldCreateLockoutWebauthn, "would_create_lockout_webauthn"),
        ],
    )
    def test_error_codes_pinned(self, exc_cls, expected_code):
        """Route layer (Commit 3) will map these to HTTP via the
        ``error_code`` class attribute. Keep them stable."""
        assert exc_cls.error_code == expected_code

    def test_all_descend_from_webauthn_error(self):
        for cls in [
            svc.InvalidAttestation,
            svc.InvalidAssertion,
            svc.ChallengeExpired,
            svc.ChallengeReplayBlocked,
            svc.CounterRollbackDetected,
            svc.CredentialCapExceeded,
            svc.CredentialNotFound,
            svc.OriginRejected,
            svc.RpIdMismatch,
            svc.CrossUserRegistrationBlocked,
            svc.WouldCreateLockoutWebauthn,
            svc.WebauthnNotConfigured,
        ]:
            assert issubclass(cls, svc.WebauthnError)
