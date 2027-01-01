"""Auth request / response models (Phase 5.0)."""

from __future__ import annotations

# Phase 5.F.1.4.c Commit 3b — webauthn_policy is a HIGH-RISK security
# control (NOT a normal profile field). Allowed values mirror the
# migration-0021 CHECK constraint + ORM module so flipping the column
# value can be validated at the API boundary BEFORE the route handler
# runs. OWASP A05 (Security Misconfiguration): a single source of
# truth for the enum prevents drift across migration / ORM / API.
from app.db.webauthn_models import POLICY_VALUES as _WEBAUTHN_POLICY_VALUES
from pydantic import BaseModel, EmailStr, Field, field_validator


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=128)
    tenant_id: str | None = Field(default=None, max_length=128)
    # Optional — for multi-tenant deployments. When unset, lookup falls
    # back to the platform admin namespace then any tenant.


class LoginResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int  # access token lifetime in seconds
    role: str
    user_id: str
    username: str
    tenant_id: str
    must_change_password: bool = False


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=1, max_length=512)
    workspace_id: str | None = Field(default=None, min_length=1, max_length=128)


class RefreshResponse(BaseModel):
    access_token: str
    refresh_token: str  # rotated; previous is now revoked
    token_type: str = "bearer"
    expires_in: int
    inference_access_token: str | None = None
    inference_expires_in: int | None = None


class LogoutRequest(BaseModel):
    refresh_token: str = Field(min_length=1, max_length=512)


class DeactivateMeRequest(BaseModel):
    # Self-service account deactivation re-authenticates the caller with
    # their current password (OWASP A07 — sensitive, session-invalidating
    # action must not ride a possibly-hijacked access token alone). Length
    # bounds mirror LoginRequest.password so the field is validated at the
    # API edge before any handler logic runs.
    password: str = Field(min_length=1, max_length=128)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=12, max_length=128)


class MeResponse(BaseModel):
    user_id: str
    username: str
    email: str | None = None
    full_name: str | None = None
    role: str
    tenant_id: str
    must_change_password: bool
    mfa_enabled: bool
    last_login_at: str | None = None


# ---- admin user CRUD --------------------------------------------------


class AdminCreateUserRequest(BaseModel):
    tenant_id: str = Field(min_length=1, max_length=128)
    username: str = Field(min_length=1, max_length=128)
    email: EmailStr
    full_name: str | None = Field(default=None, max_length=256)
    role: str = Field(default="operator")
    temporary_password: str = Field(min_length=12, max_length=128)
    # Phase B.3.c.1 — optional fine-grained capabilities on top of role.
    # Validated at the service layer against
    # ``app.auth.permissions_catalog.PERMISSIONS``.
    permissions: list[str] = Field(default_factory=list, max_length=64)


class AdminUpdateUserRequest(BaseModel):
    """PATCH body for ``/v1/admin/users/{user_id}``.

    The fields fall in two buckets:

    * Routine profile fields (``full_name`` / ``role`` / ``active``):
      gated by ``require_tenant_admin_or_above()`` — unchanged from
      Phase 5.0.
    * ``webauthn_policy``: high-risk security control gated by
      ``require_super_admin()`` PLUS a fresh step-up grant for scope
      ``webauthn_policy_change`` AND (when target = ``webauthn_required``)
      the ≥2 active credential invariant validated under
      SELECT ... FOR UPDATE. See `app/admin/users_routes.py` for the
      enforcement path and ``docs/ops/WEBAUTHN_DEPLOYMENT_NOTES.md``
      for the operator workflow.

    OWASP mapping for the policy field:
      * A01 Broken Access Control — RBAC + step-up double-gate.
      * A07 Identification and Authentication Failures — locking the
        policy escalation behind WebAuthn-grade controls.
      * A05 Security Misconfiguration — enum validated at API edge.
      * A09 Security Logging/Monitoring Failures — every flip and
        every rejection is audit-logged with full payload.
    """

    full_name: str | None = Field(default=None, max_length=256)
    role: str | None = None
    active: bool | None = None
    # Phase 5.F.1.4.c Commit 3b — high-risk field; see class docstring.
    webauthn_policy: str | None = Field(default=None, max_length=32)
    # Phase B.3.c-3b-B — optional fine-grained capability list.
    # ``None`` (omitted) = leave existing permissions untouched.
    # ``[]`` = revoke everything the target user was granted.
    # Any value here is validated against the same catalog as create;
    # unknown entries raise UnknownPermissionError -> HTTP 400.
    permissions: list[str] | None = Field(default=None, max_length=64)

    @field_validator("webauthn_policy")
    @classmethod
    def _validate_webauthn_policy(cls, v: str | None) -> str | None:
        if v is None:
            return None  # field omitted → no change to current value
        if v not in _WEBAUTHN_POLICY_VALUES:
            raise ValueError(
                f"webauthn_policy must be one of " f"{sorted(_WEBAUTHN_POLICY_VALUES)!r}; got {v!r}"
            )
        return v


class AdminUserOut(BaseModel):
    user_id: str
    tenant_id: str
    username: str
    email: str | None
    full_name: str | None
    role: str
    # Phase B.3.c.1 — fine-grained capabilities granted on top of role.
    permissions: list[str] = Field(default_factory=list)
    active: bool
    locked: bool
    mfa_enabled: bool
    must_change_password: bool
    last_login_at: str | None
    created_at: str | None
