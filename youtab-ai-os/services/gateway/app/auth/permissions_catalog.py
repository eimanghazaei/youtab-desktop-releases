"""Phase B.3.c.1 — catalogue of fine-grained admin permissions.

Every destructive admin route declares which permission it needs by
wiring the FastAPI dep ``require_permission(perm)`` (see
``app.auth.dependencies``). This module is the single source of truth
for the vocabulary — new endpoints must reuse an existing perm string
or add a new one here.

Design decisions
----------------

* **Namespaced strings.** Format is ``<resource>:<action>``. Resource
  is a coarse noun (users, orgs, billing, apikeys, safety); action is
  a verb (read, create, update, delete, suspend, unlock,
  reset_password, revoke_sessions, manage_sessions).
  Namespacing keeps the space explorable and avoids collisions when
  the same verb applies to two resources.
* **Deny by default.** A new user starts with ``permissions=[]`` (see
  migration 0039). Anything they can do beyond ``:read`` on their own
  profile must be granted explicitly by a super_admin.
* **super_admin bypass.** ``require_permission`` short-circuits for
  ``role='super_admin'``. Owners keep working even without a full
  permission grant on their row, and legacy rows created before this
  system landed do not need a data-fix.
* **Human labels.** Each permission has a short label used by the
  admin panel checkbox UI. Keep labels short (fit inside a 200px
  column) and neutral (no "Manage!" exclamation marks).
* **Templates.** Common permission bundles have named presets so a
  super_admin can pick "Read-only" instead of ticking 8 boxes. The
  bundle contents live here, not in the frontend, so the templates
  stay in sync between checkbox UI and any future CLI / API caller.

OWASP mapping
-------------

* A01 Broken Access Control — permissions enforce least-privilege
  above the coarser role gate.
* A05 Security Misconfiguration — the catalog is a whitelist; unknown
  perms raise ``UnknownPermissionError`` at grant time.
* A09 Security Logging and Monitoring Failures — grant/revoke flows
  emit audit rows with the permission list.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Permission constants
# ---------------------------------------------------------------------------

# Users
PERM_USERS_READ = "users:read"
PERM_USERS_CREATE = "users:create"
PERM_USERS_UPDATE = "users:update"
PERM_USERS_DELETE = "users:delete"
PERM_USERS_RESET_PASSWORD = "users:reset_password"  # noqa: S105 — permission name, not a credential
PERM_USERS_SUSPEND = "users:suspend"
PERM_USERS_UNLOCK = "users:unlock"
PERM_USERS_MANAGE_SESSIONS = "users:manage_sessions"

# Organizations / tenants
PERM_ORGS_READ = "orgs:read"
PERM_ORGS_CREATE = "orgs:create"

# Agent calls
PERM_AGENT_CALLS_EXECUTE = "agent_calls:execute"

# Billing / subscriptions / plans
PERM_BILLING_READ = "billing:read"
PERM_BILLING_MANAGE = "billing:manage"

# API keys
PERM_APIKEYS_READ = "apikeys:read"
PERM_APIKEYS_MANAGE = "apikeys:manage"

# Safety controls (per-tenant regulatory settings + IP allowlist)
PERM_SAFETY_READ = "safety:read"
PERM_SAFETY_MANAGE = "safety:manage"


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------


PERMISSIONS: frozenset[str] = frozenset(
    {
        PERM_USERS_READ,
        PERM_USERS_CREATE,
        PERM_USERS_UPDATE,
        PERM_USERS_DELETE,
        PERM_USERS_RESET_PASSWORD,
        PERM_USERS_SUSPEND,
        PERM_USERS_UNLOCK,
        PERM_USERS_MANAGE_SESSIONS,
        PERM_ORGS_READ,
        PERM_ORGS_CREATE,
        PERM_AGENT_CALLS_EXECUTE,
        PERM_BILLING_READ,
        PERM_BILLING_MANAGE,
        PERM_APIKEYS_READ,
        PERM_APIKEYS_MANAGE,
        PERM_SAFETY_READ,
        PERM_SAFETY_MANAGE,
    }
)


# Short, human-readable labels for each permission — used by the
# checkbox UI in the admin panel. Keep them scannable and free of
# marketing / emphasis.
PERMISSION_LABELS: dict[str, str] = {
    PERM_USERS_READ: "View users",
    PERM_USERS_CREATE: "Create new users / admins",
    PERM_USERS_UPDATE: "Edit user profile and role",
    PERM_USERS_DELETE: "Deactivate users",
    PERM_USERS_RESET_PASSWORD: "Set a new password for a user",
    PERM_USERS_SUSPEND: "Suspend a user account",
    PERM_USERS_UNLOCK: "Unlock a locked account",
    PERM_USERS_MANAGE_SESSIONS: "Force-logout a user from every device",
    PERM_ORGS_READ: "View organizations",
    PERM_ORGS_CREATE: "Create organizations",
    PERM_AGENT_CALLS_EXECUTE: "Execute agent calls",
    PERM_BILLING_READ: "View billing / plans / usage",
    PERM_BILLING_MANAGE: "Assign plans and modify subscriptions",
    PERM_APIKEYS_READ: "View API keys",
    PERM_APIKEYS_MANAGE: "Update scopes and revoke API keys",
    PERM_SAFETY_READ: "View safety controls / regulatory settings",
    PERM_SAFETY_MANAGE: "Edit safety controls and IP allowlist",
}


# ---------------------------------------------------------------------------
# Named templates (used by the Add Admin drawer preset dropdown)
# ---------------------------------------------------------------------------


TEMPLATE_FULL_ADMIN: frozenset[str] = PERMISSIONS
"""Every permission — matches an unrestricted admin, one step below
``super_admin`` (still can't cross tenants or manage IP allowlist by
role; but has every capability toggle set)."""

TEMPLATE_READ_ONLY: frozenset[str] = frozenset(
    {
        PERM_USERS_READ,
        PERM_ORGS_READ,
        PERM_BILLING_READ,
        PERM_APIKEYS_READ,
        PERM_SAFETY_READ,
    }
)
"""Observer role — can look at everything, mutate nothing."""

TEMPLATE_USER_MANAGER: frozenset[str] = frozenset(
    {
        PERM_USERS_READ,
        PERM_USERS_CREATE,
        PERM_USERS_UPDATE,
        PERM_USERS_DELETE,
        PERM_USERS_RESET_PASSWORD,
        PERM_USERS_SUSPEND,
        PERM_USERS_UNLOCK,
        PERM_USERS_MANAGE_SESSIONS,
    }
)
"""Full user CRUD; no billing / safety / API key access."""


TEMPLATES: dict[str, frozenset[str]] = {
    "full_admin": TEMPLATE_FULL_ADMIN,
    "read_only": TEMPLATE_READ_ONLY,
    "user_manager": TEMPLATE_USER_MANAGER,
}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class UnknownPermissionError(ValueError):
    """Raised when a caller supplies a permission string that is not in
    :data:`PERMISSIONS`. Signals a client bug (or a stale UI) — the
    admin service layer converts this into a 400 with the specific
    unknown strings, so the frontend can render an inline error."""

    def __init__(self, unknown: list[str]) -> None:
        self.unknown = sorted(set(unknown))
        super().__init__(f"Unknown permission(s): {', '.join(self.unknown)}")


def validate_permissions(perms: list[str] | None) -> list[str]:
    """Normalise and validate a list of permission strings.

    * ``None`` -> ``[]`` (deny-by-default).
    * Empty list -> ``[]``.
    * Duplicates removed, ordering preserved to keep audit rows stable.
    * Any string not in :data:`PERMISSIONS` raises
      :class:`UnknownPermissionError`.
    """
    if not perms:
        return []
    seen: set[str] = set()
    normalised: list[str] = []
    unknown: list[str] = []
    for p in perms:
        if p in seen:
            continue
        seen.add(p)
        if p not in PERMISSIONS:
            unknown.append(p)
            continue
        normalised.append(p)
    if unknown:
        raise UnknownPermissionError(unknown)
    return normalised


__all__ = [
    # Constants
    "PERM_USERS_READ",
    "PERM_USERS_CREATE",
    "PERM_USERS_UPDATE",
    "PERM_USERS_DELETE",
    "PERM_USERS_RESET_PASSWORD",
    "PERM_USERS_SUSPEND",
    "PERM_USERS_UNLOCK",
    "PERM_USERS_MANAGE_SESSIONS",
    "PERM_ORGS_READ",
    "PERM_ORGS_CREATE",
    "PERM_AGENT_CALLS_EXECUTE",
    "PERM_BILLING_READ",
    "PERM_BILLING_MANAGE",
    "PERM_APIKEYS_READ",
    "PERM_APIKEYS_MANAGE",
    "PERM_SAFETY_READ",
    "PERM_SAFETY_MANAGE",
    # Sets / dicts
    "PERMISSIONS",
    "PERMISSION_LABELS",
    "TEMPLATES",
    "TEMPLATE_FULL_ADMIN",
    "TEMPLATE_READ_ONLY",
    "TEMPLATE_USER_MANAGER",
    # Exceptions + helpers
    "UnknownPermissionError",
    "validate_permissions",
]
