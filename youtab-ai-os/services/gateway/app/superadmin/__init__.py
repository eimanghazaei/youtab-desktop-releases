"""Owner-tier (super_admin) routes that live above the tenant plane.

Distinct from ``app.admin`` because the endpoints here are gated by
:func:`app.auth.dependencies.require_super_admin` — no tenant_admin
or operator can reach them, regardless of permissions. Kept in a
separate package to make the surface easy to audit.
"""
