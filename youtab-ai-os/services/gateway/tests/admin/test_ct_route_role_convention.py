"""The route prefix and the role guard must say the same thing.

See ``docs/architecture/API_ROUTE_ROLE_CONVENTION.md``. A prefix is a promise
about WHO may call: ``/v1/superadmin/`` is the Owner, ``/v1/admin/`` is staff. A
reader, an access review or a proxy rule must be able to tell them apart from the
path alone, without opening the handler.

A document alone would not survive: the counter-example that motivated the rule
(``/v1/admin/engines`` guarded by ``super_admin``) got there by accident and
nobody noticed for months. These tests make the next accident fail in CI.
"""

from __future__ import annotations

from app.admin import engines_routes
from fastapi.routing import APIRoute

#: The pre-existing exception, enumerated rather than pattern-matched.
#:
#: These routes are Owner-guarded under a staff prefix. They are shipped and the
#: Owner console calls them, so renaming a live surface to fix a naming problem
#: would trade an outage for a cosmetic gain. Listing them by name means the
#: debt is bounded: a NEW route cannot join this set by resembling it, only by
#: somebody adding a line here and explaining why.
GRANDFATHERED_OWNER_ROUTES_UNDER_ADMIN_PREFIX: frozenset[str] = frozenset(
    {
        "/v1/admin/engines",
        "/v1/admin/engines/{engine_id}/toggle",
        "/v1/admin/engines/{engine_id}/unbind",
        "/v1/admin/engines/{engine_id}/permanent-disable",
        "/v1/admin/engines/{engine_id}/introduction",
        "/v1/admin/engines/introduction/lint",
        "/v1/admin/engines/tier-constant-removal",
        "/v1/admin/engines/api-connector",
    }
)


def _routes():
    for router in (
        engines_routes.router,
        engines_routes.superadmin_engines_router,
        engines_routes.profiles_router,
        # The routing ladder decides which engine tier answers chat traffic —
        # the most consequential routing decision the platform makes — and it
        # was outside this convention check, so a future guard slip on those two
        # routes would have passed CI on the strength of the prefix alone.
        engines_routes.routing_router,
        # Owner mandate §7. The cognition policy sets the platform reasoning
        # default, so a staff-callable write here would let an employee change
        # what every request costs.
        engines_routes.cognition_router,
    ):
        for route in router.routes:
            if isinstance(route, APIRoute):
                yield route


def _guards(route: APIRoute) -> str:
    """The role a route demands, read from its resolved dependencies.

    ``require_role`` returns a closure, so the required role is only visible in
    the closure cell — reading the source string would be a different test that
    passes when the wiring is wrong.
    """
    roles = set()
    for dependency in route.dependant.dependencies:
        call = dependency.call
        for cell in getattr(call, "__closure__", None) or ():
            value = cell.cell_contents
            if isinstance(value, str):
                roles.add(value)
            elif isinstance(value, set | frozenset):
                roles.update(str(v) for v in value)
    return ",".join(sorted(roles))


def test_ct_every_superadmin_prefixed_route_demands_the_owner_role() -> None:
    """The direction that matters: an Owner path must never be staff-callable."""
    for route in _routes():
        if not route.path.startswith("/v1/superadmin/"):
            continue
        assert "super_admin" in _guards(route), (
            f"{route.path} is under /v1/superadmin/ but does not require the "
            "super_admin role — the prefix promises the Owner and the guard "
            "must agree"
        )


def test_ct_no_new_owner_route_hides_under_the_staff_prefix() -> None:
    """The other direction: a misleading path is a bug even when it is safe.

    An Owner-guarded route under ``/v1/admin/`` is not insecure — the guard is
    what decides — but it is how somebody eventually grants an employee a prefix
    they should not have. The existing offenders are grandfathered by name; a new
    one fails here.
    """
    offenders = [
        route.path
        for route in _routes()
        if route.path.startswith("/v1/admin/")
        and "super_admin" in _guards(route)
        and route.path not in GRANDFATHERED_OWNER_ROUTES_UNDER_ADMIN_PREFIX
    ]
    assert not offenders, (
        f"Owner-only routes under the staff prefix: {sorted(offenders)}. Mount "
        "them under /v1/superadmin/ instead — see "
        "docs/architecture/API_ROUTE_ROLE_CONVENTION.md"
    )


def test_ct_the_activation_and_binding_surface_is_owner_prefixed() -> None:
    """Named explicitly, because these are the routes that change production.

    Attesting a governance state admits an engine to production; rebinding
    points a product tier at a different model. Both are Owner decisions, and
    pinning their paths here means a refactor cannot quietly demote them.
    """
    paths = {route.path for route in _routes()}
    for expected in (
        "/v1/superadmin/engines/activation",
        "/v1/superadmin/engines/{engine_id}/activation",
        "/v1/superadmin/engines/{engine_id}/attest",
        "/v1/superadmin/engines/{engine_id}/revoke",
        "/v1/superadmin/profiles",
        "/v1/superadmin/profiles/{profile_id}/rebind",
        "/v1/superadmin/profiles/{profile_id}/state",
    ):
        assert expected in paths, f"{expected} is missing from the Owner surface"


def test_ct_grandfathered_list_does_not_grow_silently() -> None:
    """The exception list is debt, and debt that can grow is not bounded.

    If a grandfathered path disappears (renamed, removed, or finally moved under
    the Owner prefix) the entry should go with it. This fails on a stale entry so
    the list shrinks over time instead of becoming folklore.
    """
    paths = {route.path for route in _routes()}
    stale = sorted(GRANDFATHERED_OWNER_ROUTES_UNDER_ADMIN_PREFIX - paths)
    assert not stale, (
        f"these paths no longer exist and should be dropped from the "
        f"grandfathered list: {stale}"
    )
