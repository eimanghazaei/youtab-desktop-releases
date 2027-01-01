"""No route under ``/v1/orgs`` may be reachable without a role.

The defect
----------
The router was written and mounted in one commit — ``1a76171``, 2026-05-10 —
with no authentication of any kind, and it never had any: ``git log -S
"get_current_user"`` on that file returns nothing across its whole history. No
route dependency, no router-level ``dependencies=``, no app-level dependency on
``FastAPI()``, and none of the five middlewares authenticates.

For 91 days any anonymous caller on the public internet could create a user in
any organisation with any role and a **password hash of their choosing**, change
any user's role, deactivate any user, and enumerate every organisation and every
username on the platform. Confirmed reachable on 2026-08-09: ``GET /v1/orgs``
returned 200 with no token.

Why this file is structural rather than behavioural
---------------------------------------------------
A test that calls each endpoint and expects 401 proves those six endpoints are
gated today. It says nothing about the seventh, which is how this happened: the
router was fine when it had one route and nobody re-checked when it grew.

So the assertion is over the router's *shape* — every route function in the
module must depend on a role gate — and it applies to routes that do not exist
yet. The last test asserts the check can still see the routes, because a version
of this file that parsed nothing would report a fully-secured router.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[2] / "app" / "orgs" / "routes.py"


def test_create_models_accept_body_step_up_transport_without_exposing_token(
    monkeypatch,
) -> None:
    """The production edge currently permits the JSON fallback, not the header."""
    from app.auth import step_up_dep
    from app.auth.dependencies import get_current_user
    from app.auth.step_up_dep import require_step_up
    from app.auth.step_up_models import SCOPE_ADMIN_WRITE
    from app.orgs.routes import CreateOrgRequest, CreateUserRequest
    from fastapi import Depends, FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    step_up = require_step_up(SCOPE_ADMIN_WRITE)
    app.dependency_overrides[get_current_user] = lambda: {"user_id": "admin-1"}
    monkeypatch.setattr(step_up_dep, "verify_step_up_token", lambda *args, **kwargs: None)

    async def create_org(req):
        return req.model_dump()

    async def create_user(req):
        return req.model_dump()

    create_org.__annotations__["req"] = CreateOrgRequest
    create_user.__annotations__["req"] = CreateUserRequest
    app.post("/org", dependencies=[Depends(step_up)])(create_org)
    app.post("/user", dependencies=[Depends(step_up)])(create_user)

    client = TestClient(app)
    org_response = client.post("/org", json={"name": "Acme", "step_up_token": "fresh-token"})
    user_response = client.post(
        "/user",
        json={
            "org_id": "org-1",
            "username": "alice",
            "role": "viewer",
            "step_up_token": "fresh-token",
        },
    )

    assert org_response.status_code == 200, org_response.text
    assert user_response.status_code == 200, user_response.text
    assert "step_up_token" not in org_response.json()
    assert "step_up_token" not in user_response.json()


#: Dependencies that establish the caller is more than an ordinary user.
#: ``get_current_user`` is deliberately absent: it proves who somebody is, not
#: that they may manage organisations. A route gated on it alone would let any
#: signed-up customer list every organisation on the platform.
ROLE_GATES = frozenset(
    {
        "require_super_admin",
        "require_tenant_admin_or_above",
        "require_role",
        "require_any_role",
        "require_operator_or_above",
        "require_support_or_above",
    }
)

HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete"})


def _routes() -> list[tuple[str, str, str]]:
    """(handler, method, path) for every route in the module."""
    tree = ast.parse(MODULE.read_text(encoding="utf-8"), filename=str(MODULE))
    found = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in fn.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and dec.func.attr in HTTP_METHODS
            ):
                path = ""
                if dec.args and isinstance(dec.args[0], ast.Constant):
                    path = str(dec.args[0].value)
                found.append((fn.name, dec.func.attr.upper(), path))
    return found


def _gates_of(handler: str) -> set[str]:
    """Every role-gate name appearing in that handler's own signature."""
    tree = ast.parse(MODULE.read_text(encoding="utf-8"), filename=str(MODULE))
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name == handler:
            names = {
                node.id
                for default in (fn.args.defaults + [d for d in fn.args.kw_defaults if d])
                for node in ast.walk(default)
                if isinstance(node, ast.Name)
            }
            return names & ROLE_GATES
    raise AssertionError(f"{handler} is gone")


ROUTES = _routes()


def test_the_checker_can_see_the_routes() -> None:
    """Asserted first. A parser that found nothing would pass everything below.

    Six routes today. The floor is below that because routes get added; it
    exists to catch a parser that has stopped parsing, not to pin a count.
    """
    assert len(ROUTES) >= 5, f"only {len(ROUTES)} routes parsed from {MODULE.name}"
    handlers = {h for h, _, _ in ROUTES}
    assert {"create_org", "create_user", "update_user_role", "deactivate_user"} <= handlers


@pytest.mark.parametrize(
    "handler,method,path", ROUTES, ids=[f"{m} {p or '/'}" for _, m, p in ROUTES]
)
def test_every_route_requires_a_role(handler: str, method: str, path: str) -> None:
    """Including the GETs.

    `GET /v1/orgs` returns every organisation on the platform and
    `GET /v1/orgs/{id}/users` returns every username in one. A read that
    enumerates the whole tenancy is not a lesser exposure than a write.
    """
    gates = _gates_of(handler)
    assert gates, (
        f"{method} /v1/orgs{path} ({handler}) has no role gate. "
        "This router was public for 91 days; a new route must not reopen it."
    )


def test_the_request_model_cannot_carry_a_password() -> None:
    """The field that turned privilege escalation into an account.

    A caller choosing the stored hash picks one whose preimage they know, then
    signs in through the front door. Password setting belongs to the auth
    layer's flow, never to organisation management.
    """
    source = MODULE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name.endswith("Request"):
            fields = {
                item.target.id
                for item in node.body
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
            }
            for forbidden in ("hashed_password", "password", "active", "verified"):
                assert (
                    forbidden not in fields
                ), f"{node.name} accepts {forbidden!r} from a client again"


def test_the_request_models_forbid_unknown_fields() -> None:
    """`extra="forbid"`, so a removed field cannot be smuggled back in.

    Without it, a client could still send `hashed_password` and a future
    handler that does `req.model_extra` or `**req.dict()` would pick it up.
    """
    source = MODULE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE))
    models = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name.endswith("Request")
    ]
    assert models, "no request models found; this check is looking at the wrong file"
    for node in models:
        body = ast.get_source_segment(source, node) or ""
        assert 'extra="forbid"' in body, f"{node.name} does not forbid extra fields"


def test_every_mutation_writes_an_audit_row() -> None:
    """An admin surface whose actions cannot be reconstructed is one incident
    away from being useless, and the first incident is the one you most want
    the trail for."""
    source = MODULE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE))
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        mutating = any(
            isinstance(d, ast.Call)
            and isinstance(d.func, ast.Attribute)
            and d.func.attr in {"post", "put", "patch", "delete"}
            for d in fn.decorator_list
        )
        if not mutating:
            continue
        body = ast.get_source_segment(source, fn) or ""
        assert "_audit(" in body, f"{fn.name} changes state without recording who did it"


def test_a_role_is_validated_rather_than_stored_verbatim() -> None:
    """The old handler wrote `req.role` straight through, so an unknown string
    became a role no policy in the system had an opinion about."""
    from app.orgs.routes import ASSIGNABLE_ROLES

    assert (
        "super_admin" not in ASSIGNABLE_ROLES
    ), "a tenant admin could grant super_admin through this surface"
    assert ASSIGNABLE_ROLES, "the assignable-role set is empty"


def test_the_router_has_no_app_level_gate_to_rely_on() -> None:
    """Why per-route gates, and not a single dependency somewhere else.

    If someone later adds an app-level dependency and removes these, this test
    fails and makes them prove the replacement exists. Today there is none: the
    app is constructed as plain `FastAPI(title=..., version=...)`.
    """
    main = (MODULE.parents[1] / "main.py").read_text(encoding="utf-8")
    assert "app = FastAPI(" in main
    constructor = main.split("app = FastAPI(", 1)[1].split(")", 1)[0]
    assert "dependencies" not in constructor, (
        "main.py now sets an app-level dependency — re-read whether these "
        "per-route gates are still the right shape"
    )


# ------------------------------------------------- the audit is not optional


def _handler(name: str) -> tuple[ast.AST, str]:
    source = MODULE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE))
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name == name:
            return fn, (ast.get_source_segment(source, fn) or "")
    raise AssertionError(f"{name} is gone")


def _mutating_handlers() -> list[str]:
    source = MODULE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE))
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if any(
            isinstance(d, ast.Call)
            and isinstance(d.func, ast.Attribute)
            and d.func.attr in {"post", "put", "patch", "delete"}
            for d in fn.decorator_list
        ):
            out.append(fn.name)
    return out


MUTATING = _mutating_handlers()


def test_there_are_mutating_handlers_to_check() -> None:
    """Four today. Without this, an empty list passes every test below."""
    assert len(MUTATING) >= 4, f"only {len(MUTATING)} mutating handlers found: {MUTATING}"


@pytest.mark.parametrize("name", MUTATING)
def test_the_audit_row_is_staged_before_the_commit(name: str) -> None:
    """One transaction, so the change cannot stand without its record.

    `audit.record()` commits separately and swallows its own failures — correct
    almost everywhere, because an audit write must not break a login. Here it
    would mean a role change landing durably while the row saying who made it
    silently did not, and the route reporting success either way.

    A security log that can quietly not exist is worse than no log: nobody
    audits a log they know is unreliable, and everybody trusts one they believe
    is complete.
    """
    _, body = _handler(name)
    assert "_audit(" in body, f"{name} mutates without staging an audit row"
    assert body.index("_audit(") < body.index("database.commit()"), (
        f"{name} commits before staging its audit row — they are two "
        "transactions, and the second one can fail alone"
    )


@pytest.mark.parametrize("name", MUTATING)
def test_no_mutating_handler_uses_the_swallowing_writer(name: str) -> None:
    _, body = _handler(name)
    assert "audit.record(" not in body, (
        f"{name} uses audit.record(), which commits separately and swallows "
        "failures; use the module's _audit() so the row shares the transaction"
    )


def test_the_local_audit_writer_neither_commits_nor_swallows() -> None:
    """The two properties the whole guard rests on.

    Asserted over the parsed tree rather than the source text: `_audit`'s
    docstring explains at length why it does not commit and does not swallow,
    and a text scan cannot tell that explanation from a call. The first version
    of this test failed on the reasoning for the behaviour it was checking —
    the third time that has happened in this codebase, which is why it is now
    the default way these are written.
    """
    fn, _ = _handler("_audit")
    commits = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"commit", "flush"}
    ]
    assert not commits, "_audit commits, so the row is a separate transaction again"

    handlers = [node for node in ast.walk(fn) if isinstance(node, ast.ExceptHandler)]
    assert not handlers, "_audit swallows a failure, so a lost audit row reports success"
