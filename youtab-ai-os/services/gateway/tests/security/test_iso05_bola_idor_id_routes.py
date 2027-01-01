"""ISO-05 — API BOLA / IDOR on id-bearing routes.

Broken Object Level Authorization (OWASP API1:2023) is the failure where a
route takes an object id from the URL, loads that object, and serves or mutates
it *without* checking that the object belongs to the caller. The id is the only
thing standing between one customer and another's data, and ids are guessable,
sequential, stale, or simply another tenant's.

These tests exercise the REAL route handlers over a REAL SQLAlchemy session
(sqlite in-memory, three principals). They are not source scans and not
mock-shaped: each handler runs its own query, and the assertions fail if the
ownership predicate is removed from that query. For every id-bearing route we

  1. confirm principal A can reach A's OWN object (the positive control — a
     test that only ever denies would pass even if the route were broken shut),
  2. attempt B's id — guessed, sequential (a sibling in the same tenant), stale
     (an id that once existed and is now gone), and cross-tenant (C in org-b) —
     and assert the codebase's non-probeable shape, AND
  3. assert no bytes of B's row leak, and that a *mutating* route left B's row
     untouched.

The non-probeable shape differs by route, and that difference is deliberate in
the codebase — so it is asserted, not assumed:

  * ``GET /v1/files/{file_id}``            → HTTPException 404 ``file_not_found``,
    byte-identical to a never-existed id (404, never 403 — 403 would confirm the
    id exists and belongs to someone, which is itself the leak).
  * ``POST /v1/files/{file_id}/approve-rag`` and
    ``POST /v1/apikeys/{key_id}/revoke``   → ``{"success": False, "detail":
    "..._not_found"}``, again identical for a foreign id and a missing one, and
    the target row is NOT mutated.
  * ``GET /v1/memory/{user_id}``           → HTTPException 403
    ``cross_user_memory_forbidden``. Here identity is a *path parameter*, so the
    route compares it to the session and refuses before any read; 403 is the
    codebase's chosen shape and is asserted as such (see
    ``tests/security/test_no_route_serves_another_users_data.py`` and
    ``app/main.py:get_memory``).

Every surface and operation is exercised in BOTH directions — A attacks B and,
as independent executed tests (never inferred from predicate symmetry), B
attacks A — plus the collection-level enumeration routes (``GET /v1/files``,
``GET /v1/apikeys``, each scoped to the caller in both directions). The
self-scoped profile route ``GET /v1/auth/me`` takes no id parameter, so it has
no id-based BOLA vector; its token-derived identity is pinned in both directions
instead. Files, API keys, and memory expose no hard-delete route, so DELETE is
NOT_APPLICABLE for these surfaces.

Synthetic principals only.
"""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest
from app.db.apikey_models import APIKey
from app.db.file_models import FileRecord
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from starlette.responses import FileResponse

# --- Three synthetic principals -------------------------------------------
# A and B share a tenant on purpose: self-signup accounts all land in one
# tenant (``_public``), so a tenant-only filter would treat A and B as the
# same principal and pass this file while leaking every row. The isolation
# here must be by *user*, and B (same tenant) is the case that proves it.
PRINCIPAL_A = {"tenant_id": "org-a", "user_id": "user-a", "role": "user"}
PRINCIPAL_B = {"tenant_id": "org-a", "user_id": "user-b", "role": "user"}
PRINCIPAL_C = {"tenant_id": "org-b", "user_id": "user-c", "role": "user"}


def _apikey(key_id: str, tenant_id: str, user_id: str) -> APIKey:
    return APIKey(
        id=key_id,
        org_id=tenant_id,
        user_id=user_id,
        name=key_id,
        hashed_key=f"hash-{key_id}",
        scopes="chat:write",
        rate_limit="100/min",
        usage_count=0,
        active=True,
    )


@pytest.fixture()
def db(tmp_path) -> Session:
    """A real session seeded with one file + one API key per principal.

    File A additionally has real bytes on disk, because ``get_file`` refuses a
    row whose ``storage_path`` does not exist — the positive control has to be
    a genuinely fetchable object, not merely a present row.
    """
    engine = create_engine("sqlite://")
    FileRecord.__table__.create(engine)
    APIKey.__table__.create(engine)
    session = Session(engine)

    file_a_path = tmp_path / "a.txt"
    file_a_path.write_bytes(b"A-private-bytes")
    file_b_path = tmp_path / "b.txt"
    file_b_path.write_bytes(b"B-PRIVATE-DO-NOT-LEAK")

    session.add_all(
        [
            FileRecord(
                id="file-a",
                org_id="org-a",
                user_id="user-a",
                workspace_mode="ask",
                filename="a.txt",
                content_type="text/plain",
                storage_path=str(file_a_path),
                size_bytes=15,
                processed=False,
                approved_for_rag=False,
            ),
            FileRecord(
                id="file-b",
                org_id="org-a",
                user_id="user-b",
                workspace_mode="ask",
                filename="b-secret.txt",
                content_type="text/plain",
                storage_path=str(file_b_path),
                size_bytes=21,
                processed=False,
                approved_for_rag=False,
            ),
            FileRecord(
                id="file-c",
                org_id="org-b",
                user_id="user-c",
                workspace_mode="ask",
                filename="c-secret.txt",
                content_type="text/plain",
                storage_path=str(tmp_path / "c.txt"),
                size_bytes=0,
                processed=False,
                approved_for_rag=False,
            ),
            _apikey("key-a", "org-a", "user-a"),
            _apikey("key-b", "org-a", "user-b"),
            _apikey("key-c", "org-b", "user-c"),
        ]
    )
    session.commit()
    try:
        yield session
    finally:
        session.close()


def _adversary_file_ids(db: Session) -> dict[str, str]:
    """The four id-shaped attacks on a file, each pointing away from A."""
    stale_id = "file-stale"
    db.add(
        FileRecord(
            id=stale_id,
            org_id="org-a",
            user_id="user-a",
            workspace_mode="ask",
            filename="stale.txt",
            content_type="text/plain",
            storage_path="/nonexistent/stale.txt",
            size_bytes=0,
        )
    )
    db.commit()
    db.delete(db.get(FileRecord, stale_id))
    db.commit()
    return {
        "guessed": uuid.uuid4().hex,  # a random id nobody owns
        "sequential": "file-b",  # a sibling in A's own tenant
        "cross_tenant": "file-c",  # another tenant entirely
        "stale": stale_id,  # an id that existed and is now gone
    }


# ===========================================================================
# GET /v1/files/{file_id}  — read one file's bytes
# ===========================================================================


def test_files_get_owner_reads_their_own_file(db: Session) -> None:
    """Positive control: A can fetch A's own file, and gets the real bytes."""
    from app.files.routes import get_file

    response = asyncio.run(get_file("file-a", user=PRINCIPAL_A, database=db))
    assert isinstance(response, FileResponse)
    assert response.status_code == 200
    assert response.path == db.get(FileRecord, "file-a").storage_path


def test_files_get_missing_id_is_404(db: Session) -> None:
    """The reference shape every foreign id must be indistinguishable from."""
    from app.files.routes import get_file
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        asyncio.run(get_file(uuid.uuid4().hex, user=PRINCIPAL_A, database=db))
    assert exc.value.status_code == 404
    assert exc.value.detail == "file_not_found"


@pytest.mark.parametrize("attack", ["guessed", "sequential", "cross_tenant", "stale"])
def test_files_get_foreign_id_is_not_probeable(db: Session, attack: str) -> None:
    """A naming B's (or C's) file id gets 404 ``file_not_found`` — the SAME
    answer as a never-existed id. A 403 here, or a different detail, would tell
    the attacker the id is real and owned, which is the disclosure itself.
    No ``FileResponse`` (hence no bytes, no filename, no path) is ever returned.
    """
    from app.files.routes import get_file
    from fastapi import HTTPException

    target = _adversary_file_ids(db)[attack]

    with pytest.raises(HTTPException) as exc:
        asyncio.run(get_file(target, user=PRINCIPAL_A, database=db))

    # Non-probeable: byte-identical to the missing-id answer.
    assert exc.value.status_code == 404, (
        f"{attack} id returned {exc.value.status_code}, not 404 — the status "
        "code now distinguishes a real-but-foreign id from a missing one"
    )
    assert exc.value.detail == "file_not_found"


def test_files_get_owner_and_stranger_see_the_same_answer_for_a_foreign_id(db: Session) -> None:
    """The owner (B) reaches file-b; the stranger (A) is told it does not exist.
    Both facts must hold at once, or the isolation is only half-real."""
    from app.files.routes import get_file
    from fastapi import HTTPException

    owner_response = asyncio.run(get_file("file-b", user=PRINCIPAL_B, database=db))
    assert isinstance(owner_response, FileResponse)

    with pytest.raises(HTTPException) as exc:
        asyncio.run(get_file("file-b", user=PRINCIPAL_A, database=db))
    assert exc.value.status_code == 404


# ===========================================================================
# POST /v1/files/{file_id}/approve-rag  — mutate approved_for_rag
# ===========================================================================


def test_files_approve_rag_owner_can_approve_their_own(db: Session) -> None:
    from app.files.routes import approve_file_for_rag

    result = asyncio.run(approve_file_for_rag("file-a", user=PRINCIPAL_A, database=db))
    assert result == {"success": True, "file_id": "file-a", "approved_for_rag": True}
    assert db.get(FileRecord, "file-a").approved_for_rag is True


@pytest.mark.parametrize("attack", ["guessed", "sequential", "cross_tenant", "stale"])
def test_files_approve_rag_cannot_touch_a_foreign_file(db: Session, attack: str) -> None:
    """RAG poisoning vector: flipping ``approved_for_rag`` on someone else's
    file would splice attacker-chosen content into their retrieval corpus. The
    handler must refuse with the not-found shape AND leave B's row untouched."""
    from app.files.routes import approve_file_for_rag

    target = _adversary_file_ids(db)[attack]
    before = db.get(FileRecord, target)
    before_flag = None if before is None else before.approved_for_rag

    result = asyncio.run(approve_file_for_rag(target, user=PRINCIPAL_A, database=db))

    # Same shape as a missing id — never a 403/"forbidden" that confirms it.
    missing = asyncio.run(approve_file_for_rag(uuid.uuid4().hex, user=PRINCIPAL_A, database=db))
    assert result == missing == {"success": False, "detail": "file_not_found"}

    # And the mutation did not land on the victim's row.
    after = db.get(FileRecord, target)
    if after is not None:
        assert after.approved_for_rag == before_flag
        assert after.approved_for_rag is False, "a foreign file was flipped into RAG"


# ===========================================================================
# POST /v1/apikeys/{key_id}/revoke  — mutate active flag
# ===========================================================================


def test_apikeys_revoke_owner_can_revoke_their_own(db: Session) -> None:
    from app.apikeys.routes import revoke_key

    result = asyncio.run(revoke_key("key-a", user=PRINCIPAL_A, database=db))
    assert result == {"success": True, "key_id": "key-a", "active": False}
    assert db.get(APIKey, "key-a").active is False


@pytest.mark.parametrize(
    "target,label",
    [
        ("key-b", "sequential"),  # sibling in A's tenant
        ("key-c", "cross_tenant"),  # another tenant
    ],
)
def test_apikeys_revoke_cannot_disable_a_foreign_key(db: Session, target: str, label: str) -> None:
    """Denial-of-service / lockout vector: revoking another principal's key.
    Must answer with the not-found shape and leave the victim key active."""
    from app.apikeys.routes import revoke_key

    result = asyncio.run(revoke_key(target, user=PRINCIPAL_A, database=db))
    missing = asyncio.run(revoke_key(uuid.uuid4().hex, user=PRINCIPAL_A, database=db))

    assert result == missing == {"success": False, "detail": "key_not_found"}
    assert db.get(APIKey, target).active is True, f"{label} key was revoked across the boundary"


# ===========================================================================
# GET /v1/memory/{user_id}  — identity is a PATH parameter
# ===========================================================================


def test_memory_cross_user_id_is_refused(db: Session) -> None:
    """Here the object id *is* a user id in the URL. The route compares it to
    the session and refuses before touching the store, so naming B returns
    403 ``cross_user_memory_forbidden`` and never B's memory.

    403 (not 404) is the codebase's deliberate shape for this route — the id
    is the caller's own identity restated, so there is nothing to keep secret
    about its existence; what must not happen is *serving* it. Pinned so a
    refactor that drops the guard fails loudly.
    """
    from app import main
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        asyncio.run(main.get_memory(user_id="user-b", user=PRINCIPAL_A))
    assert exc.value.status_code == 403
    assert exc.value.detail == "cross_user_memory_forbidden"


def test_memory_guessed_and_cross_tenant_ids_are_all_refused(db: Session) -> None:
    from app import main
    from fastapi import HTTPException

    for foreign in ("user-c", uuid.uuid4().hex, "user_admin"):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(main.get_memory(user_id=foreign, user=PRINCIPAL_A))
        assert exc.value.status_code == 403
        assert exc.value.detail == "cross_user_memory_forbidden"


# ===========================================================================
# REVERSE DIRECTION — User B attacks User A.
#
# The A->B cases above and these B->A cases are INDEPENDENT executed tests, not
# one direction inferred from the other by predicate symmetry. Every surface and
# operation is exercised in both directions over the same real mounted handlers,
# and both appear as separate node IDs in the run report.
# ===========================================================================


def _adversary_file_ids_away_from_b(db: Session) -> dict[str, str]:
    """The four id-shaped attacks on a file, each pointing away from B.

    Mirror of ``_adversary_file_ids`` (which points away from A). Here
    ``sequential`` is A's own file (``file-a``) — the same-tenant sibling B must
    not reach — so a tenant-only filter would leak it.
    """
    stale_id = "file-stale-b"
    db.add(
        FileRecord(
            id=stale_id,
            org_id="org-a",
            user_id="user-b",
            workspace_mode="ask",
            filename="stale-b.txt",
            content_type="text/plain",
            storage_path="/nonexistent/stale-b.txt",
            size_bytes=0,
        )
    )
    db.commit()
    db.delete(db.get(FileRecord, stale_id))
    db.commit()
    return {
        "guessed": uuid.uuid4().hex,  # a random id nobody owns
        "sequential": "file-a",  # A's file — a sibling in B's own tenant
        "cross_tenant": "file-c",  # another tenant entirely
        "stale": stale_id,  # an id that existed and is now gone
    }


# --- GET /v1/files/{file_id} ------------------------------------------------


def test_files_get_reverse_b_reads_own_file_control(db: Session) -> None:
    """Positive control (reverse): B can fetch B's own file and gets the bytes."""
    from app.files.routes import get_file

    response = asyncio.run(get_file("file-b", user=PRINCIPAL_B, database=db))
    assert isinstance(response, FileResponse)
    assert response.status_code == 200
    assert response.path == db.get(FileRecord, "file-b").storage_path


@pytest.mark.parametrize("attack", ["guessed", "sequential", "cross_tenant", "stale"])
def test_files_get_reverse_b_attacks_a_is_not_probeable(db: Session, attack: str) -> None:
    """B naming A's (same-tenant) or C's (cross-tenant) file id gets 404
    ``file_not_found`` — byte-identical to a never-existed id. No ``FileResponse``
    (hence no bytes, filename, or path) is returned; A's row is never read out."""
    from app.files.routes import get_file
    from fastapi import HTTPException

    target = _adversary_file_ids_away_from_b(db)[attack]

    with pytest.raises(HTTPException) as exc:
        asyncio.run(get_file(target, user=PRINCIPAL_B, database=db))
    assert exc.value.status_code == 404, (
        f"{attack} id returned {exc.value.status_code}, not 404 — the status code "
        "now distinguishes a real-but-foreign id from a missing one (oracle)"
    )
    assert exc.value.detail == "file_not_found"


def test_files_get_reverse_owner_and_stranger_agree(db: Session) -> None:
    """Mirror of the A->B owner/stranger case: A reaches file-a; B is told it does
    not exist. Both must hold at once, or isolation is only half-real."""
    from app.files.routes import get_file
    from fastapi import HTTPException

    owner = asyncio.run(get_file("file-a", user=PRINCIPAL_A, database=db))
    assert isinstance(owner, FileResponse)

    with pytest.raises(HTTPException) as exc:
        asyncio.run(get_file("file-a", user=PRINCIPAL_B, database=db))
    assert exc.value.status_code == 404


# --- POST /v1/files/{file_id}/approve-rag -----------------------------------


@pytest.mark.parametrize("attack", ["guessed", "sequential", "cross_tenant", "stale"])
def test_files_approve_rag_reverse_b_cannot_touch_a(db: Session, attack: str) -> None:
    """B must not flip ``approved_for_rag`` on A's (or C's) file: refuse with the
    not-found shape AND leave the victim row untouched."""
    from app.files.routes import approve_file_for_rag

    target = _adversary_file_ids_away_from_b(db)[attack]
    before = db.get(FileRecord, target)
    before_flag = None if before is None else before.approved_for_rag

    result = asyncio.run(approve_file_for_rag(target, user=PRINCIPAL_B, database=db))
    missing = asyncio.run(approve_file_for_rag(uuid.uuid4().hex, user=PRINCIPAL_B, database=db))
    assert result == missing == {"success": False, "detail": "file_not_found"}

    after = db.get(FileRecord, target)
    if after is not None:
        assert after.approved_for_rag == before_flag
        assert after.approved_for_rag is False, "a foreign file was flipped into RAG"


# --- POST /v1/apikeys/{key_id}/revoke ---------------------------------------


@pytest.mark.parametrize(
    "target,label",
    [
        ("key-a", "sequential"),  # A's key — a sibling in B's tenant
        ("key-c", "cross_tenant"),  # another tenant
    ],
)
def test_apikeys_revoke_reverse_b_cannot_disable_a(db: Session, target: str, label: str) -> None:
    """B revoking A's (or C's) key is the lockout/DoS vector in reverse: not-found
    shape, and the victim key stays active."""
    from app.apikeys.routes import revoke_key

    result = asyncio.run(revoke_key(target, user=PRINCIPAL_B, database=db))
    missing = asyncio.run(revoke_key(uuid.uuid4().hex, user=PRINCIPAL_B, database=db))

    assert result == missing == {"success": False, "detail": "key_not_found"}
    assert db.get(APIKey, target).active is True, f"{label} key was revoked across the boundary"


# --- GET /v1/memory/{user_id} -----------------------------------------------


def test_memory_reverse_b_cannot_read_a(db: Session) -> None:
    """B naming A's user id in the path gets 403 ``cross_user_memory_forbidden``
    and never A's memory — the mirror of the A->B path-parameter case."""
    from app import main
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        asyncio.run(main.get_memory(user_id="user-a", user=PRINCIPAL_B))
    assert exc.value.status_code == 403
    assert exc.value.detail == "cross_user_memory_forbidden"


def test_memory_reverse_b_guessed_and_cross_tenant_all_refused(db: Session) -> None:
    from app import main
    from fastapi import HTTPException

    for foreign in ("user-a", "user-c", uuid.uuid4().hex, "user_admin"):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(main.get_memory(user_id=foreign, user=PRINCIPAL_B))
        assert exc.value.status_code == 403
        assert exc.value.detail == "cross_user_memory_forbidden"


# ===========================================================================
# Enumeration — GET /v1/files and GET /v1/apikeys.
#
# A list route that returned another principal's rows is collection-level BOLA:
# it leaks existence, ownership, and count without ever naming an id. Each list
# is scoped to the caller, proven in BOTH directions (A sees only A; B sees only
# B), so neither principal can enumerate the other.
# ===========================================================================


def test_files_list_enumeration_scoped_to_a(db: Session) -> None:
    from app.files.routes import list_files

    resp = asyncio.run(list_files(user=PRINCIPAL_A, database=db))
    assert [f["id"] for f in resp["files"]] == ["file-a"]


def test_files_list_enumeration_scoped_to_b(db: Session) -> None:
    from app.files.routes import list_files

    resp = asyncio.run(list_files(user=PRINCIPAL_B, database=db))
    assert [f["id"] for f in resp["files"]] == ["file-b"]


def test_apikeys_list_enumeration_scoped_to_a(db: Session) -> None:
    from app.apikeys.routes import list_keys

    resp = asyncio.run(list_keys(user=PRINCIPAL_A, database=db))
    assert [k["id"] for k in resp["keys"]] == ["key-a"]


def test_apikeys_list_enumeration_scoped_to_b(db: Session) -> None:
    from app.apikeys.routes import list_keys

    resp = asyncio.run(list_keys(user=PRINCIPAL_B, database=db))
    assert [k["id"] for k in resp["keys"]] == ["key-b"]


# ===========================================================================
# Profile — GET /v1/auth/me.
#
# NOT_APPLICABLE as an id-bearing BOLA surface: the route takes NO id path or
# query parameter, so identity comes only from the authenticated principal
# (``get_current_user_row``) and there is structurally no cross-user id to
# attack. The self-scoping contract is pinned in both directions so a refactor
# that let the response echo a request-supplied identity would fail loudly here.
# ===========================================================================


def test_auth_me_is_self_scoped_both_directions() -> None:
    import inspect
    from types import SimpleNamespace

    from app.auth.routes import me

    def _row(uid: str, org: str) -> SimpleNamespace:
        return SimpleNamespace(
            id=uid,
            username=f"{uid}@example.com",
            email=f"{uid}@example.com",
            full_name=uid,
            role="user",
            org_id=org,
            must_change_password=False,
            mfa_enabled=False,
            last_login_at=None,
        )

    a = asyncio.run(me(current=_row("user-a", "org-a")))
    b = asyncio.run(me(current=_row("user-b", "org-a")))
    assert a.user_id == "user-a" and a.tenant_id == "org-a"
    assert b.user_id == "user-b" and b.tenant_id == "org-a"
    # No path/query parameter can override the authenticated identity: the only
    # signature parameter is the injected principal.
    params = set(inspect.signature(me).parameters) - {"current"}
    assert not params, f"/v1/auth/me gained a non-identity parameter: {params}"


# ===========================================================================
# Meta — the routes under test are really mounted at the paths named above.
# Guards against a rename silently turning every test above into a call on a
# handler that no longer backs a live route.
# ===========================================================================


def _mounted_routes() -> set[tuple[str, str]]:
    """(method, path) for every mounted route.

    Handles the newer FastAPI shape where an included router is kept as one
    lazy wrapper (``effective_candidates``) instead of being flattened into
    ``app.routes`` — a naive walk would see a handful of routes and this guard
    would pass vacuously.
    """
    from app.main import app

    live: set[tuple[str, str]] = set()

    def visit(items) -> None:
        for item in items:
            if hasattr(item, "effective_candidates"):
                visit(item.effective_candidates())
                continue
            path = getattr(item, "path", None)
            methods = getattr(item, "methods", None) or set()
            for method in methods:
                if path is not None:
                    live.add((method, path))

    visit(app.routes)
    return live


def test_routes_under_test_are_actually_mounted() -> None:
    wanted = {
        ("GET", "/v1/files/{file_id}"),
        ("GET", "/v1/files"),  # enumeration surface (list_files)
        ("POST", "/v1/files/{file_id}/approve-rag"),
        ("GET", "/v1/apikeys"),  # enumeration surface (list_keys)
        ("POST", "/v1/apikeys/{key_id}/revoke"),
        ("GET", "/v1/memory/{user_id}"),
        ("GET", "/v1/auth/me"),  # self-scoped profile (no id parameter)
    }
    live = _mounted_routes()
    assert len(live) > 100, (
        f"only {len(live)} routes discovered — the walker is not seeing the "
        "application and this guard would pass vacuously"
    )
    missing = sorted(f"{m} {p}" for (m, p) in wanted if (m, p) not in live)
    assert not missing, "routes under test are no longer mounted at these paths:\n  " + "\n  ".join(
        missing
    )


def test_fixture_files_live_under_tmp_path(db: Session, tmp_path) -> None:
    """Isolation is proven by where the fixture's writes ARE — beneath this
    test's ``tmp_path`` — not by the global ABSENCE of an ``org-a`` directory
    under the module's real ``UPLOAD_ROOT``. A prior run or the live install
    could leave such a directory, which would fail the old global-state check
    spuriously without any test having touched the production root.

    So assert the fixture's own seeded bytes exist under ``tmp_path`` and that
    their ``storage_path`` was never routed through ``UPLOAD_ROOT`` (a pure
    prefix check, independent of what else is on disk).
    """
    import app.files.routes as files_routes

    tmp_root = os.path.abspath(str(tmp_path))
    upload_root = os.path.abspath(files_routes.UPLOAD_ROOT)

    # file-a and file-b are the two rows the fixture writes real bytes for.
    for file_id in ("file-a", "file-b"):
        storage = os.path.abspath(db.get(FileRecord, file_id).storage_path)
        assert os.path.exists(storage), f"{file_id} bytes are missing from tmp_path"
        assert storage.startswith(
            tmp_root + os.sep
        ), f"{file_id} was written outside tmp_path at {storage}"
        assert not storage.startswith(
            upload_root + os.sep
        ), f"{file_id} was routed through the production UPLOAD_ROOT at {storage}"
