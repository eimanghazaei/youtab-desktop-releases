"""Multi-tenant isolation tests — OWASP A01 hotfix (2026-05-25).

The bug: ``getattr(user, "org_id", "org_youtab")`` was used in 27 sites
across 7 routers, where ``user`` came from ``Depends(get_current_user)``
and returns a **dict** (per ``app/auth/dependencies.py:64-71``), not an
attribute-bearing object. ``getattr`` on a dict for a non-attribute
returns the default — silently ignoring the real JWT tenant identity.
Every JWT-authed route fell back to tenant ``"org_youtab"`` / user
``"user_admin"`` regardless of the JWT.

The fix: ``user["tenant_id"]`` / ``user["user_id"]`` (subscript on the dict).

Test surface (4 layers):

  Layer 1 — Unit tests on the two repair helpers (_tenant_for, _scope_for).
  Layer 2 — Mechanical regression guard parametrized over the 7 fixed files.
  Layer 3 — Integration tests using FastAPI TestClient + dependency_overrides
            against three INLINE-fix sites (apikeys/create, learning/feedback,
            files/upload). Each writes a row + reads it back; files/upload
            additionally asserts the filesystem path lands under the real
            tenant namespace (not org_youtab/).
  Counterpart — positive assertion that user["tenant_id"]/user["user_id"]
                is actually present in each fixed file.

Test identifiers use ``ct_*`` per the operator-locked test-fixture convention.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import pytest
from app.agents.routes import _tenant_for
from app.memory.routes import _scope_for
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.scope import WorkspaceScope

# ===========================================================================
# Layer 1 — Unit tests on the two repair helpers (6 routes covered)
# ===========================================================================


def _workspace_for(user: dict[str, str]) -> WorkspaceScope:
    return WorkspaceScope(
        tenant_id=user["tenant_id"],
        workspace_id=f'workspace-{user["user_id"]}',
        user_id=user["user_id"],
        membership_id=f'membership-{user["user_id"]}',
        membership_generation=1,
        authorization_version=1,
        workspace_epoch=1,
        workspace_kind=WorkspaceKind.PRIVATE,
        capabilities=frozenset(
            {WorkspaceCapability.READ_CONTENT, WorkspaceCapability.WRITE_CONTENT}
        ),
    )


def test_tenant_for_extracts_real_tenant_from_jwt_dict():
    """Repairs /v1/agents/registry, /v1/agents/register, /v1/agents/runs/{id}."""
    user = {
        "user_id": "ct_user_alice",
        "username": "alice@tenant-a.example",
        "role": "operator",
        "tenant_id": "ct_test_tenant_a",
        "must_change_password": False,
        "mfa_enabled": False,
    }
    assert _tenant_for(user) == "ct_test_tenant_a"


def test_tenant_for_never_falls_back_to_default_when_jwt_provides_real_tenant():
    """The broken 'org_youtab' default must NEVER appear when JWT is real."""
    user = {"tenant_id": "ct_tenant_b", "user_id": "ct_user_b"}
    result = _tenant_for(user)
    assert result == "ct_tenant_b"
    assert (
        result != "org_youtab"
    ), "_tenant_for fell back to 'org_youtab' — the OWASP A01 bug regressed"


def test_scope_for_extracts_tenant_and_user_from_jwt_dict():
    """Repairs /v1/memory/remember, /v1/memory/recall, /v1/memory/reflect."""
    user = {"user_id": "ct_user_carol", "tenant_id": "ct_test_tenant_c"}
    workspace = _workspace_for(user)
    scope = _scope_for(user, workspace=workspace)
    assert scope.tenant_id == "ct_test_tenant_c"
    assert scope.user_id == "ct_user_carol"
    assert scope.agent_id is None
    assert scope.run_id is None
    assert scope.workspace == workspace


def test_scope_for_passes_through_agent_and_run_ids():
    user = {"tenant_id": "ct_tenant_d", "user_id": "ct_user_d"}
    scope = _scope_for(
        user,
        workspace=_workspace_for(user),
        agent_id="ct_agent_x",
        run_id="ct_run_y",
    )
    assert scope.tenant_id == "ct_tenant_d"
    assert scope.user_id == "ct_user_d"
    assert scope.agent_id == "ct_agent_x"
    assert scope.run_id == "ct_run_y"


def test_scope_for_never_silently_falls_back_to_default():
    """MemoryScope.tenant_id must NEVER be 'org_youtab' from a real JWT."""
    user = {"tenant_id": "ct_tenant_isolated", "user_id": "ct_isolated_user"}
    scope = _scope_for(user, workspace=_workspace_for(user))
    assert scope.tenant_id != "org_youtab"
    assert scope.user_id != "user_admin"


# ===========================================================================
# Layer 1.5 — Document the bug class so the lesson cannot be lost
# ===========================================================================


def test_old_getattr_pattern_documented_as_broken():
    """Anchor for the bug class. ``getattr`` on a dict for a non-attribute
    returns the default. This test fails LOUDLY if anyone reintroduces the
    broken pattern via a 'fix' that re-adds the getattr default.
    """
    user = {"tenant_id": "ct_real_tenant", "user_id": "ct_real_user"}

    broken_org_id = getattr(user, "org_id", "org_youtab") or "org_youtab"
    broken_user_id = getattr(user, "id", "user_admin") or "user_admin"

    assert (
        broken_org_id == "org_youtab"
    ), "Dict-getattr behavior changed — the bug class shifted; revisit the fix."
    assert broken_user_id == "user_admin"
    assert user["tenant_id"] == "ct_real_tenant"
    assert user["user_id"] == "ct_real_user"


# ===========================================================================
# Layer 2 — Mechanical regression guard across all 7 fixed files
# ===========================================================================
#
# DEFENSE-IN-DEPTH against the test LYING in either direction:
#
#   ANTI-FALSE-RED  — the guard must not fail when the fix is sound.
#     Failure mode: path resolution depended on outer-repo layout.
#     Defense: anchor to <gateway_root> via parents[2] — invariant across
#     repo-checkout (Layout A) and container-mount (Layout B). Traced
#     explicitly below.
#
#   ANTI-FALSE-GREEN — the guard must not PASS when it hasn't actually
#     verified the real route files. Failure modes closed below:
#       (a) anchor resolves to a wrong-but-existing dir
#       (b) anchor resolves to a partial dir / some files missing
#       (c) file exists but is empty or truncated
#       (d) right path but wrong file (stub / placeholder)
#       (e) FIXED_FILES list shortened by accident
#       (f) FORBIDDEN_PATTERNS regex itself becomes inert
#
# Layout trace (parents[2] = <gateway_root> in both layouts):
#
#   Layout A — repo checkout:
#     __file__   = .../services/gateway/tests/auth/test_jwt_tenant_isolation.py
#     parents[2] = .../services/gateway              <- _GATEWAY_ROOT
#     <gateway_root>/app/main.py = .../services/gateway/app/main.py
#
#   Layout B — container with services/gateway mounted as /app:
#     __file__   = /app/tests/auth/test_jwt_tenant_isolation.py
#     parents[2] = /app                              <- _GATEWAY_ROOT
#     <gateway_root>/app/main.py = /app/app/main.py
#
# Previous parents[3] + "services/gateway/" prefix was broken in BOTH layouts.


_GATEWAY_ROOT = Path(__file__).resolve().parents[2]
_APP_DIR = _GATEWAY_ROOT / "app"

# Each fixed file maps to TWO content anchors. BOTH must appear in the file
# for the negative-pattern assertion to even run. Anchors are tokens whose
# presence is implied by the route's normal structure — if either is
# missing, we are reading the WRONG file (or a TRUNCATED file, or a STUB),
# and the regex-grep would lie by finding zero matches in non-route content.
# Anchor counts verified at design time (min 1, max 11 hits per anchor).
REQUIRED_CONTENT_ANCHORS: dict[Path, tuple[str, str]] = {
    # /v1/agents/run moved to agents/routes.py under the AR-PROD-01 connector
    # architecture; main.py still applies get_current_user on other routes.
    _APP_DIR / "main.py": ("get_current_user", "/v1/rag/ingest"),
    _APP_DIR / "agents/routes.py": ("get_current_user", "_tenant_for"),
    _APP_DIR / "apikeys/routes.py": ("get_current_user", "APIKey"),
    _APP_DIR / "voice/routes.py": ("get_current_user", "/v1/voice"),
    _APP_DIR / "files/routes.py": ("get_current_user", "upload_file"),
    _APP_DIR / "learning/routes.py": ("get_current_user", "submit_feedback"),
    _APP_DIR / "memory/routes.py": ("get_current_user", "_scope_for"),
}

FIXED_FILES = list(REQUIRED_CONTENT_ANCHORS.keys())  # single source of truth

# ---------------------------------------------------------------------------
# Module-load guards — fail-fast with precise diagnostics.
# One actionable error message replaces N confusing FileNotFoundErrors.
# ---------------------------------------------------------------------------

# (FG-a, dir form) — <gateway_root>/app must be a real directory.
assert _APP_DIR.is_dir(), (
    f"Regression-guard anchor broken: <gateway_root>/app does not exist.\n"
    f"  __file__      = {Path(__file__).resolve()}\n"
    f"  _GATEWAY_ROOT = {_GATEWAY_ROOT}  (expected to contain app/ and tests/)\n"
    f"  _APP_DIR      = {_APP_DIR}  (missing)\n"
    f"If the test tree was moved, adjust parents[N] above so it reaches "
    f"the directory containing app/ and tests/."
)

# (FG-e) — scope of the guard cannot silently shrink.
assert len(FIXED_FILES) == 7, (
    f"FIXED_FILES has {len(FIXED_FILES)} entries (expected 7). "
    f"Regression-guard scope has been modified — a shortened list "
    f"silently narrows the test. Verify intent before proceeding."
)

# (FG-b) — each fixed file must individually exist. Partial-dir failure
# would otherwise let the per-file checks pass vacuously for absent files
# (a pytest collection error here is *more* prominent than a test failure).
_missing_fixed = [p for p in FIXED_FILES if not p.is_file()]
assert not _missing_fixed, (
    f"Regression-guard files partially missing — {len(_missing_fixed)} of "
    f"{len(FIXED_FILES)} fixed files do not exist at resolved paths:\n"
    + "\n".join(f"    - {p}" for p in _missing_fixed)
    + f"\n  _GATEWAY_ROOT = {_GATEWAY_ROOT}"
)

FORBIDDEN_PATTERNS = [
    (r'getattr\(\s*user\s*,\s*["\']org_id["\']', "getattr(user, 'org_id', ...)"),
    (r'getattr\(\s*user\s*,\s*["\']id["\']', "getattr(user, 'id', ...)"),
]


def test_forbidden_patterns_regex_is_not_inert():
    """Anti-FALSE-GREEN (mode FG-f): prove the FORBIDDEN_PATTERNS regex
    itself actually matches the broken pattern. If a future refactor
    makes the regex inert, the parametrized guard would pass on every
    file (zero matches in real content) — a silent false green. This
    test feeds known-bad samples through the regex and asserts they
    DO match."""
    bad_samples = [
        'org_id = getattr(user, "org_id", "org_youtab")',
        "user_id = getattr(user, 'id', 'user_admin')",
        'tenant_id = getattr(user, "org_id", DEFAULT_TENANT_ID) or DEFAULT_TENANT_ID',
        'getattr(  user  ,  "id"  ,  None )',
    ]
    for sample in bad_samples:
        any_match = any(re.search(pr, sample) for pr, _ in FORBIDDEN_PATTERNS)
        assert any_match, (
            f"FORBIDDEN_PATTERNS did not match known-bad sample: {sample!r}\n"
            f"The regex has become inert — every file would now pass the "
            f"parametrized guard vacuously. Repair the regex."
        )


@pytest.mark.parametrize(
    "file_path,anchors",
    list(REQUIRED_CONTENT_ANCHORS.items()),
    ids=[p.name for p in REQUIRED_CONTENT_ANCHORS],
)
def test_no_user_getattr_pattern_in_fixed_files(file_path, anchors):
    """Parametrized regression guard, hardened against both false-red and
    false-green. A pass is impossible unless we PROVABLY read the real
    route file (existence + size + two content anchors) AND it's clean.
    """
    # (FG-b, per-file) — precise message if individual file vanished.
    assert file_path.is_file(), f"fixed file missing: {file_path}"

    text = file_path.read_text(encoding="utf-8")

    # (FG-c) — file must be non-trivial. Empty/truncated would otherwise
    # pass the regex check vacuously. Min size 500 bytes; smallest real
    # route file is apikeys/routes.py at ~2.4 KiB, so this is conservative.
    assert len(text) >= 500, (
        f"fixed file suspiciously short ({len(text)} bytes < 500): "
        f"{file_path}\nMay have been truncated or stubbed — would yield "
        f"a vacuous pass on the regex check."
    )

    # (FG-a, FG-d) — file must contain BOTH content anchors. Anchors are
    # tokens whose presence is implied by the route's normal structure.
    # If either is missing, we are reading the WRONG file or a stub —
    # proceeding to the regex check would lie.
    for anchor in anchors:
        assert anchor in text, (
            f"\n\n{file_path.relative_to(_GATEWAY_ROOT)} is missing the "
            f"required content anchor {anchor!r}.\n"
            f"We are reading the WRONG file or a TRUNCATED/STUB file — "
            f"the subsequent 'no getattr pattern' assertion would pass "
            f"vacuously, producing a FALSE GREEN. The test would LIE "
            f"that the bug is gone.\n\n"
            f"Verify {file_path} is the real route file. If the anchor "
            f"genuinely no longer applies (route refactored), update "
            f"REQUIRED_CONTENT_ANCHORS to a new token that's still "
            f"present BECAUSE the route uses get_current_user."
        )

    # Anti-FALSE-RED: proven we read a real, substantial route file.
    # Now check the broken pattern is absent.
    for pattern_re, pattern_desc in FORBIDDEN_PATTERNS:
        matches = re.findall(pattern_re, text)
        assert not matches, (
            f"\n\n{file_path.relative_to(_GATEWAY_ROOT)} contains the "
            f"broken pattern '{pattern_desc}' at {len(matches)} site(s).\n\n"
            f"This is OWASP A01 cross-tenant isolation broken. `user` "
            f"from Depends(get_current_user) is a DICT — getattr on a "
            f"dict for a non-attribute returns the default, silently "
            f"ignoring the real JWT tenant.\n\n"
            f"Fix: use user['tenant_id'] / user['user_id']."
        )


def test_correct_dict_subscript_pattern_present_in_fixed_files():
    """Positive counterpart, hardened identically. Green requires PROVING
    we read the real file (existence + size + anchors), then proving the
    fix landed (user["tenant_id"] / user["user_id"] present)."""
    for file_path, anchors in REQUIRED_CONTENT_ANCHORS.items():
        assert file_path.is_file(), f"fixed file missing: {file_path}"
        text = file_path.read_text(encoding="utf-8")
        assert len(text) >= 500, f"fixed file suspiciously short: {file_path}"
        for anchor in anchors:
            assert anchor in text, (
                f"{file_path.relative_to(_GATEWAY_ROOT)} missing anchor "
                f"{anchor!r} — wrong/truncated file would yield false green"
            )
        has_tenant = 'user["tenant_id"]' in text or "user['tenant_id']" in text
        has_user_id = 'user["user_id"]' in text or "user['user_id']" in text
        assert has_tenant or has_user_id, (
            f"{file_path.relative_to(_GATEWAY_ROOT)} has neither "
            f'user["tenant_id"] nor user["user_id"] — the fix may not '
            f"have landed there"
        )


# ===========================================================================
# Layer 3 — Integration tests via FastAPI TestClient + dependency_overrides
# Exercises REAL route bodies (the 21 inline-fix sites the unit tests +
# regression guard don't run). Writes rows + reads back to confirm tenant_id
# flows through to persistence + filesystem.
# ===========================================================================


def _fake_user(tenant_id: str, user_id: str = "ct_user_test"):
    """Build a dependency-override callable returning a JWT-dict shape."""

    def _override():
        return {
            "user_id": user_id,
            "username": f"{user_id}@example.test",
            "role": "operator",
            "tenant_id": tenant_id,
            "must_change_password": False,
            "mfa_enabled": False,
        }

    return _override


@pytest.fixture
def client_for_tenant():
    """Factory: client_for_tenant(tenant_id, user_id) → (TestClient, tenant_id)
    bound via dependency_overrides. Restores dependency_overrides on teardown
    so other tests aren't affected."""
    from app.auth.dependencies import get_current_user
    from app.main import app
    from fastapi.testclient import TestClient

    def _factory(tenant_id: str, user_id: str = "ct_user_test"):
        app.dependency_overrides[get_current_user] = _fake_user(tenant_id, user_id)
        return TestClient(app), tenant_id

    yield _factory

    from app.main import app as _app

    _app.dependency_overrides.clear()


@pytest.fixture(scope="module")
def _ensure_integration_tables():
    """Create ONLY the 3 tables the Layer-3 integration tests touch.

    Uses per-table ``__table__.create(bind=engine, checkfirst=True)`` instead
    of ``Base.metadata.create_all`` because ``Base.metadata`` also contains
    cognitive-substrate models that use JSONB (timeline, concepts, memory,
    loop, etc.) which SQLite cannot materialize. By creating tables one at
    a time, by name, we materialize ONLY the three the tests need.

    Scope is ``module`` so creation happens once per test session even
    though three integration tests request it. ``checkfirst=True`` makes
    the create idempotent across:
      - repeated runs against the same SQLite file
      - Postgres CI runs where alembic already created the table
      - parallel runs (worst case: one runner sees 'table exists' — benign)

    NOT ``autouse=True`` deliberately. Layers 1+2 in this same file must
    NOT trigger this fixture: they run without DATABASE_URL set, so
    ``engine`` points at the unreachable dev-default Postgres URL, and
    the ``checkfirst`` SELECT would raise OperationalError before any
    Layer-1/2 test runs. Explicit request via test parameter is the
    correct scope boundary — each integration test declares its DB
    dependency in its own signature.
    """
    from app.db.apikey_models import APIKey
    from app.db.database import engine
    from app.db.file_models import FileRecord
    from app.db.learning_models import FeedbackSample

    for model in (APIKey, FeedbackSample, FileRecord):
        model.__table__.create(bind=engine, checkfirst=True)
    yield


def test_integration_apikeys_create_persists_real_tenant(
    _ensure_integration_tables, client_for_tenant
):
    """POST /v1/apikeys/create with a JWT for 'ct_test_tenant_a' must persist
    the APIKey row with org_id='ct_test_tenant_a' (NOT 'org_youtab').

    Exercises the INLINE fix at app/apikeys/routes.py:68-69.
    """
    from app.apikeys.routes import active_key_owner
    from app.db.apikey_models import APIKey
    from app.db.database import SessionLocal
    from app.main import app

    client, _ = client_for_tenant("ct_test_tenant_a", "ct_user_alice")
    # This legacy test isolates tenant persistence; the live-session dependency
    # is exercised against real SQL rows in test_apikey_active_session_http.
    app.dependency_overrides[active_key_owner] = _fake_user("ct_test_tenant_a", "ct_user_alice")

    resp = client.post(
        "/v1/apikeys/create",
        json={"name": "ct_test_key_tenant_a", "scopes": ["chat:write"]},
    )
    assert resp.status_code == 200, f"create failed: {resp.text}"
    key_id = resp.json()["key_id"]

    with SessionLocal() as db:
        row = db.get(APIKey, key_id)
        try:
            assert row is not None, "APIKey row not persisted"
            assert row.org_id == "ct_test_tenant_a", (
                f"APIKey persisted with WRONG org_id={row.org_id!r} "
                f"(expected 'ct_test_tenant_a'). OWASP A01 BUG REGRESSED."
            )
            assert row.org_id != "org_youtab", "fell back to broken default"
            assert row.user_id == "ct_user_alice"
        finally:
            if row is not None:
                db.delete(row)
                db.commit()


def test_integration_learning_feedback_persists_real_tenant(
    _ensure_integration_tables, client_for_tenant
):
    """POST /v1/learning/feedback with a JWT for 'ct_test_tenant_c' must
    persist the FeedbackSample row with org_id='ct_test_tenant_c'.

    Exercises the INLINE fix at app/learning/routes.py:59-60.
    """
    from app.db.database import SessionLocal
    from app.db.learning_models import FeedbackSample

    client, _ = client_for_tenant("ct_test_tenant_c", "ct_user_carol")

    resp = client.post(
        "/v1/learning/feedback",
        json={
            "workspace_mode": "ask",
            "prompt": "ct test prompt for tenant isolation",
            "feedback": "positive",
        },
    )
    assert resp.status_code == 200, f"feedback failed: {resp.text}"
    feedback_id = resp.json()["feedback_id"]

    with SessionLocal() as db:
        row = db.get(FeedbackSample, feedback_id)
        try:
            assert row is not None, "FeedbackSample row not persisted"
            assert row.org_id == "ct_test_tenant_c"
            assert row.org_id != "org_youtab"
            assert row.user_id == "ct_user_carol"
        finally:
            if row is not None:
                db.delete(row)
                db.commit()


def test_integration_files_upload_persists_real_tenant_in_db_AND_filesystem(
    _ensure_integration_tables, client_for_tenant, tmp_path, monkeypatch
):
    """POST /v1/files/upload with a JWT for 'ct_test_tenant_files' must:

    (a) persist the FileRecord row with org_id='ct_test_tenant_files', AND
    (b) write the uploaded file to a filesystem path that lands under the
        REAL tenant's namespace (NOT 'org_youtab/' — the broken default).

    Exercises the INLINE fix at app/files/routes.py:35-36 AND the
    filesystem-path side effect: the route does
    ``os.path.join(UPLOAD_ROOT, org_id, safe_mode)`` — broken org_id meant
    files cross-tenant on disk.

    Uses ``monkeypatch`` to redirect ``UPLOAD_ROOT`` to a tmp_path so the
    test doesn't pollute /app/storage/uploads.
    """
    import app.files.routes as files_routes
    from app.db.database import SessionLocal
    from app.db.file_models import FileRecord

    monkeypatch.setattr(files_routes, "UPLOAD_ROOT", str(tmp_path))

    client, _ = client_for_tenant("ct_test_tenant_files", "ct_user_dave")

    file_bytes = b"ct_test_isolation_marker_payload_v1"
    resp = client.post(
        "/v1/files/upload",
        data={"workspace_mode": "ask"},
        files={
            "uploaded_file": (
                "ct_test_marker.txt",
                io.BytesIO(file_bytes),
                "text/plain",
            )
        },
    )
    assert resp.status_code == 200, f"upload failed: {resp.text}"
    file_id = resp.json()["file_id"]

    with SessionLocal() as db:
        row = db.get(FileRecord, file_id)
        try:
            # (a) DB row asserts real tenant.
            assert row is not None, "FileRecord row not persisted"
            assert (
                row.org_id == "ct_test_tenant_files"
            ), f"FileRecord persisted with WRONG org_id={row.org_id!r}"
            assert row.org_id != "org_youtab"
            assert row.user_id == "ct_user_dave"

            # (b) Filesystem path asserts real-tenant namespace.
            storage_path = Path(row.storage_path)
            assert storage_path.exists(), f"uploaded file missing on disk: {storage_path}"
            assert "ct_test_tenant_files" in storage_path.parts, (
                f"file written to wrong tenant namespace: {storage_path}. "
                f"Parts: {storage_path.parts}"
            )
            assert (
                "org_youtab" not in storage_path.parts
            ), f"file fell back to default tenant namespace: {storage_path}"
            # Content round-trips.
            assert storage_path.read_bytes() == file_bytes
        finally:
            if row is not None:
                db.delete(row)
                db.commit()
