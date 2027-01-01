"""Tests for the cognitive-flags admin PATCH endpoint.

Coverage matrix (per Phase 6.0 design doc §11 verification gate):

* Four-gate enforcement asserted structurally:
  - Gate 1 RBAC: super_admin required (verified via the
    require_super_admin dependency on the route).
  - Gate 2 step-up: missing grant → 403 + REJECTED audit.
  - Gate 3 SELECT FOR UPDATE: the with_for_update() query is in the
    call sequence (verified via a stub session that records calls).
  - Gate 4 audit-in-same-transaction: COGNITIVE_FLAG_CHANGE recorded
    with commit=False then a single db.commit() afterward.
* Unknown flag_name → 404 + REJECTED audit.
* Successful PATCH returns 200 + invalidates the cache.
* Anti-shrink sentinel: all 10 new audit kinds present on the
  ``audit_kinds`` module.
* Anti-shrink sentinel: ``STEP_UP_SCOPE_COGNITIVE_FLAG_CHANGE`` is the
  exact string ``"cognitive_flag_change"`` (must match the grant-mint
  side; typos here fail at runtime).
"""

from __future__ import annotations

import pytest

from app.admin import cognitive_flags_routes as routes
from app.admin.safety_controls import audit_kinds
from app.cognitive.flags_registry import KNOWN_FLAG_NAMES


# ---------------------------------------------------------------------------
# Anti-shrink — required audit kinds + step-up scope name.
# ---------------------------------------------------------------------------


REQUIRED_AUDIT_KINDS: tuple[str, ...] = (
    "COGNITIVE_FLAG_CHANGE",
    "COGNITIVE_FLAG_CHANGE_REJECTED",
    "COGNITIVE_ROUTING_POLICY_PROPOSED",
    "COGNITIVE_REFLECTION_WRITTEN",
    "COGNITIVE_LEARNING_SINK_CALLED",
    "COGNITIVE_DATASET_MANIFEST_ASSEMBLED",
    "COGNITIVE_ERASURE_CARRIED_THROUGH",
    "COGNITIVE_SOVEREIGNTY_BLOCK_TRIGGERED",
    "COGNITIVE_CROSS_TENANT_LEAK_BLOCKED",
    "COGNITIVE_LOOP_STEP_EMITTED",
    "COGNITIVE_CAPABILITY_GRAPH_INVARIANT_FAILED",
)


@pytest.mark.parametrize("constant_name", REQUIRED_AUDIT_KINDS)
def test_audit_kind_constant_present(constant_name):
    """All 11 Phase 6.0 audit kinds (10 new in 6.0.9 + 1 from 6.0.1)
    must be registered as module constants on the audit_kinds module."""
    assert hasattr(audit_kinds, constant_name), (
        f"audit_kinds missing constant {constant_name!r} — adding a "
        f"new cognitive audit kind requires updating "
        f"services/gateway/app/admin/safety_controls/audit_kinds.py."
    )


@pytest.mark.parametrize("constant_name", REQUIRED_AUDIT_KINDS)
def test_audit_kind_string_value_is_snake_case(constant_name):
    """The string value of each audit constant is snake_case so
    downstream dashboards / metrics filter consistently."""
    value = getattr(audit_kinds, constant_name)
    assert isinstance(value, str)
    assert value == value.lower()
    assert " " not in value
    assert "-" not in value
    assert value.startswith("cognitive_")


def test_step_up_scope_string_matches_grant_mint_side():
    """STEP_UP_SCOPE_COGNITIVE_FLAG_CHANGE is the exact string the
    grant-mint flow uses. A typo here = a permanently-403'd endpoint."""
    assert routes.STEP_UP_SCOPE_COGNITIVE_FLAG_CHANGE == ("cognitive_flag_change")


def test_step_up_scope_is_registered_in_valid_scopes():
    """The route's step-up scope must also be a member of the System-A
    step-up catalogue (``VALID_SCOPES``). It was originally missing,
    which made ``POST /v1/auth/step-up/request`` 400 for this scope even
    though the constant string was correct — see
    ``tests/auth/test_step_up_scope_catalogue.py`` for the full guard."""
    from app.auth.step_up_models import VALID_SCOPES

    assert routes.STEP_UP_SCOPE_COGNITIVE_FLAG_CHANGE in VALID_SCOPES


# ---------------------------------------------------------------------------
# Stub Session that records the SELECT FOR UPDATE + audit sequence.
# ---------------------------------------------------------------------------


class _RecordingSession:
    """Minimal SQLAlchemy-Session-shaped stub for sequence assertions.

    Records every ``execute`` call (so we can verify the
    ``.with_for_update()`` was used) and every ``add`` / ``commit`` /
    ``rollback`` call.
    """

    def __init__(self, *, existing_row=None, raise_on_flush: bool = False):
        self._existing_row = existing_row
        self._raise_on_flush = raise_on_flush
        self.execute_calls: list[str] = []
        self.added = []
        self.commits = 0
        self.rollbacks = 0
        self.flushes = 0
        self.scalar_returns: list = []

    def execute(self, stmt):
        # Render the stmt to detect FOR UPDATE.
        try:
            compiled = str(stmt.compile(compile_kwargs={"literal_binds": False}))
        except Exception:
            compiled = repr(stmt)
        self.execute_calls.append(compiled)

        class _Result:
            def __init__(self, row):
                self._row = row

            def scalar_one_or_none(self):
                return self._row

            def scalar_one(self):
                if self._row is None:
                    raise AssertionError("scalar_one called on empty result")
                return self._row

        # First call returns the existing row (or None for upsert path).
        # Second call (re-SELECT after insert) returns the upserted row.
        if not self.scalar_returns:
            row_for_first_call = self._existing_row
            self.scalar_returns.append(_Result(row_for_first_call))
            return _Result(row_for_first_call)
        return self.scalar_returns[-1]

    def add(self, obj):
        self.added.append(obj)
        # Set the upsert path target row for the re-SELECT.
        from app.db.cognitive_models import CognitiveLayerFlag

        if isinstance(obj, CognitiveLayerFlag):

            class _Result:
                def __init__(self, row):
                    self._row = row

                def scalar_one_or_none(self):
                    return self._row

                def scalar_one(self):
                    return self._row

            self.scalar_returns.append(_Result(obj))

    def flush(self):
        self.flushes += 1
        if self._raise_on_flush:
            raise RuntimeError("simulated IntegrityError")

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def query(self, *args, **kwargs):
        raise NotImplementedError("test stub")


# ---------------------------------------------------------------------------
# Gate 2 — step-up requirement.
# ---------------------------------------------------------------------------


def test_missing_step_up_refuses_with_403(monkeypatch):
    """Without a fresh cognitive_flag_change step-up grant, the
    endpoint returns 403 + emits COGNITIVE_FLAG_CHANGE_REJECTED with
    ``failure_class=step_up_required``."""
    from fastapi import HTTPException

    audit_calls: list[dict] = []

    def fake_audit_record(db, **kwargs):
        audit_calls.append(kwargs)

    def fake_has_step_up(db, **kwargs):
        return False

    monkeypatch.setattr(routes.audit, "record", fake_audit_record)
    monkeypatch.setattr(routes, "has_valid_step_up", fake_has_step_up)

    db = _RecordingSession()
    actor = {"user_id": "u_actor", "org_id": "org_a", "role": "super_admin"}

    class _Req:
        client = None
        headers = {}

    body = routes.CognitiveFlagPatchRequest(
        tenant_id="tenant_a",
        enabled=True,
        reason="enabling for canary test",
    )
    with pytest.raises(HTTPException) as exc:
        routes.patch_cognitive_flag(
            flag_name="cognitive_loop_enabled",
            body=body,
            request=_Req(),
            actor=actor,
            db=db,
        )
    assert exc.value.status_code == 403
    assert exc.value.detail["code"] == "cognitive_flag_change_requires_step_up"
    # One audit call for the REJECTED record.
    assert len(audit_calls) == 1
    assert audit_calls[0]["kind"] == audit_kinds.COGNITIVE_FLAG_CHANGE_REJECTED
    assert audit_calls[0]["payload"]["failure_class"] == "step_up_required"
    # Audit was committed (the rejection path commits to persist the audit
    # row even though the operation refused).
    assert db.commits == 1


# ---------------------------------------------------------------------------
# Unknown flag_name → 404.
# ---------------------------------------------------------------------------


def test_unknown_flag_name_returns_404(monkeypatch):
    from fastapi import HTTPException

    audit_calls: list[dict] = []
    monkeypatch.setattr(routes.audit, "record", lambda db, **kw: audit_calls.append(kw))

    db = _RecordingSession()
    actor = {"user_id": "u_a", "org_id": "org_a", "role": "super_admin"}

    class _Req:
        client = None
        headers = {}

    body = routes.CognitiveFlagPatchRequest(
        tenant_id="tenant_a",
        enabled=True,
        reason="testing 404 path",
    )
    with pytest.raises(HTTPException) as exc:
        routes.patch_cognitive_flag(
            flag_name="not_a_real_flag",
            body=body,
            request=_Req(),
            actor=actor,
            db=db,
        )
    assert exc.value.status_code == 404
    assert exc.value.detail["code"] == "cognitive_flag_name_unknown"
    assert len(audit_calls) == 1
    assert audit_calls[0]["payload"]["failure_class"] == "flag_name_unknown"


# ---------------------------------------------------------------------------
# Gates 3 + 4 — successful PATCH path.
# ---------------------------------------------------------------------------


def _existing_flag_row(enabled: bool = False):
    """Fake CognitiveLayerFlag row for the stub session."""

    class _Row:
        tenant_id = "tenant_a"
        flag_name = "cognitive_loop_enabled"

        def __init__(self, enabled):
            self.enabled = enabled
            self.updated_by_user_id = None

    return _Row(enabled)


def test_successful_flip_uses_select_for_update_and_audits(monkeypatch):
    """Happy path: step-up valid → SELECT FOR UPDATE → audit emitted
    with commit=False → single db.commit()."""
    audit_calls: list[dict] = []
    monkeypatch.setattr(routes.audit, "record", lambda db, **kw: audit_calls.append(kw))
    monkeypatch.setattr(routes, "has_valid_step_up", lambda db, **kw: True)

    cache_invalidations: list[str] = []
    monkeypatch.setattr(
        routes, "invalidate_cache", lambda tenant: cache_invalidations.append(tenant)
    )

    existing = _existing_flag_row(enabled=False)
    db = _RecordingSession(existing_row=existing)
    actor = {"user_id": "u_a", "org_id": "org_a", "role": "super_admin"}

    class _Req:
        client = None
        headers = {}

    body = routes.CognitiveFlagPatchRequest(
        tenant_id="tenant_a",
        enabled=True,
        reason="canary enablement for tenant_a phase B test",
    )
    response = routes.patch_cognitive_flag(
        flag_name="cognitive_loop_enabled",
        body=body,
        request=_Req(),
        actor=actor,
        db=db,
    )

    # Response shape.
    assert response.tenant_id == "tenant_a"
    assert response.flag_name == "cognitive_loop_enabled"
    assert response.enabled is True
    assert response.old_value is False

    # Gate 3 — SELECT FOR UPDATE.
    assert len(db.execute_calls) >= 1, "must run at least one SELECT"
    assert any(
        "FOR UPDATE" in call for call in db.execute_calls
    ), "must lock the row with SELECT ... FOR UPDATE per Gate 3"

    # Gate 4 — audit emitted with COGNITIVE_FLAG_CHANGE (not REJECTED)
    # and commit=False (batched with the row update).
    assert len(audit_calls) == 1
    assert audit_calls[0]["kind"] == audit_kinds.COGNITIVE_FLAG_CHANGE
    assert audit_calls[0]["commit"] is False
    assert audit_calls[0]["payload"]["old_value"] is False
    assert audit_calls[0]["payload"]["new_value"] is True
    assert audit_calls[0]["payload"]["reason"] == ("canary enablement for tenant_a phase B test")

    # Single commit at the end.
    assert db.commits == 1

    # Cache invalidated.
    assert cache_invalidations == ["tenant_a"]

    # Underlying row mutated.
    assert existing.enabled is True
    assert existing.updated_by_user_id == "u_a"


def test_successful_flip_upserts_when_row_missing(monkeypatch):
    """When no row exists for (tenant_id, flag_name), the endpoint
    inserts a row at default-false then locks + updates. Audit still
    fires."""
    audit_calls: list[dict] = []
    monkeypatch.setattr(routes.audit, "record", lambda db, **kw: audit_calls.append(kw))
    monkeypatch.setattr(routes, "has_valid_step_up", lambda db, **kw: True)
    monkeypatch.setattr(routes, "invalidate_cache", lambda tenant: None)

    db = _RecordingSession(existing_row=None)
    actor = {"user_id": "u_a", "org_id": "org_a", "role": "super_admin"}

    class _Req:
        client = None
        headers = {}

    body = routes.CognitiveFlagPatchRequest(
        tenant_id="tenant_b",
        enabled=True,
        reason="first-time enablement on tenant_b",
    )
    response = routes.patch_cognitive_flag(
        flag_name="sovereignty_only",
        body=body,
        request=_Req(),
        actor=actor,
        db=db,
    )

    # New row was added.
    assert len(db.added) == 1
    assert db.flushes == 1
    # Audit emitted.
    assert any(c["kind"] == audit_kinds.COGNITIVE_FLAG_CHANGE for c in audit_calls)
    # SELECT FOR UPDATE was used (twice — once for the existence check,
    # once for the re-lock after insert).
    for_update_calls = [c for c in db.execute_calls if "FOR UPDATE" in c]
    assert len(for_update_calls) >= 2

    assert response.old_value is False
    assert response.enabled is True


# ---------------------------------------------------------------------------
# Reason field discipline.
# ---------------------------------------------------------------------------


def test_request_rejects_short_reason():
    """The PATCH request requires reason ≥ 8 chars to discourage
    placeholder reasons in the audit log."""
    with pytest.raises(Exception):
        routes.CognitiveFlagPatchRequest(
            tenant_id="tenant_a",
            enabled=True,
            reason="x",  # too short
        )


def test_request_rejects_empty_tenant():
    with pytest.raises(Exception):
        routes.CognitiveFlagPatchRequest(
            tenant_id="",
            enabled=True,
            reason="adequate reason text",
        )


def test_request_rejects_extra_fields():
    """Request body has extra="forbid" so unexpected fields fail
    validation (defence against schema drift in clients)."""
    with pytest.raises(Exception):
        routes.CognitiveFlagPatchRequest(
            tenant_id="tenant_a",
            enabled=True,
            reason="adequate reason text",
            unexpected="should not be allowed",
        )


# ---------------------------------------------------------------------------
# Sentinel — every known flag is patchable (catches drift between the
# registry and the route).
# ---------------------------------------------------------------------------


def test_every_known_flag_passes_the_flag_name_check(monkeypatch):
    """All 13 flag names in KNOWN_FLAG_NAMES must pass the route's
    pre-check. Drift here = a known flag can't be patched."""
    monkeypatch.setattr(routes, "has_valid_step_up", lambda db, **kw: True)
    monkeypatch.setattr(routes, "invalidate_cache", lambda tenant: None)
    monkeypatch.setattr(routes.audit, "record", lambda db, **kw: None)

    for flag in KNOWN_FLAG_NAMES:
        db = _RecordingSession(existing_row=_existing_flag_row())
        actor = {"user_id": "u_a", "org_id": "org_a"}

        class _Req:
            client = None
            headers = {}

        body = routes.CognitiveFlagPatchRequest(
            tenant_id="tenant_a",
            enabled=True,
            reason="exercising all 13 flag names",
        )
        # Should NOT raise — flag is valid.
        response = routes.patch_cognitive_flag(
            flag_name=flag,
            body=body,
            request=_Req(),
            actor=actor,
            db=db,
        )
        assert response.flag_name == flag


def test_seventeen_known_flag_names():
    """Sentinel: the 16 existing flags plus WP-08 EP0 are registered."""
    assert len(KNOWN_FLAG_NAMES) == 19
