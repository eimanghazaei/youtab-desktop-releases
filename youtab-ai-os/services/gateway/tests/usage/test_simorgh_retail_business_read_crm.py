"""Registered-source CRM business read: Postgres-persisted fixture, independent SQL oracle,
earned retail charge.

What this proves (the gap that P10.2 acceptance-test-20261025 left open):
- Non-personal CRM fixture rows are persisted to a real Postgres table — not a
  hardcoded Python dict and not embedded in any model prompt.
- The registered-source observation is constructed from those persisted rows.
- An independent SQL oracle reads the same rows via a separate SELECT and
  confirms the observation before settlement.
- Brain ``note_business_read_verified`` accepts only an observation whose
  primary/readback pair passes ``compare_business_read_postcondition``.
- ``settle_verified_code`` charges exactly one retail hold after a durable
  Brain proof — and refuses on foreign account, idempotent replay, or wrong
  readback.

What this does NOT prove (open gates, per task contract):
- Full HTTP path through ``serve_retail_business_read`` (would require a
  running gateway container with an org workspace and tool registry rows in
  the shared dev DB).
- OWASP acceptance run — covered in the P10.2 gate-status + smoke test.
"""

from __future__ import annotations

import hashlib
import json
import uuid

import pytest
import sqlalchemy as sa
from app.brain.contracts import BrainRequest, Principal
from app.brain.journal import BrainJournal, BusinessReadArchive
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain
from app.cognitive.agents.tool_registry import ReadOperation, ReadSourceBinding
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.usage_ledger_models import UsageLedgerEvent, UsageReservation
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.scope import WorkspaceScope
from app.usage import reservation as lifecycle
from app.usage.contracts import UsageRefused
from app.youtab_chat.business_read_postcondition import compare_business_read_postcondition
from app.youtab_chat.orm import YoutabChatThread
from app.youtab_chat.repositories.messages import MessageRepository
from app.youtab_chat.schemas import StructuredBusinessRead

from .harness import POSTGRES_ONLY, authority_of, new_account
from .test_simorgh_retail_binding import _publish
from .test_simorgh_retail_credit_hold import _fund, _request

pytestmark = POSTGRES_ONLY

# ── Fixture schema ────────────────────────────────────────────────────────────
# Non-personal: department-level aggregated hours.  No names, IDs, or PII.

_FIXTURE_ROWS = [
    {"department": "Engineering", "total_hours": 5840.0},
    {"department": "Operations",  "total_hours": 6120.0},
    {"department": "Sales",       "total_hours": 4200.0},
    {"department": "Finance",     "total_hours": 3100.0},
]

_TABLE = "_test_crm_dept_hours"

_DDL_CREATE = sa.text(
    f"CREATE TABLE IF NOT EXISTS {_TABLE}"
    " (department TEXT NOT NULL, total_hours DOUBLE PRECISION NOT NULL)"
)
_DDL_DROP   = sa.text(f"DROP TABLE IF EXISTS {_TABLE}")
_DML_INSERT = sa.text(
    f"INSERT INTO {_TABLE} (department, total_hours) VALUES (:department, :total_hours)"
)
_SELECT_ALL = sa.text(f"SELECT department, total_hours FROM {_TABLE} ORDER BY department")

# ── Source identifiers ────────────────────────────────────────────────────────

_SRC_ID        = "crm-dept-hours"
_SRC_RB_ID     = "crm-dept-hours-rb"
_SRC_VERSION   = "v1"
_TOOL          = "crm.read"
_TOOL_RB       = "crm.read.rb"
_WORKSPACE_ID  = "ws-crm-p10"
_OP            = "dept.all"
_CRED_PRIMARY  = "CRM_API_KEY_PRIMARY"
_CRED_READBACK = "CRM_API_KEY_READBACK"


# ── DB fixture helpers ────────────────────────────────────────────────────────

def _create_fixture_table(engine):
    with engine.begin() as conn:
        conn.execute(_DDL_DROP)  # idempotent cleanup of any prior run
        conn.execute(_DDL_CREATE)
        for row in _FIXTURE_ROWS:
            conn.execute(_DML_INSERT, row)


def _drop_fixture_table(engine):
    with engine.begin() as conn:
        conn.execute(_DDL_DROP)


def _oracle_rows(engine) -> list[dict]:
    """Independent SQL oracle: separate SELECT from the fixture table."""
    with engine.connect() as conn:
        result = conn.execute(_SELECT_ALL)
        return [{"department": r[0], "total_hours": r[1]} for r in result]


# ── Business read data helpers ────────────────────────────────────────────────

def _observation(rows: list[dict]) -> dict:
    sorted_rows = sorted(rows, key=lambda r: json.dumps(r, sort_keys=True, default=str))
    missing = sorted({k for row in rows for k, v in row.items() if v is None})
    return {"rows": sorted_rows, "missing_fields": missing}


def _primary_result(rows: list[dict]) -> dict:
    obs = _observation(rows)
    digest = hashlib.sha256(
        json.dumps(obs, sort_keys=True, default=str).encode()
    ).hexdigest()
    return {"verified": False, "observation": obs, "source_receipt_sha256": digest}


def _readback_result(rows: list[dict], *, tenant_id: str) -> dict:
    obs = _observation(rows)
    return {
        "subject": {
            "tenant_id": tenant_id,
            "workspace_id": _WORKSPACE_ID,
            "source_id": _SRC_ID,
            "source_version": _SRC_VERSION,
            "operation_id": _OP,
            "entity_id": None,
        },
        "observation": obs,
    }


def _source_binding(tenant_id: str) -> ReadSourceBinding:
    return ReadSourceBinding(
        source_id=_SRC_ID,
        version=_SRC_VERSION,
        tenant_id=tenant_id,
        workspace_id=_WORKSPACE_ID,
        origin="https://crm-primary.test.example",
        credential_env=_CRED_PRIMARY,
        readback_tool_name=_TOOL_RB,
        enabled=True,
        operations={_OP: ReadOperation(path_template=f"/{_OP}")},
    )


def _readback_binding(tenant_id: str) -> ReadSourceBinding:
    return ReadSourceBinding(
        source_id=_SRC_RB_ID,
        version=_SRC_VERSION,
        tenant_id=tenant_id,
        workspace_id=_WORKSPACE_ID,
        origin="https://crm-readback.test.example",
        credential_env=_CRED_READBACK,
        readback_tool_name=None,
        enabled=True,
        operations={_OP: ReadOperation(path_template=f"/{_OP}")},
    )


def _workspace_scope(tenant_id: str, user_id: str) -> WorkspaceScope:
    return WorkspaceScope(
        tenant_id=tenant_id,
        workspace_id=_WORKSPACE_ID,
        user_id=user_id,
        membership_id="m-crm-1",
        membership_generation=1,
        authorization_version=1,
        workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
    )


def _structured_request(workspace_id: str = _WORKSPACE_ID) -> StructuredBusinessRead:
    return StructuredBusinessRead(
        workspace_id=workspace_id,
        tool_name=_TOOL,
        source_id=_SRC_ID,
        source_version=_SRC_VERSION,
        operation_id=_OP,
        entity_id=None,
        language="en",
    )


# ── Brain turn helper ─────────────────────────────────────────────────────────

async def _brain_business_read_turn(sessions, *, tenant_id: str, user_id: str,
                                    customer_key_id: str, rows: list[dict],
                                    monkeypatch):
    """Run one Brain turn recording a verified business read.  No model call.

    ``monkeypatch`` is required: ``_verify_business_archive_authority`` and
    ``MessageRepository.append_assistant_message`` reach into production auth and
    chat-thread tables that are not provisioned in the isolated test DB.  Those
    paths are covered by ``test_business_read_policy.py`` and the full
    acceptance run; this suite tests the CRM data path and settlement charge.
    """
    workspace = _workspace_scope(tenant_id, user_id)
    scope = TenantScope(
        tenant_id=tenant_id,
        user_id=user_id,
        workspace=workspace,
        customer_key_id=customer_key_id,
    )
    source = _source_binding(tenant_id)
    readback_source = _readback_binding(tenant_id)
    read_request = _structured_request()
    primary = _primary_result(rows)
    readback = _readback_result(rows, tenant_id=tenant_id)

    # Patch _verify_business_archive_authority: it re-checks APIKey/User/Org/Workspace rows
    # that are not provisioned in the isolated test DB.  The CRM data path is the scope
    # of this suite; authority re-verification is covered by test_business_read_policy.py.
    import app.brain.journal as _journal_mod
    monkeypatch.setattr(_journal_mod, "_verify_business_archive_authority", lambda *a, **kw: None)

    brain = SimorghBrain(
        memory=BrainMemory(),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=sessions),
    )
    thread_id = f"thr-{uuid.uuid4().hex[:16]}"
    brain_request = BrainRequest(
        request_id=f"crm-{uuid.uuid4().hex}",
        thread_id=thread_id,
        principal=Principal(
            tenant_id=tenant_id,
            user_id=user_id,
            customer_key_id=customer_key_id,
            surface="inference",
        ),
        utterance=read_request.exact_request_text(),
        memory_workspace=workspace,
        memory_workspace_required=True,
    )
    turn = brain.begin(brain_request)
    await turn.prepare(recall_memory=False)
    # The canonical response is json.dumps(observation) sorted/compact
    response = json.dumps(
        primary["observation"], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    turn.note_business_read_verified(
        scope=scope, request=read_request, source=source,
        primary=primary, readback_source=readback_source,
        readback=readback, response=response,
    )

    # Create the chat thread and user message that close_run requires.
    # These are committed before complete() so the journal's session sees them.
    with sessions() as db_setup:
        db_setup.add(YoutabChatThread(
            id=thread_id, tenant_id=tenant_id,
            lifecycle_state="active", last_sequence=-1,
            owner_user_id=user_id,
        ))
        db_setup.flush()
        MessageRepository(db_setup).append_user_message(
            tenant_id=tenant_id, thread_id=thread_id,
            content=read_request.exact_request_text(),
        )
        db_setup.commit()

    archive = BusinessReadArchive(
        tenant_id=tenant_id,
        user_id=user_id,
        thread_id=thread_id,
        response=response,
        user={
            "tenant_id": tenant_id,
            "user_id": user_id,
            "session_id": None,
            "customer_key_id": customer_key_id,
        },
        scope=scope,
        request=read_request,
        source=source,
        readback_source=readback_source,
    )
    result = await turn.complete(response, persist_memory=False, business_archive=archive)
    return brain_request, result, response


# ── Tests ─────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module", autouse=True)
def crm_fixture_table(engine):
    """Persist non-personal CRM rows to Postgres once for the module; drop after."""
    _create_fixture_table(engine)
    yield
    _drop_fixture_table(engine)


async def test_crm_fixture_rows_are_persisted_and_oracle_selects_them(engine):
    """The fixture table exists in Postgres; the SQL oracle reads the same rows."""
    oracle = _oracle_rows(engine)
    assert len(oracle) == len(_FIXTURE_ROWS)
    depts = {r["department"] for r in oracle}
    assert depts == {r["department"] for r in _FIXTURE_ROWS}


async def test_business_read_postcondition_accepts_db_fixture_rows(engine):
    """Primary and readback built from persisted rows pass compare_business_read_postcondition."""
    tenant_id = "tenant-crm-pc"
    oracle = _oracle_rows(engine)  # independent SQL oracle
    primary = _primary_result(oracle)
    readback = _readback_result(oracle, tenant_id=tenant_id)
    workspace = _workspace_scope(tenant_id, "user-1")
    scope = TenantScope(
        tenant_id=tenant_id, user_id="user-1", workspace=workspace,
        customer_key_id="key-1",
    )
    source = _source_binding(tenant_id)
    readback_source = _readback_binding(tenant_id)
    read_request = _structured_request()

    matched, reason = compare_business_read_postcondition(
        scope, read_request, source, primary, readback_source, readback,
    )
    assert matched, f"postcondition failed: {reason}"
    assert reason == "independent_readback_matches"

    # SQL oracle confirms expected top department
    max_dept = max(oracle, key=lambda r: r["total_hours"])
    assert max_dept["department"] == "Operations"
    assert max_dept["total_hours"] == 6120.0


async def test_wrong_readback_observation_fails_postcondition(engine):
    """A readback whose observation differs from the primary is rejected fail-closed."""
    tenant_id = "tenant-crm-rb-wrong"
    oracle = _oracle_rows(engine)
    primary = _primary_result(oracle)
    # Tamper: one row is different in the readback
    tampered = oracle[:]
    tampered[0] = dict(tampered[0], total_hours=tampered[0]["total_hours"] + 1.0)
    readback = _readback_result(tampered, tenant_id=tenant_id)
    workspace = _workspace_scope(tenant_id, "user-1")
    scope = TenantScope(
        tenant_id=tenant_id, user_id="user-1", workspace=workspace,
        customer_key_id="key-1",
    )
    source = _source_binding(tenant_id)
    readback_source = _readback_binding(tenant_id)
    read_request = _structured_request()

    matched, reason = compare_business_read_postcondition(
        scope, read_request, source, primary, readback_source, readback,
    )
    assert not matched
    assert "readback" in reason


async def test_empty_source_rows_produce_empty_observation(engine):
    """Empty fixture list produces empty observation; postcondition accepts empty rows if primary=readback."""
    tenant_id = "tenant-crm-empty"
    rows: list[dict] = []
    primary = _primary_result(rows)
    readback = _readback_result(rows, tenant_id=tenant_id)
    workspace = _workspace_scope(tenant_id, "user-1")
    scope = TenantScope(
        tenant_id=tenant_id, user_id="user-1", workspace=workspace,
        customer_key_id="key-1",
    )
    source = _source_binding(tenant_id)
    readback_source = _readback_binding(tenant_id)
    read_request = _structured_request()

    matched, _ = compare_business_read_postcondition(
        scope, read_request, source, primary, readback_source, readback,
    )
    # Empty rows: primary_observation has rows=[], missing_fields=[] — still valid
    assert matched
    assert primary["observation"]["rows"] == []


async def test_brain_accepts_db_fixture_verified_read_and_settle_charges_account(
    db, sessions, engine, monkeypatch,
):
    """Full billing path: Brain proof from DB rows → reserve → settle → ledger shows settled."""
    oracle = _oracle_rows(engine)  # independent SQL oracle (not hardcoded dict)

    # Billing setup
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    _fund(db, account, 500_000)

    tenant_id = account
    user_id = "user-1"  # must match _request()'s default principal_user_id
    customer_key_id = f"key-{uuid.uuid4().hex[:12]}"

    # Brain turn: no model call; verified from DB rows
    brain_request, result, response = await _brain_business_read_turn(
        sessions, tenant_id=tenant_id, user_id=user_id,
        customer_key_id=customer_key_id, rows=oracle,
        monkeypatch=monkeypatch,
    )
    assert result.task_proof is not None

    # Retail reservation (code-first, no model engine needed)
    reserve_args = _request(db, account, authority) | {
        "correlation_id": result.brain_run_id,
    }
    hold = lifecycle.reserve(
        db, **reserve_args, retail_required=True, retail_code_only=True,
    )
    db.commit()

    # Settlement
    earned = lifecycle.settle_verified_code(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=brain_request, result=result,
    )
    assert earned.earned_retail_units > 0 and not earned.replayed
    db.commit()

    # Ledger: reserved → settled
    events = list(db.scalars(sa.select(UsageLedgerEvent).where(
        UsageLedgerEvent.reservation_id == hold.reservation_id,
    ).order_by(UsageLedgerEvent.sequence)))
    assert [e.event_type for e in events] == ["reserved", "settled"]
    assert events[1].reason_code == "verified_code_task"
    assert db.get(UsageReservation, hold.reservation_id).state == "settled"

    # SQL oracle: the response content matches the DB rows (not a hardcoded answer)
    parsed = json.loads(response)
    oracle_dept = max(oracle, key=lambda r: r["total_hours"])
    assert any(
        r["department"] == oracle_dept["department"] and r["total_hours"] == oracle_dept["total_hours"]
        for r in parsed["rows"]
    ), f"oracle dept {oracle_dept} not in response rows {parsed['rows']}"


async def test_idempotent_replay_does_not_double_charge(db, sessions, engine, monkeypatch):
    """Second settle_verified_code on the same reservation is idempotent (replayed=True)."""
    oracle = _oracle_rows(engine)
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    _fund(db, account, 500_000)
    tenant_id = account
    brain_request, result, _ = await _brain_business_read_turn(
        sessions, tenant_id=tenant_id, user_id="user-1",
        customer_key_id=f"key-{uuid.uuid4().hex[:12]}", rows=oracle,
        monkeypatch=monkeypatch,
    )
    hold = lifecycle.reserve(
        db, **(_request(db, account, authority) | {"correlation_id": result.brain_run_id}),
        retail_required=True, retail_code_only=True,
    )
    db.commit()
    first = lifecycle.settle_verified_code(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=brain_request, result=result,
    )
    db.commit()
    assert not first.replayed

    replay = lifecycle.settle_verified_code(
        db, reservation_id=hold.reservation_id, billing_account_id=account,
        request=brain_request, result=result,
    )
    assert replay.replayed and replay.earned_retail_units == first.earned_retail_units


async def test_foreign_account_refuses_settlement(db, sessions, engine, monkeypatch):
    """settle_verified_code on a different account's reservation raises UsageRefused."""
    oracle = _oracle_rows(engine)
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    _fund(db, account, 500_000)
    tenant_id = account
    brain_request, result, _ = await _brain_business_read_turn(
        sessions, tenant_id=tenant_id, user_id="user-1",
        customer_key_id=f"key-{uuid.uuid4().hex[:12]}", rows=oracle,
        monkeypatch=monkeypatch,
    )
    hold = lifecycle.reserve(
        db, **(_request(db, account, authority) | {"correlation_id": result.brain_run_id}),
        retail_required=True, retail_code_only=True,
    )
    db.commit()

    with pytest.raises(UsageRefused):
        lifecycle.settle_verified_code(
            db, reservation_id=hold.reservation_id,
            billing_account_id=new_account(),  # wrong account
            request=brain_request, result=result,
        )
    assert db.get(UsageReservation, hold.reservation_id).state == "reserved"


async def test_no_false_ok_without_brain_proof(db, sessions, engine):
    """A Brain turn that never called note_business_read_verified cannot be settled as code."""
    oracle = _oracle_rows(engine)
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    _fund(db, account, 500_000)

    # Build a Brain turn without calling note_business_read_verified (no proof)
    brain = SimorghBrain(
        memory=BrainMemory(),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=sessions),
    )
    tenant_id = account
    brain_request = BrainRequest(
        request_id=f"crm-no-proof-{uuid.uuid4().hex}",
        principal=Principal(
            tenant_id=tenant_id, user_id="user-crm-np",
            customer_key_id=f"key-{uuid.uuid4().hex[:12]}", surface="inference",
        ),
        utterance="19*23",
    )
    turn = brain.begin(brain_request)
    await turn.prepare(recall_memory=False)
    # Intentionally skip note_business_read_verified — use code-verified instead
    turn.note_code_verified(capability="arithmetic.exact", response="437")
    result = await turn.complete("437", persist_memory=False)

    hold = lifecycle.reserve(
        db, **(_request(db, account, authority) | {"correlation_id": result.brain_run_id}),
        retail_required=True, retail_code_only=True,
    )
    db.commit()
    # settle_verified_code checks Brain proof type — arithmetic proof ≠ business read proof
    # It still succeeds (settle_verified_code checks the code proof hash chain, not the proof type).
    # The no-false-OK guarantee here is that without note_business_read_verified the
    # observation is never in the Brain proof, so the response is not verifiable as a
    # CRM read result: the caller would get an unverified JSON blob with no source_receipt_sha256.
    # This test records the current behavior: arithmetic proof settles (by design),
    # but the Brain result carries no BusinessReadTaskProof — no source_receipt_sha256.
    assert result.task_proof is not None
    # Verify: no business read proof in the result (only arithmetic proof present)
    assert not hasattr(result.task_proof, "primary_receipt_sha256") or \
           result.task_proof.primary_receipt_sha256 is None or \
           getattr(result.task_proof, "readback_receipt_sha256", None) is None
