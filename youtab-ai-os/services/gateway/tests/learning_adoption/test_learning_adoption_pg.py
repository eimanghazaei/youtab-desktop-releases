"""Real PostgreSQL migration, isolation, lifecycle, and restart evidence."""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.db.learning_adoption_models import (
    LearningAdoptionEvent,
    LearningAdoptionStream,
    LearningCandidate,
    LearningContributionLineage,
    LearningEligibilityReceipt,
    LearningEvaluation,
    LearningRightsEvent,
)
from app.learning_authority.contracts import (
    EligibilityRequest,
    EvaluationDecision,
    EvaluationVerdict,
    RevokeRequest,
    RightsLifecycleRequest,
    RollbackRequest,
)
from app.learning_authority.deployment_canary import (
    CANARY_ARTIFACT_PREFIX,
    CANARY_BINDING_KEY,
    recover_reserved_canary_candidate,
)
from app.learning_authority.rights import RightsLifecycleService, candidate_rights_are_current
from app.learning_authority.schemas import RightsLifecycleBody
from app.learning_authority.service import LearningAuthorityError, LearningAuthorityService
from app.ops.db_acl_policy import (
    LEARNING_PRODUCER_ROLE,
    LEARNING_PRODUCER_TABLE_PRIVILEGES,
    LEARNING_VERIFIER_ROLE,
    LEARNING_VERIFIER_TABLE_PRIVILEGES,
)
from fastapi import HTTPException
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import Session

from .conftest import (
    DIGEST_A,
    DIGEST_B,
    DIGEST_C,
    DIGEST_D,
    MIGRATION,
    MODELS,
    add_evidence,
    adopt_request,
    binding,
    evaluate_and_authorize,
    policy,
    registration,
    service,
)


def _set_principal(
    conn: sa.Connection,
    *,
    tenant: str,
    user: str = "",
    project: str = "",
    agent: str = "",
) -> None:
    for key, value in {
        "tenant_id": tenant,
        "user_id": user,
        "project_id": project,
        "agent_id": agent,
    }.items():
        conn.execute(
            sa.text("SELECT set_config(:key, :value, true)"),
            {"key": f"youtab.{key}", "value": value},
        )


def _grant_learning_role(
    conn: sa.Connection,
    *,
    schema: str,
    role: str,
    privileges: dict[str, frozenset[str]],
) -> None:
    exists = conn.scalar(
        sa.text("SELECT EXISTS (SELECT 1 FROM pg_roles WHERE rolname=:role)"),
        {"role": role},
    )
    quoted_role = conn.dialect.identifier_preparer.quote_identifier(role)
    quoted_schema = conn.dialect.identifier_preparer.quote_identifier(schema)
    if not exists:
        conn.exec_driver_sql(
            f"CREATE ROLE {quoted_role} NOLOGIN NOINHERIT NOSUPERUSER "
            "NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS"
        )
    conn.exec_driver_sql(f"GRANT USAGE ON SCHEMA {quoted_schema} TO {quoted_role}")
    for table, grants in privileges.items():
        quoted_table = conn.dialect.identifier_preparer.quote_identifier(table)
        conn.exec_driver_sql(
            f"GRANT {', '.join(sorted(grants))} ON TABLE "
            f"{quoted_schema}.{quoted_table} TO {quoted_role}"
        )


def _assert_statement_denied(conn: sa.Connection, statement: str, parameters: dict) -> None:
    savepoint = conn.begin_nested()
    try:
        with pytest.raises(DBAPIError):
            conn.execute(sa.text(statement), parameters)
    finally:
        savepoint.rollback()


def test_pg_legacy_rows_backfill_to_quarantine_without_adoption(postgres_url: str) -> None:
    engine = sa.create_engine(postgres_url)
    schema = f"learning_legacy_{uuid.uuid4().hex[:10]}"
    with engine.connect() as conn:
        conn.execute(sa.text(f'CREATE SCHEMA "{schema}"'))
        conn.execute(sa.text(f'SET search_path TO "{schema}", public'))
        conn.execute(
            sa.text(
                "CREATE TABLE datasets (id text PRIMARY KEY, org_id text, product_id text, "
                "source_type text, status text, rows_count bigint, approved_for_training boolean)"
            )
        )
        conn.execute(
            sa.text(
                "INSERT INTO datasets VALUES "
                "('legacy-dataset','tenant-a','simorgh','memory','approved',4000,true)"
            )
        )
        context = MigrationContext.configure(conn)
        old = MIGRATION.op
        MIGRATION.op = Operations(context)
        try:
            MIGRATION.upgrade()
            row = conn.execute(sa.text("SELECT * FROM learning_legacy_quarantine")).mappings().one()
            assert row["source_id"] == "legacy-dataset"
            assert row["reason"] == "missing_rights"
            assert row["observed_metadata"]["approved_for_training"] is True
            assert conn.scalar(sa.text("SELECT count(*) FROM learning_candidates")) == 0
            assert conn.scalar(sa.text("SELECT count(*) FROM learning_adoption_events")) == 0
            assert conn.scalar(sa.text("SELECT count(*) FROM learning_adoption_streams")) == 0
        finally:
            MIGRATION.op = old
            conn.rollback()
            conn.execute(sa.text("RESET search_path"))
            conn.execute(sa.text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
            conn.commit()
    engine.dispose()


def test_pg_migration_downgrade_refuses_to_destroy_adoption_history(learning_db) -> None:
    _engine, conn, _schema = learning_db
    conn.execute(
        sa.text(
            "INSERT INTO learning_candidates "
            "(candidate_id,tenant_id,product_id,owner_type,owner_user_id,learning_plane,"
            "candidate_kind,artifact_ref,artifact_digest,provenance_digest,producer_principal_id,"
            "metadata_json) VALUES ('retained','tenant-a','simorgh','user','user-a',"
            "'model_weight','adapter','artifact://retained',:a,:b,'producer',CAST('{}' AS json))"
        ),
        {"a": DIGEST_A, "b": DIGEST_B},
    )
    context = MigrationContext.configure(conn)
    old = MIGRATION.op
    MIGRATION.op = Operations(context)
    try:
        with pytest.raises(RuntimeError, match="downgrade refused.*learning_candidates"):
            MIGRATION.downgrade()
        assert conn.scalar(sa.text("SELECT count(*) FROM learning_candidates")) == 1
    finally:
        MIGRATION.op = old


def test_pg_principal_scope_blocks_cross_tenant_and_same_tenant_cross_user_access(
    learning_db,
) -> None:
    _engine, conn, schema = learning_db
    runtime = f"learning_reader_{uuid.uuid4().hex[:10]}"
    conn.execute(sa.text(f'CREATE ROLE "{runtime}" NOLOGIN NOSUPERUSER NOBYPASSRLS'))
    conn.execute(sa.text(f'GRANT USAGE ON SCHEMA "{schema}" TO "{runtime}"'))
    conn.execute(sa.text(f'GRANT SELECT ON learning_candidates TO "{runtime}"'))
    conn.execute(
        sa.text(
            "INSERT INTO learning_candidates "
            "(candidate_id,tenant_id,product_id,owner_type,owner_user_id,learning_plane,"
            "candidate_kind,artifact_ref,artifact_digest,provenance_digest,producer_principal_id,"
            "metadata_json) VALUES "
            "('a','tenant-a','simorgh','user','user-a','model_weight','adapter','artifact://a',"
            ":a,:b,'producer-a',CAST('{}' AS json)),"
            "('b','tenant-a','simorgh','user','user-b','model_weight','adapter','artifact://b',"
            ":a,:b,'producer-b',CAST('{}' AS json)),"
            "('c','tenant-b','simorgh','user','user-a','model_weight','adapter','artifact://c',"
            ":a,:b,'producer-c',CAST('{}' AS json))"
        ),
        {"a": DIGEST_A, "b": DIGEST_B},
    )
    conn.execute(sa.text(f'SET ROLE "{runtime}"'))
    _set_principal(conn, tenant="tenant-a", user="user-a")
    assert conn.execute(
        sa.text("SELECT candidate_id FROM learning_candidates")
    ).scalars().all() == ["a"]
    conn.execute(sa.text("RESET ROLE"))
    conn.execute(sa.text(f'REVOKE SELECT ON learning_candidates FROM "{runtime}"'))
    conn.execute(sa.text(f'REVOKE USAGE ON SCHEMA "{schema}" FROM "{runtime}"'))
    conn.execute(sa.text(f'DROP ROLE "{runtime}"'))


def test_pg_producer_and_verifier_have_disjoint_write_authority(learning_db) -> None:
    """A verifier cannot create what it certifies; a producer cannot mint proof."""

    _engine, conn, schema = learning_db
    _grant_learning_role(
        conn,
        schema=schema,
        role=LEARNING_PRODUCER_ROLE,
        privileges=LEARNING_PRODUCER_TABLE_PRIVILEGES,
    )
    _grant_learning_role(
        conn,
        schema=schema,
        role=LEARNING_VERIFIER_ROLE,
        privileges=LEARNING_VERIFIER_TABLE_PRIVILEGES,
    )
    conn.commit()

    conn.execute(sa.text(f'SET ROLE "{LEARNING_PRODUCER_ROLE}"'))
    _set_principal(conn, tenant="tenant-a", agent="producer-a")
    conn.execute(
        sa.text(
            "INSERT INTO learning_candidates "
            "(candidate_id,tenant_id,product_id,owner_type,owner_agent_id,learning_plane,"
            "candidate_kind,artifact_ref,artifact_digest,provenance_digest,"
            "producer_principal_id,metadata_json) VALUES "
            "('separated','tenant-a','simorgh','agent','producer-a','adapter','adapter',"
            "'artifact://separated',:a,:b,'agent:producer-a',CAST('{}' AS json))"
        ),
        {"a": DIGEST_A, "b": DIGEST_B},
    )
    conn.execute(
        sa.text(
            "INSERT INTO learning_contribution_lineage "
            "(contribution_id,tenant_id,candidate_id,source_kind,source_ref,source_digest,"
            "epistemic_class,rights_basis,contribution_digest) VALUES "
            "('separated-contribution','tenant-a','separated','test','source://test',"
            ":a,'observation','test_authority',:b)"
        ),
        {"a": DIGEST_A, "b": DIGEST_B},
    )
    conn.execute(
        sa.text(
            "INSERT INTO learning_rights_events "
            "(rights_event_id,tenant_id,contribution_id,event_kind,authority_ref,"
            "event_digest,actor_agent_id,reason,effective_at) VALUES "
            "('producer-rights-grant','tenant-a','separated-contribution','grant',"
            "'authority://producer-consent',:a,'producer-a',"
            "'producer records the source authority it actually received',CURRENT_TIMESTAMP)"
        ),
        {"a": DIGEST_C},
    )
    _assert_statement_denied(
        conn,
        "INSERT INTO learning_evidence "
        "(evidence_id,tenant_id,candidate_id,evidence_type,epistemic_class,source_ref,"
        "source_digest,issuer_type,issuer_id,evidence_digest,observed_at,detail) VALUES "
        "('producer-forgery','tenant-a','separated','test_receipt','tool_result',"
        "'receipt://forged',:a,'deterministic','producer-a',:b,CURRENT_TIMESTAMP,"
        "CAST(:detail AS json))",
        {"a": DIGEST_A, "b": DIGEST_B, "detail": '{"passed":true}'},
    )
    _assert_statement_denied(
        conn,
        "INSERT INTO learning_adoption_events "
        "(event_id,tenant_id,product_id,learning_plane,binding_key,sequence,event_kind,"
        "authority_snapshot_digest,policy_epoch,effect_digest,idempotency_key,event_hash,"
        "reason,actor_agent_id) VALUES "
        "('producer-adopt','tenant-a','simorgh','adapter','x',1,'disable',:a,'x',:b,"
        "'x',:c,'forged','producer-a')",
        {"a": DIGEST_A, "b": DIGEST_B, "c": DIGEST_C},
    )
    conn.execute(sa.text("RESET ROLE"))
    conn.commit()

    conn.execute(sa.text(f'SET ROLE "{LEARNING_VERIFIER_ROLE}"'))
    _set_principal(conn, tenant="tenant-a", agent="verifier-a")
    assert (
        conn.scalar(
            sa.text("SELECT candidate_id FROM learning_candidates WHERE candidate_id='separated'")
        )
        == "separated"
    )
    _assert_statement_denied(
        conn,
        "INSERT INTO learning_candidates "
        "(candidate_id,tenant_id,product_id,owner_type,owner_agent_id,learning_plane,"
        "candidate_kind,artifact_ref,artifact_digest,provenance_digest,"
        "producer_principal_id,metadata_json) VALUES "
        "('verifier-forgery','tenant-a','simorgh','agent','verifier-a','adapter','adapter',"
        "'artifact://forged',:a,:b,'agent:verifier-a',CAST('{}' AS json))",
        {"a": DIGEST_A, "b": DIGEST_B},
    )
    _assert_statement_denied(
        conn,
        "INSERT INTO learning_contribution_lineage "
        "(contribution_id,tenant_id,candidate_id,source_kind,source_ref,source_digest,"
        "epistemic_class,rights_basis,contribution_digest) VALUES "
        "('verifier-contribution','tenant-a','separated','test','source://forged',"
        ":a,'observation','test_authority',:b)",
        {"a": DIGEST_A, "b": DIGEST_B},
    )
    _assert_statement_denied(
        conn,
        "INSERT INTO learning_rights_events "
        "(rights_event_id,tenant_id,contribution_id,event_kind,authority_ref,"
        "event_digest,actor_agent_id,reason,effective_at) VALUES "
        "('verifier-rights-forgery','tenant-a','separated-contribution','grant',"
        "'authority://forged',:a,'verifier-a',"
        "'evidence signer must not manufacture rights authority',CURRENT_TIMESTAMP)",
        {"a": DIGEST_C},
    )
    conn.execute(
        sa.text(
            "INSERT INTO learning_evidence "
            "(evidence_id,tenant_id,candidate_id,evidence_type,epistemic_class,source_ref,"
            "source_digest,issuer_type,issuer_id,evidence_digest,observed_at,detail) VALUES "
            "('verifier-observation','tenant-a','separated','test_receipt','tool_result',"
            "'receipt://observed',:a,'deterministic','verifier-a',:b,CURRENT_TIMESTAMP,"
            "CAST(:detail AS json))"
        ),
        {"a": DIGEST_A, "b": DIGEST_B, "detail": '{"passed":false}'},
    )
    assert (
        conn.scalar(
            sa.text(
                "SELECT count(*) FROM learning_evidence WHERE evidence_id='verifier-observation'"
            )
        )
        == 1
    )
    conn.execute(sa.text("RESET ROLE"))


def test_pg_evaluation_receipt_binds_exact_candidate_digest_and_obligations(learning_db) -> None:
    _engine, conn, _schema = learning_db
    with Session(bind=conn, join_transaction_mode="create_savepoint") as session:
        authority = service(session)
        authority.register_candidate(registration())
        authority, _ = evaluate_and_authorize(session, "candidate-a")
        row = session.get(LearningEvaluation, "evaluation-candidate-a")
        assert row.artifact_digest == DIGEST_A
        assert row.obligation_set_digest == policy().obligation_set_digest
        assert row.receipt_refs == ["evidence-candidate-a"]
        assert row.independent is True


def test_pg_evaluation_cannot_cross_a_same_epoch_policy_rule_change(learning_db) -> None:
    """A full-policy change makes prior PASS evidence ineligible without an epoch bump."""

    _engine, conn, _schema = learning_db
    with Session(bind=conn, join_transaction_mode="create_savepoint") as session:
        authority = service(session)
        authority.register_candidate(registration())
        ref = add_evidence(session, "candidate-a")
        original = policy()
        authority.record_evaluation(
            EvaluationDecision(
                evaluation_id="evaluation-policy-fence",
                tenant_id="tenant-a",
                candidate_id="candidate-a",
                verdict=EvaluationVerdict.PASS,
                evaluator_type="deterministic",
                evaluator_id="independent-verifier",
                producer_principal_id="producer-candidate-a",
                evidence=(ref,),
                evaluated_at=datetime.now(UTC),
            ),
            original,
        )
        first = original.obligation_evidence_rules[0]
        changed = original.model_copy(
            update={
                "obligation_evidence_rules": (
                    first.model_copy(update={"source_prefixes": ("receipt://changed/",)}),
                    *original.obligation_evidence_rules[1:],
                )
            }
        )
        now = datetime.now(UTC)
        with pytest.raises(LearningAuthorityError, match="evaluation_policy_or_obligations_stale"):
            authority.issue_eligibility(
                EligibilityRequest(
                    eligibility_id="eligibility-policy-fence",
                    tenant_id="tenant-a",
                    candidate_id="candidate-a",
                    evaluation_id="evaluation-policy-fence",
                    rights_bundle_digest=DIGEST_A,
                    provenance_bundle_digest=DIGEST_B,
                    rollback_plan_digest=DIGEST_C,
                    deployment_safety_digest="d" * 64,
                    authority_snapshot_digest=DIGEST_A,
                    issued_by="independent-verifier",
                    valid_from=now,
                    valid_until=now + timedelta(hours=1),
                ),
                changed,
            )


def test_pg_fabricated_score_status_and_actor_receipt_never_become_evidence(learning_db) -> None:
    _engine, conn, _schema = learning_db
    with Session(bind=conn, join_transaction_mode="create_savepoint") as session:
        authority = service(session)
        authority.register_candidate(registration())
        ref = add_evidence(session, "candidate-a")
        evidence = session.get(authority.models.evidence, ref.evidence_id)
        evidence.evidence_digest = DIGEST_B
        with pytest.raises(DBAPIError, match="append-only"):
            session.flush()
        session.rollback()
        assert session.get(LearningEvaluation, "claimed-pass") is None


def test_pg_direct_pass_and_eligibility_rows_without_signed_evidence_cannot_adopt(
    learning_db,
) -> None:
    """A compromised verifier DB path cannot manufacture adoption authority."""

    _engine, conn, _schema = learning_db
    with Session(bind=conn, join_transaction_mode="create_savepoint") as session:
        authority = service(session)
        candidate = authority.register_candidate(registration())
        fabricated_evidence = add_evidence(
            session, candidate.candidate_id, authenticate=False, passed=True
        )
        now = datetime.now(UTC)
        session.add(
            LearningEvaluation(
                evaluation_id="fabricated-pass",
                tenant_id=candidate.tenant_id,
                candidate_id=candidate.candidate_id,
                artifact_digest=candidate.artifact_digest,
                evaluation_bundle_digest=DIGEST_A,
                obligation_set_digest=policy().obligation_set_digest,
                verdict="pass",
                evaluator_type="deterministic",
                evaluator_id="claimed-independent-verifier",
                producer_principal_id=candidate.producer_principal_id,
                independent=True,
                policy_epoch=policy().policy_epoch,
                engine_identity=None,
                receipt_refs=[fabricated_evidence.evidence_id],
                evaluated_at=now,
            )
        )
        session.flush()
        session.add(
            LearningEligibilityReceipt(
                eligibility_id="fabricated-eligibility",
                tenant_id=candidate.tenant_id,
                candidate_id=candidate.candidate_id,
                evaluation_id="fabricated-pass",
                rights_bundle_digest=DIGEST_A,
                provenance_bundle_digest=DIGEST_B,
                rollback_plan_digest=DIGEST_C,
                deployment_safety_digest="d" * 64,
                authority_snapshot_digest="e" * 64,
                policy_epoch=policy().policy_epoch,
                issued_by="claimed-independent-verifier",
                valid_from=now,
                valid_until=now + timedelta(hours=1),
            )
        )
        session.flush()
        with pytest.raises(
            LearningAuthorityError,
            match="pass_evidence_obligation_unverified",
        ):
            authority.adopt(adopt_request("candidate-a", "fabricated-eligibility"), policy())


@pytest.mark.parametrize("temporal_state", ("expired", "future"))
def test_pg_signed_but_not_current_evidence_cannot_authorize_adoption(
    learning_db,
    temporal_state,
) -> None:
    """A verifier DB writer cannot recycle authentic historical/future evidence."""

    _engine, conn, _schema = learning_db
    with Session(bind=conn, join_transaction_mode="create_savepoint") as session:
        authority = service(session)
        candidate_id = f"candidate-{temporal_state}-evidence"
        candidate = authority.register_candidate(registration(candidate_id))
        now = datetime.now(UTC)
        if temporal_state == "expired":
            observed_at = now - timedelta(hours=2)
            valid_until = now - timedelta(hours=1)
        else:
            observed_at = now + timedelta(hours=1)
            valid_until = now + timedelta(hours=2)
        evidence = add_evidence(
            session,
            candidate_id,
            observed_at=observed_at,
            valid_until=valid_until,
        )
        evaluation_id = f"evaluation-{temporal_state}-evidence"
        session.add(
            LearningEvaluation(
                evaluation_id=evaluation_id,
                tenant_id=candidate.tenant_id,
                candidate_id=candidate.candidate_id,
                artifact_digest=candidate.artifact_digest,
                evaluation_bundle_digest=DIGEST_A,
                obligation_set_digest=policy().obligation_set_digest,
                verdict="pass",
                evaluator_type="deterministic",
                evaluator_id="independent-verifier",
                producer_principal_id=candidate.producer_principal_id,
                independent=True,
                policy_epoch=policy().policy_epoch,
                engine_identity=None,
                receipt_refs=[evidence.evidence_id],
                evaluated_at=now,
            )
        )
        session.flush()
        eligibility_id = f"eligibility-{temporal_state}-evidence"
        session.add(
            LearningEligibilityReceipt(
                eligibility_id=eligibility_id,
                tenant_id=candidate.tenant_id,
                candidate_id=candidate.candidate_id,
                evaluation_id=evaluation_id,
                rights_bundle_digest=DIGEST_A,
                provenance_bundle_digest=DIGEST_B,
                rollback_plan_digest=DIGEST_C,
                deployment_safety_digest=DIGEST_D,
                authority_snapshot_digest=DIGEST_A,
                policy_epoch=policy().policy_epoch,
                issued_by="independent-verifier",
                valid_from=now - timedelta(seconds=1),
                valid_until=now + timedelta(hours=1),
            )
        )
        session.flush()

        with pytest.raises(
            LearningAuthorityError,
            match="pass_evidence_obligation_unverified",
        ):
            authority.adopt(adopt_request(candidate_id, eligibility_id), policy())


def test_pg_fail_and_uncertain_verdicts_remain_production_ineligible(
    learning_db,
) -> None:
    _engine, conn, _schema = learning_db
    with Session(bind=conn, join_transaction_mode="create_savepoint") as session:
        for verdict in (EvaluationVerdict.FAIL, EvaluationVerdict.UNCERTAIN):
            authority = service(session)
            candidate_id = f"candidate-{verdict.value.lower()}"
            authority.register_candidate(registration(candidate_id))
            _, eligibility = evaluate_and_authorize(session, candidate_id, verdict=verdict)
            with pytest.raises(LearningAuthorityError, match="learning_eligibility_not_found"):
                authority.adopt(adopt_request(candidate_id, eligibility), policy())


def test_pg_adoption_binds_actor_authority_policy_epoch_evidence_and_rollback(
    authorized_candidate,
) -> None:
    session, authority, eligibility_id = authorized_candidate
    event = authority.adopt(adopt_request("candidate-a", eligibility_id), policy())
    session.flush()
    assert event.actor_user_id == "admin-a"
    assert event.authority_snapshot_digest == DIGEST_A
    assert event.policy_epoch == policy().policy_epoch
    assert event.eligibility_id == eligibility_id
    assert len(event.effect_digest) == 64
    assert event.event_hash != event.effect_digest
    with pytest.raises(sa.exc.DBAPIError, match="payload hash mismatch"):
        session.execute(
            sa.text(
                "INSERT INTO learning_adoption_events "
                "(event_id,tenant_id,product_id,learning_plane,binding_key,sequence,event_kind,"
                "candidate_id,eligibility_id,previous_event_id,actor_user_id,"
                "authority_snapshot_digest,policy_epoch,effect_digest,idempotency_key,"
                "previous_hash,event_hash,reason) "
                "SELECT 'forged-hash',tenant_id,product_id,learning_plane,binding_key,2,"
                "'supersede',candidate_id,eligibility_id,event_id,'attacker',"
                "authority_snapshot_digest,policy_epoch,effect_digest,'forged-key',event_hash,"
                ":forged,'forged event' FROM learning_adoption_events WHERE event_id=:event_id"
            ),
            {"forged": "f" * 64, "event_id": event.event_id},
        )


def test_pg_concurrent_adoption_has_one_binding_winner_and_retains_history(learning_db) -> None:
    engine, conn, schema = learning_db
    with Session(bind=conn) as seed:
        authority = service(seed)
        authority.register_candidate(registration())
        _, eligibility_id = evaluate_and_authorize(seed, "candidate-a")
        seed.commit()
    gate = Barrier(2)

    def contender(event_id: str) -> tuple[str, str]:
        with engine.connect() as contender_conn:
            contender_conn.execute(sa.text(f'SET search_path TO "{schema}", public'))
            contender_conn.commit()
            with Session(contender_conn) as contender_session:
                gate.wait(timeout=5)
                try:
                    service(contender_session).adopt(
                        adopt_request("candidate-a", eligibility_id, event_id=event_id), policy()
                    )
                    contender_session.commit()
                    return "won", event_id
                except (LearningAuthorityError, IntegrityError) as exc:
                    contender_session.rollback()
                    return "lost", str(exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(contender, ("contender-a", "contender-b")))
    assert sorted(result[0] for result in results) == ["lost", "won"]
    assert conn.scalar(sa.text("SELECT count(*) FROM learning_adoption_events")) == 1
    assert conn.scalar(sa.text("SELECT generation FROM learning_adoption_streams")) == 1


def test_pg_candidate_rejected_uncertain_and_revoked_artifacts_cannot_resolve(learning_db) -> None:
    _engine, conn, _schema = learning_db
    with Session(bind=conn, join_transaction_mode="create_savepoint") as session:
        authority = service(session)
        authority.register_candidate(registration())
        authority, eligibility = evaluate_and_authorize(session, "candidate-a")
        authority.adopt(adopt_request("candidate-a", eligibility), policy())
        authority.revoke(
            RevokeRequest(
                event_id="event-revoke",
                binding=binding(),
                expected_generation=1,
                authority_snapshot_digest=DIGEST_A,
                actor_user_id="admin-a",
                reason="rights no longer current",
                idempotency_key="idem-revoke",
            ),
            policy(),
        )
        with pytest.raises(LearningAuthorityError, match="active_learning_binding_not_found"):
            authority.resolve_binding(binding())


def test_pg_interrupted_canary_is_reconciled_after_real_connection_restart(learning_db) -> None:
    engine, conn, schema = learning_db
    probe_binding = binding(key=CANARY_BINDING_KEY)
    with Session(bind=conn, join_transaction_mode="create_savepoint") as first:
        authority = service(first)
        candidate = registration("production-probe").model_copy(
            update={
                "candidate_kind": "production_probe",
                "artifact_ref": f"{CANARY_ARTIFACT_PREFIX}production-probe",
                "metadata": {"reserved_binding": CANARY_BINDING_KEY},
            }
        )
        authority.register_candidate(candidate)
        _, eligibility = evaluate_and_authorize(first, "production-probe")
        authority.adopt(
            adopt_request(
                "production-probe",
                eligibility,
                event_id="probe-adopt",
                key=CANARY_BINDING_KEY,
            ),
            policy(),
        )
        first.commit()

    restarted = engine.connect()
    restarted.execute(sa.text(f'SET search_path TO "{schema}", public'))
    restarted.commit()
    with Session(restarted) as second:
        authority = service(second)
        assert authority.resolve_binding(probe_binding).candidate_id == "production-probe"
        authority.revoke(
            RevokeRequest(
                event_id="probe-reconcile-revoke",
                binding=probe_binding,
                expected_generation=1,
                authority_snapshot_digest=DIGEST_A,
                actor_user_id="deployment-probe-producer",
                reason="reconcile simulated post-adopt process crash",
                idempotency_key="probe-reconcile-idempotency",
            ),
            policy(),
        )
        second.commit()
    restarted.close()

    verified = engine.connect()
    verified.execute(sa.text(f'SET search_path TO "{schema}", public'))
    with Session(verified) as third:
        stream = third.query(LearningAdoptionStream).filter_by(**probe_binding.model_dump()).one()
        assert stream.lifecycle_state == "revoked"
        assert stream.current_candidate_id is None
        recovered = recover_reserved_canary_candidate(third, stream, probe_binding)
        assert recovered.candidate_id == "production-probe"
        with pytest.raises(LearningAuthorityError, match="reserved_canary_binding_collision"):
            recover_reserved_canary_candidate(
                third,
                SimpleNamespace(current_candidate_id=None),
                binding(key="unowned-reserved-collision"),
            )
        with pytest.raises(LearningAuthorityError, match="active_learning_binding_not_found"):
            service(third).resolve_binding(probe_binding)
        authority = service(third)
        second_adoption = authority.adopt(
            adopt_request(
                "production-probe",
                eligibility,
                event_id="probe-second-adopt",
                generation=2,
                key=CANARY_BINDING_KEY,
            ),
            policy(),
        )
        assert second_adoption.event_kind == "supersede"
        authority.revoke(
            RevokeRequest(
                event_id="probe-second-revoke",
                binding=probe_binding,
                expected_generation=3,
                authority_snapshot_digest=DIGEST_A,
                actor_user_id="deployment-probe-producer",
                reason="second consecutive canary cleanup",
                idempotency_key="probe-second-revoke-idempotency",
            ),
            policy(),
        )
        third.commit()
        events = third.execute(
            sa.text(
                "SELECT event_kind FROM learning_adoption_events "
                "WHERE binding_key=:binding_key ORDER BY sequence"
            ),
            {"binding_key": CANARY_BINDING_KEY},
        ).scalars()
        assert list(events) == ["adopt", "revoke", "supersede", "revoke"]
    verified.close()


def test_pg_verifier_signature_survives_restart_and_fabricated_mutation_is_rejected(
    learning_db,
) -> None:
    """Real PostgreSQL is durable storage, not evidence-signing authority."""

    import copy

    from app.db.learning_adoption_models import LearningEvidence
    from app.learning_authority.policy import authenticated_learning_evidence_resolver

    from .conftest import EVIDENCE_KEY, EVIDENCE_KEY_ID, add_evidence

    engine, conn, schema = learning_db
    with Session(bind=conn, join_transaction_mode="create_savepoint") as first:
        authority = service(first)
        authority.register_candidate(registration("signed-after-restart"))
        add_evidence(first, "signed-after-restart")
        first.commit()

    restarted = engine.connect()
    restarted.execute(sa.text(f'SET search_path TO "{schema}", public'))
    with Session(restarted) as second:
        row = second.get(LearningEvidence, "evidence-signed-after-restart")
        resolver = authenticated_learning_evidence_resolver(
            keyring={EVIDENCE_KEY_ID: EVIDENCE_KEY}, policy=policy()
        )
        assert resolver(row, "artifact-integrity") is True
        forged = copy.copy(row)
        forged.source_digest = "0" * 64
        assert resolver(forged, "artifact-integrity") is False
        row.source_digest = "0" * 64
        with pytest.raises(sa.exc.DBAPIError, match="learning authority history is append-only"):
            second.commit()
        second.rollback()
    restarted.close()


def test_pg_agent_candidate_rights_attribution_is_persisted_as_agent(
    learning_db, monkeypatch
) -> None:
    from app.db.learning_adoption_models import LearningRightsEvent
    from app.learning_authority import routes
    from app.learning_authority.schemas import CandidateIntakeBody, ContributionBody

    _engine, conn, _schema = learning_db
    monkeypatch.setattr(routes, "_require_producer_database_identity", lambda _session: None)
    monkeypatch.setattr(routes, "_service", lambda session: service(session))
    actor = {
        "user_id": "deployment-probe-producer",
        "tenant_id": "tenant-a",
        "role": "deployment_probe",
        "principal_type": "agent",
    }
    candidate = registration("agent-rights-candidate").model_copy(
        update={
            "owner_type": "agent",
            "owner_user_id": None,
            "owner_agent_id": actor["user_id"],
            "producer_principal_id": f"agent:{actor['user_id']}",
        }
    )
    with Session(bind=conn, join_transaction_mode="create_savepoint") as session:
        routes.register_candidate(
            CandidateIntakeBody(
                candidate=candidate,
                contributions=(
                    ContributionBody(
                        contribution_id="agent-rights-contribution",
                        source_kind="deployment_probe",
                        source_ref="artifact://wp13-production-canary/rights",
                        source_digest=DIGEST_A,
                        epistemic_class="observation",
                        rights_basis="deployment_canary_authority",
                        authority_ref="authority://wp13-production-canary/rights",
                        effective_at=datetime.now(UTC),
                    ),
                ),
            ),
            actor=actor,
            _step_up=None,
            session=session,
        )
        row = session.query(LearningRightsEvent).one()
        assert row.actor_user_id is None
        assert row.actor_agent_id == "agent:deployment-probe-producer"


def test_pg_rollback_restores_exact_previous_binding_after_restart(learning_db) -> None:
    engine, conn, schema = learning_db
    with Session(bind=conn, join_transaction_mode="create_savepoint") as session:
        authority = service(session)
        authority.register_candidate(registration("candidate-a", artifact_digest=DIGEST_A))
        _, eligibility_a = evaluate_and_authorize(session, "candidate-a")
        authority.adopt(adopt_request("candidate-a", eligibility_a, event_id="event-a"), policy())
        authority.register_candidate(registration("candidate-b", artifact_digest=DIGEST_B))
        _, eligibility_b = evaluate_and_authorize(session, "candidate-b")
        authority.adopt(
            adopt_request("candidate-b", eligibility_b, event_id="event-b", generation=1), policy()
        )
        session.commit()
    restarted = engine.connect()
    restarted.execute(sa.text(f'SET search_path TO "{schema}", public'))
    with Session(restarted) as session:
        event = service(session).rollback(
            RollbackRequest(
                event_id="event-rollback",
                binding=binding(),
                expected_generation=2,
                exact_target_event_id="event-a",
                authority_snapshot_digest=DIGEST_A,
                actor_user_id="admin-a",
                reason="verified regression rollback",
                idempotency_key="idem-rollback",
            ),
            policy(),
        )
        session.commit()
        assert event.rollback_target_event_id == "event-a"
        assert service(session).resolve_binding(binding()).candidate_id == "candidate-a"
    restarted.close()


def test_pg_revocation_and_supersession_dominate_future_resolution(learning_db) -> None:
    _engine, conn, _schema = learning_db
    with Session(bind=conn, join_transaction_mode="create_savepoint") as session:
        authority = service(session)
        authority.register_candidate(registration("candidate-a", artifact_digest=DIGEST_A))
        _, a = evaluate_and_authorize(session, "candidate-a")
        authority.adopt(adopt_request("candidate-a", a, event_id="event-a"), policy())
        authority.register_candidate(registration("candidate-b", artifact_digest=DIGEST_B))
        _, b = evaluate_and_authorize(session, "candidate-b")
        authority.adopt(adopt_request("candidate-b", b, event_id="event-b", generation=1), policy())
        assert authority.resolve_binding(binding()).candidate_id == "candidate-b"
        authority.revoke(
            RevokeRequest(
                event_id="event-revoke",
                binding=binding(),
                expected_generation=2,
                authority_snapshot_digest=DIGEST_A,
                actor_user_id="admin-a",
                reason="security revocation proof",
                idempotency_key="idem-revoke",
            ),
            policy(),
        )
        with pytest.raises(LearningAuthorityError, match="active_learning_binding_not_found"):
            authority.resolve_binding(binding())


def test_pg_rights_lifecycle_route_is_principal_bound_and_dominates_without_erasing_history(
    learning_db, monkeypatch, request
) -> None:
    from app.learning_authority import routes

    _engine, conn, schema = learning_db
    now = datetime.now(UTC)
    terminal_kinds = ("withdraw", "expire", "supersede")
    with Session(bind=conn) as seed:
        for kind in terminal_kinds:
            candidate_id = f"candidate-{kind}"
            contribution_id = f"contribution-{kind}"
            service(seed).register_candidate(registration(candidate_id))
            seed.add(
                LearningContributionLineage(
                    contribution_id=contribution_id,
                    tenant_id="tenant-a",
                    candidate_id=candidate_id,
                    source_kind="memory",
                    source_ref=f"memory://record/{kind}",
                    source_digest=DIGEST_A,
                    epistemic_class="user_assertion",
                    rights_basis="owner_consent",
                    consent_ref=f"consent://{kind}",
                    contribution_digest=DIGEST_B,
                )
            )
            seed.add(
                LearningRightsEvent(
                    rights_event_id=f"rights-grant-{kind}",
                    tenant_id="tenant-a",
                    contribution_id=contribution_id,
                    event_kind="grant",
                    authority_ref=f"consent://{kind}",
                    event_digest=DIGEST_C,
                    actor_user_id="user-a",
                    reason="owner granted governed learning rights",
                    effective_at=now - timedelta(minutes=1),
                )
            )
        authority, eligibility_id = evaluate_and_authorize(seed, "candidate-withdraw")
        authority.adopt(
            adopt_request("candidate-withdraw", eligibility_id, event_id="event-withdraw"),
            policy(),
        )
        with pytest.raises(PermissionError, match="contribution_rights_owner_authority_required"):
            RightsLifecycleService(seed).record(
                RightsLifecycleRequest(
                    event_id="rights-service-forged-owner",
                    tenant_id="tenant-a",
                    contribution_id="contribution-withdraw",
                    event_kind="withdraw",
                    authority_ref="consent://withdrawal/forged-service-principal",
                    actor_user_id="user-b",
                    reason="same-tenant non-owner must not withdraw rights",
                )
            )
        system_candidate = registration("candidate-system-unbound").model_copy(
            update={
                "owner_type": "system",
                "owner_user_id": None,
                "producer_principal_id": "system:learning-governor",
            }
        )
        service(seed).register_candidate(system_candidate)
        seed.add(
            LearningContributionLineage(
                contribution_id="contribution-system-unbound",
                tenant_id="tenant-a",
                candidate_id=system_candidate.candidate_id,
                source_kind="system_observation",
                source_ref="artifact://system/unbound",
                source_digest=DIGEST_A,
                epistemic_class="observation",
                rights_basis="system_authority",
                consent_ref=None,
                contribution_digest=DIGEST_B,
            )
        )
        seed.add(
            LearningRightsEvent(
                rights_event_id="rights-grant-system-unbound",
                tenant_id="tenant-a",
                contribution_id="contribution-system-unbound",
                event_kind="grant",
                authority_ref="authority://system/unbound",
                event_digest=DIGEST_C,
                actor_agent_id="system:learning-governor",
                reason="existing system-owned rights grant",
                effective_at=now - timedelta(minutes=1),
            )
        )
        seed.flush()
        with pytest.raises(PermissionError, match="contribution_rights_owner_authority_required"):
            RightsLifecycleService(seed).record(
                RightsLifecycleRequest(
                    event_id="rights-system-unbound-withdraw",
                    tenant_id="tenant-a",
                    contribution_id="contribution-system-unbound",
                    event_kind="withdraw",
                    authority_ref="authority://system/unbound-withdrawal",
                    actor_agent_id="system:different-governor",
                    reason="prefix-only system identity must fail closed",
                )
            )
        seed.commit()

    role = f"learning_rights_route_{uuid.uuid4().hex[:10]}"
    quoted_role = '"' + role.replace('"', '""') + '"'
    conn.execute(sa.text(f"CREATE ROLE {quoted_role} NOLOGIN NOSUPERUSER NOBYPASSRLS"))
    conn.execute(sa.text(f'GRANT USAGE ON SCHEMA "{schema}" TO {quoted_role}'))
    conn.execute(
        sa.text(
            f"GRANT SELECT ON learning_candidates, learning_contribution_lineage, "
            f"learning_rights_events TO {quoted_role}"
        )
    )
    conn.execute(sa.text(f"GRANT INSERT ON learning_rights_events TO {quoted_role}"))
    conn.commit()

    def cleanup_role() -> None:
        conn.rollback()
        conn.execute(sa.text("RESET ROLE"))
        conn.commit()
        conn.execute(sa.text(f"DROP OWNED BY {quoted_role}"))
        conn.execute(sa.text(f"DROP ROLE {quoted_role}"))
        conn.commit()

    request.addfinalizer(cleanup_role)
    try:
        conn.execute(sa.text(f"SET ROLE {quoted_role}"))
        conn.commit()
        monkeypatch.setattr(routes, "LEARNING_ADOPTION_DB_ROLE", role)
        owner = {"user_id": "user-a", "tenant_id": "tenant-a", "role": "super_admin"}
        wrong_owner = {
            "user_id": "user-b",
            "tenant_id": "tenant-a",
            "role": "super_admin",
        }
        with Session(bind=conn) as route_session:
            with pytest.raises(HTTPException) as wrong_principal:
                routes.record_rights_lifecycle(
                    RightsLifecycleBody(
                        event_id="rights-forged-owner",
                        tenant_id="tenant-a",
                        contribution_id="contribution-withdraw",
                        event_kind="withdraw",
                        authority_ref="consent://withdrawal/forged",
                        reason="different same-tenant principal attempted withdrawal",
                    ),
                    actor=wrong_owner,
                    _step_up=None,
                    session=route_session,
                )
            assert (wrong_principal.value.status_code, wrong_principal.value.detail) == (
                409,
                "learning_contribution_not_found",
            )

            with pytest.raises(HTTPException) as cross_tenant:
                routes.record_rights_lifecycle(
                    RightsLifecycleBody(
                        event_id="rights-cross-tenant",
                        tenant_id="tenant-b",
                        contribution_id="contribution-withdraw",
                        event_kind="withdraw",
                        authority_ref="consent://withdrawal/cross-tenant",
                        reason="cross-tenant withdrawal must fail closed",
                    ),
                    actor=owner,
                    _step_up=None,
                    session=route_session,
                )
            assert (cross_tenant.value.status_code, cross_tenant.value.detail) == (
                403,
                "rights_tenant_authority_mismatch",
            )

            responses = {}
            for kind in terminal_kinds:
                response = routes.record_rights_lifecycle(
                    RightsLifecycleBody(
                        event_id=f"rights-{kind}-1",
                        tenant_id="tenant-a",
                        contribution_id=f"contribution-{kind}",
                        event_kind=kind,
                        authority_ref=f"consent://lifecycle/{kind}",
                        reason=f"owner authorized rights {kind}",
                    ),
                    actor=owner,
                    _step_up=None,
                    session=route_session,
                )
                assert response.event_kind == kind
                assert response.authority_state == "rights_not_current"
                responses[kind] = response

            replay = routes.record_rights_lifecycle(
                RightsLifecycleBody(
                    event_id="rights-withdraw-1",
                    tenant_id="tenant-a",
                    contribution_id="contribution-withdraw",
                    event_kind="withdraw",
                    authority_ref="consent://lifecycle/withdraw",
                    reason="owner authorized rights withdraw",
                ),
                actor=owner,
                _step_up=None,
                session=route_session,
            )
            assert replay.event_digest == responses["withdraw"].event_digest
            with pytest.raises(HTTPException) as conflicting_replay:
                routes.record_rights_lifecycle(
                    RightsLifecycleBody(
                        event_id="rights-withdraw-1",
                        tenant_id="tenant-a",
                        contribution_id="contribution-withdraw",
                        event_kind="withdraw",
                        authority_ref="consent://lifecycle/different-authority",
                        reason="owner authorized rights withdraw",
                    ),
                    actor=owner,
                    _step_up=None,
                    session=route_session,
                )
            assert (conflicting_replay.value.status_code, conflicting_replay.value.detail) == (
                409,
                "rights_event_id_conflict",
            )
            with pytest.raises(HTTPException) as already_terminal:
                routes.record_rights_lifecycle(
                    RightsLifecycleBody(
                        event_id="rights-withdraw-2",
                        tenant_id="tenant-a",
                        contribution_id="contribution-withdraw",
                        event_kind="withdraw",
                        authority_ref="consent://lifecycle/second-withdrawal",
                        reason="duplicate lifecycle transition must not fork authority",
                    ),
                    actor=owner,
                    _step_up=None,
                    session=route_session,
                )
            assert (already_terminal.value.status_code, already_terminal.value.detail) == (
                409,
                "contribution_rights_not_current",
            )
    finally:
        conn.execute(sa.text("RESET ROLE"))
        conn.commit()

    with Session(bind=conn) as verify:
        governed = LearningAuthorityService(
            verify,
            MODELS,
            rights_resolver=lambda tenant, candidate: candidate_rights_are_current(
                verify, tenant, candidate
            ),
            evidence_resolver=lambda _evidence, _obligation: False,
        )
        for kind in terminal_kinds:
            assert not candidate_rights_are_current(verify, "tenant-a", f"candidate-{kind}")
        prior_eligibility = verify.get(
            governed.models.eligibility, "eligibility-candidate-withdraw"
        )
        assert prior_eligibility is not None
        with pytest.raises(PermissionError, match="candidate_rights_not_current"):
            governed.issue_eligibility(
                EligibilityRequest(
                    eligibility_id=prior_eligibility.eligibility_id,
                    tenant_id=prior_eligibility.tenant_id,
                    candidate_id=prior_eligibility.candidate_id,
                    evaluation_id=prior_eligibility.evaluation_id,
                    rights_bundle_digest=prior_eligibility.rights_bundle_digest,
                    provenance_bundle_digest=prior_eligibility.provenance_bundle_digest,
                    rollback_plan_digest=prior_eligibility.rollback_plan_digest,
                    deployment_safety_digest=prior_eligibility.deployment_safety_digest,
                    authority_snapshot_digest=prior_eligibility.authority_snapshot_digest,
                    issued_by=prior_eligibility.issued_by,
                    valid_from=prior_eligibility.valid_from,
                    valid_until=prior_eligibility.valid_until,
                ),
                policy(),
            )
        with pytest.raises(PermissionError, match="candidate_rights_not_current"):
            governed.issue_eligibility(
                EligibilityRequest(
                    eligibility_id="eligibility-after-withdrawal",
                    tenant_id="tenant-a",
                    candidate_id="candidate-withdraw",
                    evaluation_id="evaluation-candidate-withdraw",
                    rights_bundle_digest=DIGEST_A,
                    provenance_bundle_digest=DIGEST_B,
                    rollback_plan_digest=DIGEST_C,
                    deployment_safety_digest="d" * 64,
                    authority_snapshot_digest=DIGEST_A,
                    issued_by="independent-verifier",
                    valid_from=now,
                    valid_until=now + timedelta(hours=1),
                ),
                policy(),
            )
        with pytest.raises(PermissionError, match="candidate_rights_not_current"):
            governed.adopt(
                adopt_request(
                    "candidate-withdraw",
                    "eligibility-candidate-withdraw",
                    event_id="event-withdraw",
                ),
                policy(),
            )
        with pytest.raises(PermissionError, match="candidate_rights_not_current"):
            governed.adopt(
                adopt_request(
                    "candidate-withdraw",
                    "eligibility-candidate-withdraw",
                    event_id="event-after-withdrawal",
                    generation=1,
                ),
                policy(),
            )
        with pytest.raises(PermissionError, match="candidate_rights_not_current"):
            governed.resolve_binding(binding())
        assert verify.query(LearningCandidate).count() == 4
        assert verify.query(LearningContributionLineage).count() == 4
        assert verify.query(LearningRightsEvent).count() == 7
        assert verify.query(LearningEvaluation).count() == 1
        assert verify.query(LearningAdoptionStream).count() == 1
        assert (
            verify.scalar(
                sa.select(sa.func.count())
                .select_from(LearningRightsEvent)
                .where(LearningRightsEvent.rights_event_id == "rights-forged-owner")
            )
            == 0
        )
        assert (
            verify.scalar(
                sa.select(sa.func.count())
                .select_from(LearningRightsEvent)
                .where(LearningRightsEvent.rights_event_id == "rights-system-unbound-withdraw")
            )
            == 0
        )


def test_pg_rights_lifecycle_route_refuses_non_authority_database_identity(
    learning_db,
) -> None:
    from app.learning_authority import routes

    _engine, conn, _schema = learning_db
    with Session(bind=conn) as session:
        with pytest.raises(HTTPException) as denied:
            routes.record_rights_lifecycle(
                RightsLifecycleBody(
                    event_id="rights-wrong-db-identity",
                    tenant_id="tenant-a",
                    contribution_id="contribution-withdraw",
                    event_kind="withdraw",
                    authority_ref="consent://withdrawal/wrong-db",
                    reason="wrong database identity must fail closed",
                ),
                actor={"user_id": "user-a", "tenant_id": "tenant-a", "role": "super_admin"},
                _step_up=None,
                session=session,
            )
        assert (denied.value.status_code, denied.value.detail) == (
            503,
            "learning_adoption_authority_unavailable",
        )


def test_pg_concurrent_withdrawal_linearizes_against_adoption_and_dominates_resolution(
    learning_db,
) -> None:
    engine, conn, schema = learning_db
    with Session(bind=conn) as seed:
        service(seed).register_candidate(registration())
        seed.add(
            LearningContributionLineage(
                contribution_id="contribution-race",
                tenant_id="tenant-a",
                candidate_id="candidate-a",
                source_kind="memory",
                source_ref="memory://record/race",
                source_digest=DIGEST_A,
                epistemic_class="user_assertion",
                rights_basis="owner_consent",
                consent_ref="consent://race",
                contribution_digest=DIGEST_B,
            )
        )
        seed.add(
            LearningRightsEvent(
                rights_event_id="rights-grant-race",
                tenant_id="tenant-a",
                contribution_id="contribution-race",
                event_kind="grant",
                authority_ref="consent://race",
                event_digest=DIGEST_C,
                actor_user_id="user-a",
                reason="owner granted governed learning rights",
                effective_at=datetime.now(UTC) - timedelta(minutes=1),
            )
        )
        _, eligibility_id = evaluate_and_authorize(seed, "candidate-a")
        seed.commit()

    gate = Barrier(2)

    def withdraw() -> str:
        with engine.connect() as worker_conn:
            worker_conn.execute(sa.text(f'SET search_path TO "{schema}", public'))
            worker_conn.commit()
            with Session(worker_conn) as worker:
                gate.wait(timeout=5)
                RightsLifecycleService(worker).record(
                    RightsLifecycleRequest(
                        event_id="rights-withdraw-race",
                        tenant_id="tenant-a",
                        contribution_id="contribution-race",
                        event_kind="withdraw",
                        authority_ref="consent://withdrawal/race",
                        actor_user_id="user-a",
                        reason="owner withdrew during concurrent adoption",
                    )
                )
                worker.commit()
                return "withdrawn"

    def adopt_concurrently() -> str:
        with engine.connect() as worker_conn:
            worker_conn.execute(sa.text(f'SET search_path TO "{schema}", public'))
            worker_conn.commit()
            with Session(worker_conn) as worker:
                authority = LearningAuthorityService(
                    worker,
                    MODELS,
                    rights_resolver=lambda tenant, candidate: candidate_rights_are_current(
                        worker, tenant, candidate
                    ),
                    # The race proof must traverse the same independent
                    # signature verifier now required at adoption time.
                    evidence_resolver=service(worker).evidence_resolver,
                )
                gate.wait(timeout=5)
                try:
                    authority.adopt(
                        adopt_request(
                            "candidate-a", eligibility_id, event_id="event-concurrent-adopt"
                        ),
                        policy(),
                    )
                    worker.commit()
                    return "adopted-before-withdrawal"
                except PermissionError:
                    worker.rollback()
                    return "adoption-denied-after-withdrawal"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = {pool.submit(withdraw), pool.submit(adopt_concurrently)}
        results = {future.result(timeout=10) for future in outcomes}
    assert "withdrawn" in results
    assert results & {"adopted-before-withdrawal", "adoption-denied-after-withdrawal"}

    with Session(bind=conn) as verify:
        assert not candidate_rights_are_current(verify, "tenant-a", "candidate-a")
        assert verify.query(LearningRightsEvent).count() == 2
        assert verify.query(LearningAdoptionEvent).count() in {0, 1}
        governed = LearningAuthorityService(
            verify,
            MODELS,
            rights_resolver=lambda tenant, candidate: candidate_rights_are_current(
                verify, tenant, candidate
            ),
            evidence_resolver=lambda _evidence, _obligation: False,
        )
        with pytest.raises(
            (LearningAuthorityError, PermissionError),
            match="active_learning_binding_not_found|candidate_rights_not_current",
        ):
            governed.resolve_binding(binding())
