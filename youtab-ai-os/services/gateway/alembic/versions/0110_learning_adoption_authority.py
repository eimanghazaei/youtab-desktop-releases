"""Create the serialized WP-13 Learning adoption authority.

Revision ID: 0110_learning_adoption_authority
Revises: 0109_graph_authority_rls

The migration is additive. Legacy booleans/statuses are copied only into an
immutable quarantine inventory; none becomes evidence, eligibility, adoption,
or a production binding.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import sqlalchemy as sa
from alembic import op

revision = "0110_learning_adoption_authority"
down_revision = "0109_graph_authority_rls"
branch_labels = None
depends_on = None

_TABLES = (
    "learning_candidates",
    "learning_evidence",
    "learning_evaluations",
    "learning_eligibility_receipts",
    "learning_adoption_streams",
    "learning_adoption_events",
    "learning_contribution_lineage",
    "learning_rights_events",
    "learning_legacy_quarantine",
)
_IMMUTABLE_TABLES = tuple(table for table in _TABLES if table != "learning_adoption_streams")
_DOWNGRADE_ORDER = (
    "learning_legacy_quarantine",
    "learning_rights_events",
    "learning_contribution_lineage",
    # The stream points at the event that currently defines its binding, while
    # events point at their stream. Drop the stream side of that intentional
    # cycle first so an empty downgrade remains executable.
    "learning_adoption_streams",
    "learning_adoption_events",
    "learning_eligibility_receipts",
    "learning_evaluations",
    "learning_evidence",
    "learning_candidates",
)
_BATCH_DIGEST = hashlib.sha256(b"0110-learning-legacy-quarantine-v1").hexdigest()


def _sha(document: Any) -> str:
    encoded = json.dumps(
        document, ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _create_schema() -> None:
    op.execute(
        """
        CREATE TABLE learning_candidates (
          candidate_id varchar(96) PRIMARY KEY,
          tenant_id varchar(64) NOT NULL,
          product_id varchar(64) NOT NULL,
          owner_type varchar(16) NOT NULL,
          owner_user_id varchar(64), owner_project_id varchar(64), owner_agent_id varchar(64),
          learning_plane varchar(24) NOT NULL,
          candidate_kind varchar(32) NOT NULL,
          artifact_ref varchar(256) NOT NULL,
          artifact_digest varchar(64) NOT NULL,
          provenance_digest varchar(64) NOT NULL,
          producer_principal_id varchar(96) NOT NULL,
          initial_state varchar(16) NOT NULL DEFAULT 'quarantined',
          metadata_json json NOT NULL,
          created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
          CONSTRAINT uq_learning_candidate_tenant_id UNIQUE (tenant_id, candidate_id),
          CONSTRAINT ck_learning_candidate_owner_type CHECK
            (owner_type IN ('user','project','agent','system')),
          CONSTRAINT ck_learning_candidate_owner_tuple CHECK (
            (owner_type='user' AND owner_user_id IS NOT NULL AND owner_project_id IS NULL
             AND owner_agent_id IS NULL) OR
            (owner_type='project' AND owner_project_id IS NOT NULL AND owner_agent_id IS NULL) OR
            (owner_type='agent' AND owner_agent_id IS NOT NULL) OR
            (owner_type='system' AND owner_user_id IS NULL AND owner_project_id IS NULL
             AND owner_agent_id IS NULL)),
          CONSTRAINT ck_learning_candidate_plane CHECK
            (learning_plane IN ('knowledge','skill','profile','adapter','model_weight','dataset')),
          CONSTRAINT ck_learning_candidate_quarantined CHECK (initial_state='quarantined'),
          CONSTRAINT ck_learning_candidate_digests CHECK
            (artifact_digest ~ '^[0-9a-f]{64}$' AND provenance_digest ~ '^[0-9a-f]{64}$')
        );
        CREATE INDEX ix_learning_candidate_scope
          ON learning_candidates (tenant_id, product_id, learning_plane);
        CREATE INDEX ix_learning_candidate_owner_user
          ON learning_candidates (tenant_id, owner_user_id);
        CREATE INDEX ix_learning_candidate_owner_agent
          ON learning_candidates (tenant_id, owner_agent_id);

        CREATE TABLE learning_evidence (
          evidence_id varchar(96) PRIMARY KEY,
          tenant_id varchar(64) NOT NULL,
          candidate_id varchar(96) NOT NULL,
          evidence_type varchar(32) NOT NULL,
          epistemic_class varchar(32) NOT NULL,
          source_ref varchar(256) NOT NULL,
          source_digest varchar(64) NOT NULL,
          issuer_type varchar(24) NOT NULL,
          issuer_id varchar(96) NOT NULL,
          rights_basis varchar(32), consent_ref varchar(256),
          evidence_digest varchar(64) NOT NULL,
          observed_at timestamptz NOT NULL, valid_until timestamptz,
          detail json NOT NULL,
          created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
          CONSTRAINT uq_learning_evidence_tenant_id UNIQUE (tenant_id, evidence_id),
          CONSTRAINT fk_learning_evidence_candidate FOREIGN KEY (tenant_id, candidate_id)
            REFERENCES learning_candidates (tenant_id, candidate_id),
          CONSTRAINT ck_learning_evidence_epistemic_class CHECK
            (epistemic_class IN ('observation','user_assertion','model_inference','hypothesis',
             'tool_result','external_evidence','verified_fact','disputed','unknown')),
          CONSTRAINT ck_learning_evidence_digests CHECK
            (source_digest ~ '^[0-9a-f]{64}$' AND evidence_digest ~ '^[0-9a-f]{64}$'),
          CONSTRAINT ck_learning_evidence_validity CHECK
            (valid_until IS NULL OR valid_until > observed_at)
        );
        CREATE INDEX ix_learning_evidence_candidate
          ON learning_evidence (tenant_id, candidate_id, created_at);

        CREATE TABLE learning_evaluations (
          evaluation_id varchar(96) PRIMARY KEY,
          tenant_id varchar(64) NOT NULL,
          candidate_id varchar(96) NOT NULL,
          artifact_digest varchar(64) NOT NULL,
          evaluation_bundle_digest varchar(64) NOT NULL,
          obligation_set_digest varchar(64) NOT NULL,
          verdict varchar(16) NOT NULL,
          evaluator_type varchar(24) NOT NULL,
          evaluator_id varchar(96) NOT NULL,
          producer_principal_id varchar(96) NOT NULL,
          independent boolean NOT NULL DEFAULT false,
          policy_epoch varchar(96) NOT NULL,
          engine_identity varchar(128), receipt_refs json NOT NULL,
          evaluated_at timestamptz NOT NULL,
          created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
          CONSTRAINT uq_learning_evaluation_tenant_id UNIQUE (tenant_id, evaluation_id),
          CONSTRAINT uq_learning_evaluation_candidate UNIQUE
            (tenant_id, evaluation_id, candidate_id),
          CONSTRAINT fk_learning_evaluation_candidate FOREIGN KEY (tenant_id, candidate_id)
            REFERENCES learning_candidates (tenant_id, candidate_id),
          CONSTRAINT ck_learning_evaluation_verdict CHECK
            (verdict IN ('pass','fail','uncertain')),
          CONSTRAINT ck_learning_evaluation_digests CHECK
            (artifact_digest ~ '^[0-9a-f]{64}$' AND
             evaluation_bundle_digest ~ '^[0-9a-f]{64}$' AND
             obligation_set_digest ~ '^[0-9a-f]{64}$'),
          CONSTRAINT ck_learning_evaluation_independent_pass CHECK
            (verdict <> 'pass' OR (independent AND evaluator_id <> producer_principal_id))
        );
        CREATE INDEX ix_learning_evaluation_candidate
          ON learning_evaluations (tenant_id, candidate_id, evaluated_at);

        CREATE TABLE learning_eligibility_receipts (
          eligibility_id varchar(96) PRIMARY KEY,
          tenant_id varchar(64) NOT NULL,
          candidate_id varchar(96) NOT NULL,
          evaluation_id varchar(96) NOT NULL,
          rights_bundle_digest varchar(64) NOT NULL,
          provenance_bundle_digest varchar(64) NOT NULL,
          rollback_plan_digest varchar(64) NOT NULL,
          deployment_safety_digest varchar(64) NOT NULL,
          authority_snapshot_digest varchar(64) NOT NULL,
          policy_epoch varchar(96) NOT NULL,
          issued_by varchar(96) NOT NULL,
          valid_from timestamptz NOT NULL, valid_until timestamptz,
          created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
          CONSTRAINT uq_learning_eligibility_tenant_id UNIQUE (tenant_id, eligibility_id),
          CONSTRAINT uq_learning_eligibility_candidate UNIQUE
            (tenant_id, eligibility_id, candidate_id),
          CONSTRAINT fk_learning_eligibility_evaluation_candidate FOREIGN KEY
            (tenant_id, evaluation_id, candidate_id) REFERENCES learning_evaluations
            (tenant_id, evaluation_id, candidate_id),
          CONSTRAINT ck_learning_eligibility_digests CHECK
            (rights_bundle_digest ~ '^[0-9a-f]{64}$' AND
             provenance_bundle_digest ~ '^[0-9a-f]{64}$' AND
             rollback_plan_digest ~ '^[0-9a-f]{64}$' AND
             deployment_safety_digest ~ '^[0-9a-f]{64}$' AND
             authority_snapshot_digest ~ '^[0-9a-f]{64}$'),
          CONSTRAINT ck_learning_eligibility_validity CHECK
            (valid_until IS NULL OR valid_until > valid_from)
        );
        CREATE INDEX ix_learning_eligibility_candidate
          ON learning_eligibility_receipts (tenant_id, candidate_id, valid_from);

        CREATE TABLE learning_adoption_streams (
          tenant_id varchar(64) NOT NULL,
          product_id varchar(64) NOT NULL,
          learning_plane varchar(24) NOT NULL,
          binding_key varchar(128) NOT NULL,
          generation bigint NOT NULL DEFAULT 0,
          lifecycle_state varchar(16) NOT NULL DEFAULT 'empty',
          current_event_id varchar(96), current_candidate_id varchar(96),
          updated_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
          PRIMARY KEY (tenant_id, product_id, learning_plane, binding_key),
          CONSTRAINT fk_learning_stream_candidate FOREIGN KEY (tenant_id, current_candidate_id)
            REFERENCES learning_candidates (tenant_id, candidate_id),
          CONSTRAINT ck_learning_stream_generation CHECK (generation >= 0),
          CONSTRAINT ck_learning_stream_state CHECK
            (lifecycle_state IN ('empty','active','disabled','revoked')),
          CONSTRAINT ck_learning_stream_current_binding CHECK (
            (lifecycle_state='empty' AND generation=0 AND current_event_id IS NULL
             AND current_candidate_id IS NULL) OR
            (lifecycle_state='active' AND current_event_id IS NOT NULL
             AND current_candidate_id IS NOT NULL) OR
            (lifecycle_state IN ('disabled','revoked') AND current_event_id IS NOT NULL
             AND current_candidate_id IS NULL))
        );
        CREATE INDEX ix_learning_stream_current_candidate
          ON learning_adoption_streams (tenant_id, current_candidate_id);

        CREATE TABLE learning_adoption_events (
          event_id varchar(96) PRIMARY KEY,
          tenant_id varchar(64) NOT NULL,
          product_id varchar(64) NOT NULL,
          learning_plane varchar(24) NOT NULL,
          binding_key varchar(128) NOT NULL,
          sequence bigint NOT NULL,
          event_kind varchar(16) NOT NULL,
          candidate_id varchar(96), eligibility_id varchar(96),
          previous_event_id varchar(96), rollback_target_event_id varchar(96),
          actor_user_id varchar(64), actor_agent_id varchar(64),
          authority_snapshot_digest varchar(64) NOT NULL,
          policy_epoch varchar(96) NOT NULL,
          effect_digest varchar(64) NOT NULL,
          idempotency_key varchar(128) NOT NULL,
          previous_hash varchar(64), event_hash varchar(64) NOT NULL,
          reason text NOT NULL,
          created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
          CONSTRAINT uq_learning_adoption_event_tenant_id UNIQUE (tenant_id, event_id),
          CONSTRAINT uq_learning_adoption_event_sequence UNIQUE
            (tenant_id, product_id, learning_plane, binding_key, sequence),
          CONSTRAINT uq_learning_adoption_event_idempotency UNIQUE
            (tenant_id, product_id, learning_plane, binding_key, idempotency_key),
          CONSTRAINT fk_learning_adoption_event_stream FOREIGN KEY
            (tenant_id, product_id, learning_plane, binding_key)
            REFERENCES learning_adoption_streams
            (tenant_id, product_id, learning_plane, binding_key),
          CONSTRAINT fk_learning_adoption_event_candidate FOREIGN KEY (tenant_id, candidate_id)
            REFERENCES learning_candidates (tenant_id, candidate_id),
          CONSTRAINT fk_learning_adoption_event_eligibility FOREIGN KEY
            (tenant_id, eligibility_id, candidate_id) REFERENCES learning_eligibility_receipts
            (tenant_id, eligibility_id, candidate_id),
          CONSTRAINT fk_learning_adoption_event_previous FOREIGN KEY
            (tenant_id, previous_event_id) REFERENCES learning_adoption_events
            (tenant_id, event_id),
          CONSTRAINT fk_learning_adoption_event_rollback FOREIGN KEY
            (tenant_id, rollback_target_event_id) REFERENCES learning_adoption_events
            (tenant_id, event_id),
          CONSTRAINT ck_learning_adoption_event_sequence CHECK (sequence > 0),
          CONSTRAINT ck_learning_adoption_event_kind CHECK
            (event_kind IN ('adopt','supersede','rollback','revoke','disable')),
          CONSTRAINT ck_learning_adoption_event_target CHECK (
            (event_kind IN ('adopt','supersede','rollback') AND candidate_id IS NOT NULL
             AND eligibility_id IS NOT NULL) OR
            (event_kind IN ('revoke','disable') AND candidate_id IS NULL
             AND eligibility_id IS NULL)),
          CONSTRAINT ck_learning_adoption_event_chain CHECK (
            (sequence=1 AND previous_event_id IS NULL AND previous_hash IS NULL) OR
            (sequence>1 AND previous_event_id IS NOT NULL AND previous_hash IS NOT NULL)),
          CONSTRAINT ck_learning_adoption_event_rollback_target CHECK (
            (event_kind='rollback' AND rollback_target_event_id IS NOT NULL) OR
            (event_kind<>'rollback' AND rollback_target_event_id IS NULL)),
          CONSTRAINT ck_learning_adoption_event_single_actor CHECK
            ((actor_user_id IS NOT NULL) <> (actor_agent_id IS NOT NULL)),
          CONSTRAINT ck_learning_adoption_event_digests CHECK
            (authority_snapshot_digest ~ '^[0-9a-f]{64}$' AND
             effect_digest ~ '^[0-9a-f]{64}$' AND event_hash ~ '^[0-9a-f]{64}$' AND
             (previous_hash IS NULL OR previous_hash ~ '^[0-9a-f]{64}$'))
        );
        CREATE INDEX ix_learning_adoption_event_candidate
          ON learning_adoption_events (tenant_id, candidate_id, sequence);
        ALTER TABLE learning_adoption_streams ADD CONSTRAINT fk_learning_stream_current_event
          FOREIGN KEY (tenant_id, current_event_id)
          REFERENCES learning_adoption_events (tenant_id, event_id);

        CREATE TABLE learning_contribution_lineage (
          contribution_id varchar(96) PRIMARY KEY,
          tenant_id varchar(64) NOT NULL,
          candidate_id varchar(96) NOT NULL,
          source_kind varchar(32) NOT NULL,
          source_ref varchar(256) NOT NULL,
          source_digest varchar(64) NOT NULL,
          epistemic_class varchar(32) NOT NULL,
          rights_basis varchar(32) NOT NULL,
          consent_ref varchar(256), contribution_digest varchar(64) NOT NULL,
          created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
          CONSTRAINT uq_learning_contribution_tenant_id UNIQUE (tenant_id, contribution_id),
          CONSTRAINT fk_learning_contribution_candidate FOREIGN KEY (tenant_id, candidate_id)
            REFERENCES learning_candidates (tenant_id, candidate_id),
          CONSTRAINT ck_learning_contribution_digests CHECK
            (source_digest ~ '^[0-9a-f]{64}$' AND contribution_digest ~ '^[0-9a-f]{64}$')
        );
        CREATE INDEX ix_learning_contribution_candidate
          ON learning_contribution_lineage (tenant_id, candidate_id);
        CREATE INDEX ix_learning_contribution_source
          ON learning_contribution_lineage (tenant_id, source_kind, source_ref);

        CREATE TABLE learning_rights_events (
          rights_event_id varchar(96) PRIMARY KEY,
          tenant_id varchar(64) NOT NULL,
          contribution_id varchar(96) NOT NULL,
          event_kind varchar(16) NOT NULL,
          authority_ref varchar(256) NOT NULL,
          event_digest varchar(64) NOT NULL,
          actor_user_id varchar(64), actor_agent_id varchar(64),
          reason text NOT NULL,
          effective_at timestamptz NOT NULL,
          created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
          CONSTRAINT uq_learning_rights_event_tenant_id UNIQUE (tenant_id, rights_event_id),
          CONSTRAINT fk_learning_rights_event_contribution FOREIGN KEY
            (tenant_id, contribution_id) REFERENCES learning_contribution_lineage
            (tenant_id, contribution_id),
          CONSTRAINT ck_learning_rights_event_kind CHECK
            (event_kind IN ('grant','withdraw','expire','supersede')),
          CONSTRAINT ck_learning_rights_event_digest CHECK
            (event_digest ~ '^[0-9a-f]{64}$')
        );
        CREATE INDEX ix_learning_rights_event_contribution
          ON learning_rights_events (tenant_id, contribution_id, effective_at);

        CREATE TABLE learning_legacy_quarantine (
          quarantine_id varchar(96) PRIMARY KEY,
          tenant_id varchar(64) NOT NULL,
          source_table varchar(32) NOT NULL,
          source_id varchar(128) NOT NULL,
          product_id varchar(64),
          snapshot_digest varchar(64) NOT NULL,
          reason varchar(32) NOT NULL,
          observed_metadata json NOT NULL,
          migration_batch_digest varchar(64) NOT NULL,
          quarantined_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
          CONSTRAINT uq_learning_legacy_source UNIQUE (source_table, source_id),
          CONSTRAINT ck_learning_legacy_source_table CHECK
            (source_table IN ('datasets','training_jobs','model_records','model_versions','feedback_samples')),
          CONSTRAINT ck_learning_legacy_reason CHECK
            (reason IN ('missing_provenance','missing_rights','unverified_evaluation',
             'legacy_production_observation','legacy_unscoped')),
          CONSTRAINT ck_learning_legacy_digests CHECK
            (snapshot_digest ~ '^[0-9a-f]{64}$' AND
             migration_batch_digest ~ '^[0-9a-f]{64}$')
        );
        CREATE INDEX ix_learning_legacy_tenant
          ON learning_legacy_quarantine (tenant_id, source_table);
        """
    )


def _legacy_rows(bind: sa.Connection, table: str) -> list[dict[str, Any]]:
    if not sa.inspect(bind).has_table(table):
        return []
    query = {
        "datasets": (
            "SELECT id, org_id, product_id, source_type, status, rows_count, "
            "approved_for_training FROM datasets"
        ),
        "training_jobs": "SELECT id, org_id, dataset_id, model_name, status FROM training_jobs",
        "model_records": (
            "SELECT id, org_id, product_id, family, provider, status, active FROM model_records"
        ),
        "model_versions": (
            "SELECT v.id, m.org_id, m.product_id, v.model_id, v.training_job_id, "
            "v.deployment_stage, v.is_production, v.eval_score FROM model_versions v "
            "JOIN model_records m ON m.id=v.model_id"
        ),
        "feedback_samples": (
            "SELECT id, org_id, user_id, workspace_mode, feedback, approved_for_training "
            "FROM feedback_samples"
        ),
    }[table]
    return [dict(row._mapping) for row in bind.execute(sa.text(query))]


def _backfill_legacy(bind: sa.Connection) -> None:
    target = sa.table(
        "learning_legacy_quarantine",
        sa.column("quarantine_id"),
        sa.column("tenant_id"),
        sa.column("source_table"),
        sa.column("source_id"),
        sa.column("product_id"),
        sa.column("snapshot_digest"),
        sa.column("reason"),
        # The lightweight migration table has no reflected type information.
        # Keep JSON typing explicit so DBAPIs serialize the immutable legacy
        # snapshot instead of attempting to bind a Python dict directly.
        sa.column("observed_metadata", sa.JSON()),
        sa.column("migration_batch_digest"),
    )
    for table in (
        "datasets",
        "training_jobs",
        "model_records",
        "model_versions",
        "feedback_samples",
    ):
        batch = []
        for row in _legacy_rows(bind, table):
            source_id = str(row.pop("id"))
            tenant = str(row.pop("org_id") or "_legacy_unscoped")
            product = row.pop("product_id", None)
            if tenant == "_legacy_unscoped":
                reason = "legacy_unscoped"
            elif table == "model_versions" and bool(row.get("is_production")):
                reason = "legacy_production_observation"
            elif table in {"datasets", "feedback_samples"}:
                reason = "missing_rights"
            elif table == "training_jobs":
                reason = "unverified_evaluation"
            else:
                reason = "missing_provenance"
            document = {
                "source_table": table,
                "source_id": source_id,
                "tenant_id": tenant,
                "product_id": product,
                "observed": row,
            }
            batch.append(
                {
                    "quarantine_id": f"legacy-{_sha([table, source_id])[:80]}",
                    "tenant_id": tenant,
                    "source_table": table,
                    "source_id": source_id,
                    "product_id": product,
                    "snapshot_digest": _sha(document),
                    "reason": reason,
                    "observed_metadata": row,
                    "migration_batch_digest": _BATCH_DIGEST,
                }
            )
        if batch:
            bind.execute(target.insert(), batch)


def _install_immutability() -> None:
    op.execute(
        """
        CREATE FUNCTION youtab_learning_refuse_history_mutation() RETURNS trigger
        LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
        BEGIN
          RAISE EXCEPTION 'learning authority history is append-only';
        END $$;

        CREATE FUNCTION youtab_learning_guard_stream_advance() RETURNS trigger
        LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
        BEGIN
          IF ROW(NEW.tenant_id, NEW.product_id, NEW.learning_plane, NEW.binding_key)
             IS DISTINCT FROM
             ROW(OLD.tenant_id, OLD.product_id, OLD.learning_plane, OLD.binding_key) THEN
            RAISE EXCEPTION 'learning adoption stream identity is immutable';
          END IF;
          IF NEW.generation <> OLD.generation + 1 OR NEW.updated_at <= OLD.updated_at THEN
            RAISE EXCEPTION 'learning adoption stream advance must increment generation and time';
          END IF;
          IF NOT EXISTS (
            SELECT 1 FROM learning_adoption_events e
             WHERE e.tenant_id=NEW.tenant_id AND e.product_id=NEW.product_id
               AND e.learning_plane=NEW.learning_plane AND e.binding_key=NEW.binding_key
               AND e.event_id=NEW.current_event_id AND e.sequence=NEW.generation
               AND e.candidate_id IS NOT DISTINCT FROM NEW.current_candidate_id
               AND ((NEW.lifecycle_state='active' AND e.event_kind IN
                      ('adopt','supersede','rollback')) OR
                    (NEW.lifecycle_state='revoked' AND e.event_kind='revoke') OR
                    (NEW.lifecycle_state='disabled' AND e.event_kind='disable'))
          ) THEN
            RAISE EXCEPTION 'learning adoption stream must resolve to its exact next event';
          END IF;
          RETURN NEW;
        END $$;

        CREATE FUNCTION youtab_learning_guard_event_append() RETURNS trigger
        LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
        DECLARE prior learning_adoption_events%ROWTYPE;
        DECLARE target learning_adoption_events%ROWTYPE;
        DECLARE expected_hash text;
        BEGIN
          expected_hash := encode(sha256(convert_to(concat_ws(chr(31),
            coalesce(NEW.event_id,'<null>'), coalesce(NEW.tenant_id,'<null>'),
            coalesce(NEW.product_id,'<null>'), coalesce(NEW.learning_plane,'<null>'),
            coalesce(NEW.binding_key,'<null>'), coalesce(NEW.sequence::text,'<null>'),
            coalesce(NEW.event_kind,'<null>'), coalesce(NEW.candidate_id,'<null>'),
            coalesce(NEW.eligibility_id,'<null>'), coalesce(NEW.previous_event_id,'<null>'),
            coalesce(NEW.rollback_target_event_id,'<null>'),
            coalesce(NEW.authority_snapshot_digest,'<null>'),
            coalesce(NEW.policy_epoch,'<null>'), coalesce(NEW.effect_digest,'<null>'),
            coalesce(NEW.idempotency_key,'<null>'), coalesce(NEW.previous_hash,'<null>'),
            coalesce(NEW.reason,'<null>')
          ), 'UTF8')), 'hex');
          IF NEW.event_hash <> expected_hash THEN
            RAISE EXCEPTION 'learning adoption event payload hash mismatch';
          END IF;
          IF NEW.sequence = 1 THEN
            IF EXISTS (
              SELECT 1 FROM learning_adoption_events e
               WHERE e.tenant_id=NEW.tenant_id AND e.product_id=NEW.product_id
                 AND e.learning_plane=NEW.learning_plane AND e.binding_key=NEW.binding_key
            ) THEN
              RAISE EXCEPTION 'learning adoption first event already exists';
            END IF;
          ELSE
            SELECT * INTO prior FROM learning_adoption_events e
             WHERE e.tenant_id=NEW.tenant_id AND e.product_id=NEW.product_id
               AND e.learning_plane=NEW.learning_plane AND e.binding_key=NEW.binding_key
               AND e.event_id=NEW.previous_event_id AND e.sequence=NEW.sequence-1;
            IF NOT FOUND OR prior.event_hash <> NEW.previous_hash THEN
              RAISE EXCEPTION 'learning adoption event chain predecessor mismatch';
            END IF;
          END IF;
          IF NEW.event_kind='rollback' THEN
            SELECT * INTO target FROM learning_adoption_events e
             WHERE e.tenant_id=NEW.tenant_id AND e.product_id=NEW.product_id
               AND e.learning_plane=NEW.learning_plane AND e.binding_key=NEW.binding_key
               AND e.event_id=NEW.rollback_target_event_id
               AND e.event_kind IN ('adopt','supersede','rollback');
            IF NOT FOUND OR target.candidate_id <> NEW.candidate_id
                         OR target.eligibility_id <> NEW.eligibility_id THEN
              RAISE EXCEPTION 'learning rollback target is not an exact binding ancestor';
            END IF;
            IF NOT EXISTS (
              WITH RECURSIVE ancestry(event_id, previous_event_id) AS (
                SELECT e.event_id, e.previous_event_id
                  FROM learning_adoption_events e
                 WHERE e.tenant_id=NEW.tenant_id AND e.event_id=NEW.previous_event_id
                UNION ALL
                SELECT e.event_id, e.previous_event_id
                  FROM learning_adoption_events e JOIN ancestry a
                    ON e.tenant_id=NEW.tenant_id AND e.event_id=a.previous_event_id
              )
              SELECT 1 FROM ancestry WHERE event_id=NEW.rollback_target_event_id
            ) THEN
              RAISE EXCEPTION 'learning rollback target is outside current event ancestry';
            END IF;
          END IF;
          RETURN NEW;
        END $$;
        """
    )
    for table in _IMMUTABLE_TABLES:
        op.execute(
            f"CREATE TRIGGER {table}_append_only BEFORE UPDATE OR DELETE ON {table} "
            "FOR EACH ROW EXECUTE FUNCTION youtab_learning_refuse_history_mutation()"
        )
    op.execute(
        "CREATE TRIGGER learning_adoption_event_guard BEFORE INSERT ON learning_adoption_events "
        "FOR EACH ROW EXECUTE FUNCTION youtab_learning_guard_event_append()"
    )
    op.execute(
        "CREATE TRIGGER learning_adoption_stream_guard BEFORE UPDATE ON learning_adoption_streams "
        "FOR EACH ROW EXECUTE FUNCTION youtab_learning_guard_stream_advance()"
    )
    op.execute(
        "CREATE TRIGGER learning_adoption_stream_no_delete BEFORE DELETE ON learning_adoption_streams "
        "FOR EACH ROW EXECUTE FUNCTION youtab_learning_refuse_history_mutation()"
    )


def _install_rls() -> None:
    tenant = "NULLIF(current_setting('youtab.tenant_id', true), '')"
    user = "NULLIF(current_setting('youtab.user_id', true), '')"
    project = "NULLIF(current_setting('youtab.project_id', true), '')"
    agent = "NULLIF(current_setting('youtab.agent_id', true), '')"
    principal_owner = (
        f"tenant_id={tenant} AND ((owner_type='user' AND owner_user_id={user}) OR "
        f"(owner_type='project' AND owner_project_id={project}) OR "
        f"(owner_type='agent' AND owner_agent_id={agent}) OR "
        "(owner_type='system' AND current_user IN "
        "('youtab_learning_verifier','youtab_learning_adoption')))"
    )
    authority_read = (
        f"tenant_id={tenant} AND (current_user IN "
        "('youtab_learning_verifier','youtab_learning_adoption') OR "
        f"((owner_type='user' AND owner_user_id={user}) OR "
        f"(owner_type='project' AND owner_project_id={project}) OR "
        f"(owner_type='agent' AND owner_agent_id={agent})))"
    )

    def linked(table: str) -> str:
        candidate_owner = (
            authority_read.replace("tenant_id=", "c.tenant_id=", 1)
            .replace("owner_type", "c.owner_type")
            .replace("owner_user_id", "c.owner_user_id")
            .replace("owner_project_id", "c.owner_project_id")
            .replace("owner_agent_id", "c.owner_agent_id")
        )
        return (
            f"EXISTS (SELECT 1 FROM learning_candidates c "  # noqa: S608
            f"WHERE c.tenant_id={table}.tenant_id AND c.candidate_id={table}.candidate_id "
            f"AND ({candidate_owner}))"
        )

    for table in _TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
    op.execute(
        f"CREATE POLICY learning_candidate_read ON learning_candidates FOR SELECT USING ({authority_read})"
    )
    op.execute(
        f"CREATE POLICY learning_candidate_insert ON learning_candidates FOR INSERT WITH CHECK ({principal_owner})"
    )
    for table in ("learning_evidence", "learning_contribution_lineage"):
        predicate = linked(table)
        op.execute(f"CREATE POLICY {table}_read ON {table} FOR SELECT USING ({predicate})")
        op.execute(f"CREATE POLICY {table}_insert ON {table} FOR INSERT WITH CHECK ({predicate})")
    for table in ("learning_evaluations", "learning_eligibility_receipts"):
        predicate = linked(table)
        op.execute(f"CREATE POLICY {table}_read ON {table} FOR SELECT USING ({predicate})")
        op.execute(
            f"CREATE POLICY {table}_verifier_insert ON {table} FOR INSERT WITH CHECK "
            f"(current_user='youtab_learning_verifier' AND tenant_id={tenant})"
        )
    stream_scope = f"tenant_id={tenant}"
    visible_stream = (
        f"{stream_scope} AND (current_user='youtab_learning_adoption' OR "  # noqa: S608 -- closed constants
        "EXISTS (SELECT 1 FROM learning_candidates c WHERE "
        "c.tenant_id=learning_adoption_streams.tenant_id AND "
        "c.candidate_id=learning_adoption_streams.current_candidate_id AND ("
        + authority_read.replace("tenant_id=", "c.tenant_id=", 1)
        .replace("owner_type", "c.owner_type")
        .replace("owner_user_id", "c.owner_user_id")
        .replace("owner_project_id", "c.owner_project_id")
        .replace("owner_agent_id", "c.owner_agent_id")
        + ")))"
    )
    op.execute(
        f"CREATE POLICY learning_adoption_stream_read ON learning_adoption_streams "
        f"FOR SELECT USING ({visible_stream})"
    )
    op.execute(
        f"CREATE POLICY learning_adoption_stream_write ON learning_adoption_streams FOR ALL "
        f"USING (current_user='youtab_learning_adoption' AND {stream_scope}) "
        f"WITH CHECK (current_user='youtab_learning_adoption' AND {stream_scope})"
    )
    op.execute(
        f"CREATE POLICY learning_adoption_event_read ON learning_adoption_events "
        f"FOR SELECT USING (tenant_id={tenant} AND "
        f"(current_user='youtab_learning_adoption' OR "
        f"(candidate_id IS NOT NULL AND {linked('learning_adoption_events')})))"
    )
    op.execute(
        f"CREATE POLICY learning_adoption_event_insert ON learning_adoption_events FOR INSERT "
        f"WITH CHECK (current_user='youtab_learning_adoption' AND tenant_id={tenant})"
    )
    op.execute(
        f"CREATE POLICY learning_rights_event_read ON learning_rights_events "  # noqa: S608 -- closed constants
        f"FOR SELECT USING (tenant_id={tenant} AND "
        f"(current_user IN ('youtab_learning_verifier','youtab_learning_adoption') OR "
        "EXISTS (SELECT 1 FROM learning_contribution_lineage l "
        "JOIN learning_candidates c ON c.tenant_id=l.tenant_id "
        "AND c.candidate_id=l.candidate_id "
        "WHERE l.tenant_id=learning_rights_events.tenant_id "
        "AND l.contribution_id=learning_rights_events.contribution_id AND ("
        + authority_read.replace("tenant_id=", "c.tenant_id=", 1)
        .replace("owner_type", "c.owner_type")
        .replace("owner_user_id", "c.owner_user_id")
        .replace("owner_project_id", "c.owner_project_id")
        .replace("owner_agent_id", "c.owner_agent_id")
        + "))))"
    )
    op.execute(
        f"CREATE POLICY learning_rights_event_insert ON learning_rights_events FOR INSERT "  # noqa: S608 -- closed constants
        f"WITH CHECK (tenant_id={tenant} AND "
        "EXISTS (SELECT 1 FROM learning_contribution_lineage l "
        "JOIN learning_candidates c ON c.tenant_id=l.tenant_id "
        "AND c.candidate_id=l.candidate_id "
        "WHERE l.tenant_id=learning_rights_events.tenant_id "
        "AND l.contribution_id=learning_rights_events.contribution_id AND ("
        + principal_owner.replace("tenant_id=", "c.tenant_id=", 1)
        .replace("owner_type", "c.owner_type")
        .replace("owner_user_id", "c.owner_user_id")
        .replace("owner_project_id", "c.owner_project_id")
        .replace("owner_agent_id", "c.owner_agent_id")
        + ")))"
    )
    op.execute(
        f"CREATE POLICY learning_legacy_quarantine_maintenance ON learning_legacy_quarantine "
        f"FOR SELECT USING (current_user='youtab_learning_maintenance' AND tenant_id={tenant})"
    )


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return
    role = bind.execute(
        sa.text("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname='youtab_app_runtime'")
    ).one_or_none()
    if role is not None and (role.rolsuper or role.rolbypassrls):
        raise RuntimeError("0110 refused: youtab_app_runtime must be NOSUPERUSER NOBYPASSRLS")
    _create_schema()
    _backfill_legacy(bind)
    _install_immutability()
    _install_rls()


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return
    populated = []
    for table in _TABLES:
        if sa.inspect(bind).has_table(table) and bind.scalar(
            sa.text(f"SELECT count(*) FROM {table}")  # noqa: S608 -- closed _TABLES constant
        ):
            populated.append(table)
    if populated:
        raise RuntimeError(
            "0110 downgrade refused: retained Learning authority/quarantine data exists in "
            + ", ".join(populated)
        )
    # Adoption events belong to a stream, and the mutable stream points back
    # to its current immutable event. Break both sides explicitly before the
    # empty-schema teardown; neither table can otherwise be dropped first.
    op.drop_constraint(
        "fk_learning_stream_current_event", "learning_adoption_streams", type_="foreignkey"
    )
    op.drop_constraint(
        "fk_learning_adoption_event_stream", "learning_adoption_events", type_="foreignkey"
    )
    for table in _DOWNGRADE_ORDER:
        op.drop_table(table)
    op.execute("DROP FUNCTION IF EXISTS youtab_learning_guard_stream_advance()")
    op.execute("DROP FUNCTION IF EXISTS youtab_learning_guard_event_append()")
    op.execute("DROP FUNCTION IF EXISTS youtab_learning_refuse_history_mutation()")
