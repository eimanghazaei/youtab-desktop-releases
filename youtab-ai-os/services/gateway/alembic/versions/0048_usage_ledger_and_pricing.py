"""usage ledger, versioned pricing policy, and canonical Free v2

Revision ID: 0048_usage_ledger_and_pricing
Revises: 0047_package_entitlements

Three tables, one seeded pricing policy, and one governed entitlement
transition. Everything is additive; nothing existing is rewritten.

The Free v1 -> v2 transition is the part that needs care. It happens inside
this migration's single transaction: v1's ``effective_until`` is set to v2's
``effective_from`` and v2 is inserted with a NULL ``effective_until``. The
partial unique index added in 0047 makes "two simultaneously effective Free
versions" unrepresentable, so if the ordering were ever wrong the migration
would fail rather than produce two active packages.

v1 is NOT edited beyond closing its validity window, and NOT deleted. Its
config and digest are untouched, so a reservation created under v1 can still be
explained by the document that governed it. Closing a version is the governed
way to supersede it; rewriting one would destroy the audit trail this whole
subsystem exists to keep.

Downgrade reverses exactly this: v2 is removed and v1's ``effective_until`` is
restored to NULL, returning the account population to the entitlement it had
before. No usage history is destroyed, because this revision creates none.
"""

import json
import uuid
from datetime import UTC, datetime

import sqlalchemy as sa
from alembic import op

revision = "0048_usage_ledger_and_pricing"
down_revision = "0047_package_entitlements"
branch_labels = None
depends_on = None

PRODUCT_ID = "youtab"

#: What THIS revision publishes. The downgrade guard uses it to tell its own
#: seed apart from anything published later — deleting the latter would be
#: this revision removing somebody else's governed policy.
_SEEDED_PRICING_VERSION = "youtab-pricing-2026-08-02.v1"


def _transition_instant(bind) -> datetime:
    """The single instant this publication happens, from the DATABASE clock.

    Read once, inside the migration's transaction, and used for v1's close,
    v2's open and the pricing policy's open. Three consequences, all required:

    * **Not retroactive.** A hardcoded literal would make v2 claim to have been
      effective since whenever the file was written — so a request served days
      earlier, under v1, would later resolve to a version that did not exist
      yet. Historical settlement would be explained by the wrong document.
    * **No gap and no overlap.** v1 ends at exactly the instant v2 begins, so
      there is no moment with two effective versions and none with zero.
    * **The database's clock, not the application host's.** Every rolling
      window and every ``effective_from <= now()`` comparison is evaluated by
      Postgres; deriving this from a drifting app-server clock would put the
      activation boundary on a different timeline from the queries that read it.
    """
    return bind.execute(sa.text("SELECT now()")).scalar_one()


def _seed_documents(transition_at: datetime) -> tuple[dict, dict]:
    """Built from the same modules the application resolves against.

    Imported inside the function so alembic's discovery pass does not import
    the application package, and so the row and the code cannot describe two
    different documents.
    """
    from app.entitlements.contracts import document_digest
    from app.entitlements.free_v2 import (
        FREE_V2_DOCUMENT,
        FREE_V2_ENTITLEMENT_VERSION,
    )
    from app.usage.pricing import (
        PRICING_POLICY_V1,
        PRICING_POLICY_V1_DIGEST,
        PRICING_POLICY_V1_VERSION,
    )

    pricing = {
        "id": f"ppv_{uuid.uuid5(uuid.NAMESPACE_URL, 'youtab/pricing/v1').hex}",
        "policy_version": PRICING_POLICY_V1_VERSION,
        "product_id": PRODUCT_ID,
        "effective_from": transition_at,
        "effective_until": None,
        "status": "enabled",
        "config": PRICING_POLICY_V1.model_dump(mode="json"),
        "config_digest": PRICING_POLICY_V1_DIGEST,
        "provenance_ref": PRICING_POLICY_V1.provenance_ref,
        "created_at": transition_at,
    }
    free_v2 = {
        "id": f"pev_{uuid.uuid5(uuid.NAMESPACE_URL, 'youtab/entitlement/free/v2').hex}",
        "package_key": "free",
        "product_id": PRODUCT_ID,
        "version": FREE_V2_ENTITLEMENT_VERSION,
        "effective_from": transition_at,
        "effective_until": None,
        "status": "enabled",
        "config": FREE_V2_DOCUMENT.model_dump(mode="json"),
        "config_digest": document_digest(FREE_V2_DOCUMENT),
        "pricing_policy_version": PRICING_POLICY_V1_VERSION,
        "provenance_ref": "owner/free-plan-policy-v2-2026-08-02",
        "created_at": transition_at,
    }
    return pricing, free_v2


def upgrade() -> None:
    # ---- pricing policy versions ------------------------------------------
    op.create_table(
        "pricing_policy_versions",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("policy_version", sa.String(length=64), nullable=False),
        sa.Column("product_id", sa.String(length=64), nullable=False),
        sa.Column("effective_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("effective_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="enabled"),
        sa.Column("config", sa.JSON(), nullable=False),
        sa.Column("config_digest", sa.String(length=64), nullable=False),
        sa.Column("provenance_ref", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("product_id", "policy_version", name="uq_pricing_policy_version"),
        # FK target for the ledger's composite reference below. Without this
        # unique key, (id, policy_version) is not addressable as a pair and the
        # denormalised version string could disagree with the row it names.
        sa.UniqueConstraint("id", "policy_version", name="uq_pricing_policy_id_version"),
        sa.CheckConstraint("status IN ('enabled', 'retired')", name="ck_pricing_policy_status"),
    )
    op.create_index(
        "ix_pricing_policy_versions_policy_version", "pricing_policy_versions", ["policy_version"]
    )
    op.create_index(
        "ix_pricing_policy_versions_product_id", "pricing_policy_versions", ["product_id"]
    )
    op.create_index(
        "uq_pricing_policy_single_active",
        "pricing_policy_versions",
        ["product_id"],
        unique=True,
        sqlite_where=sa.text("effective_until IS NULL AND status = 'enabled'"),
        postgresql_where=sa.text("effective_until IS NULL AND status = 'enabled'"),
    )

    # ---- reservations (mutable coordination state) -------------------------
    op.create_table(
        "usage_reservations",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("billing_account_id", sa.String(length=64), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("principal_user_id", sa.String(length=64), nullable=True),
        sa.Column("product_id", sa.String(length=64), nullable=False),
        sa.Column("package_key", sa.String(length=32), nullable=False),
        sa.Column("entitlement_version_id", sa.String(length=64), nullable=False),
        sa.Column("pricing_policy_id", sa.String(length=64), nullable=False),
        sa.Column("pricing_policy_version", sa.String(length=64), nullable=False),
        sa.Column("profile_id", sa.String(length=64), nullable=False),
        sa.Column("engine_id", sa.String(length=64), nullable=False),
        sa.Column("binding_version", sa.Integer(), nullable=False),
        sa.Column("authorized_engine_ids", sa.JSON(), nullable=False),
        sa.Column("operation", sa.String(length=32), nullable=False, server_default="chat"),
        sa.Column("state", sa.String(length=24), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("reserved_compute_units", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("reserved_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("settled_compute_units", sa.BigInteger(), nullable=True),
        sa.Column("settled_micro_usd", sa.BigInteger(), nullable=True),
        sa.Column("overage_compute_units", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("overage_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("metering", sa.String(length=16), nullable=False, server_default="metered"),
        sa.Column("idempotency_key", sa.String(length=128), nullable=False),
        sa.Column("request_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("correlation_id", sa.String(length=64), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["entitlement_version_id"],
            ["package_entitlement_versions.id"],
            name="fk_usage_reservation_entitlement",
        ),
        sa.ForeignKeyConstraint(
            ["pricing_policy_id", "pricing_policy_version"],
            ["pricing_policy_versions.id", "pricing_policy_versions.policy_version"],
            name="fk_usage_reservation_pricing",
        ),
        sa.UniqueConstraint(
            "billing_account_id",
            "product_id",
            "idempotency_key",
            name="uq_usage_reservation_idempotency",
        ),
        sa.CheckConstraint(
            "state IN ('reserved','settled','released','expired','expired_settled','failed')",
            name="ck_usage_reservation_state",
        ),
        sa.CheckConstraint(
            "reserved_compute_units >= 0 AND reserved_micro_usd >= 0 "
            "AND overage_compute_units >= 0 AND overage_micro_usd >= 0 "
            "AND (settled_compute_units IS NULL OR settled_compute_units >= 0) "
            "AND (settled_micro_usd IS NULL OR settled_micro_usd >= 0)",
            name="ck_usage_reservation_non_negative",
        ),
        sa.CheckConstraint(
            "(state IN ('settled','expired_settled')) = "
            "(settled_compute_units IS NOT NULL AND settled_micro_usd IS NOT NULL)",
            name="ck_usage_reservation_settled_amounts",
        ),
        sa.CheckConstraint(
            "metering IN ('metered','exempt')", name="ck_usage_reservation_metering"
        ),
    )
    for col in (
        "billing_account_id",
        "tenant_id",
        "product_id",
        "profile_id",
        "state",
        "created_at",
        "lease_expires_at",
        "correlation_id",
    ):
        op.create_index(f"ix_usage_reservations_{col}", "usage_reservations", [col])
    op.create_index(
        "ix_usage_reservation_window",
        "usage_reservations",
        ["billing_account_id", "product_id", "created_at"],
    )
    op.create_index(
        "ix_usage_reservation_active",
        "usage_reservations",
        ["billing_account_id", "product_id", "state"],
    )
    op.create_index(
        "ix_usage_reservation_lease", "usage_reservations", ["state", "lease_expires_at"]
    )

    # ---- ledger (immutable evidence) ---------------------------------------
    op.create_table(
        "usage_ledger_events",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("reservation_id", sa.String(length=64), nullable=False),
        sa.Column("event_type", sa.String(length=24), nullable=False),
        sa.Column("state_before", sa.String(length=24), nullable=True),
        sa.Column("state_after", sa.String(length=24), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("billing_account_id", sa.String(length=64), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("principal_user_id", sa.String(length=64), nullable=True),
        sa.Column("product_id", sa.String(length=64), nullable=False),
        sa.Column("package_key", sa.String(length=32), nullable=False),
        sa.Column("entitlement_version_id", sa.String(length=64), nullable=False),
        sa.Column("pricing_policy_id", sa.String(length=64), nullable=False),
        sa.Column("pricing_policy_version", sa.String(length=64), nullable=False),
        sa.Column("profile_id", sa.String(length=64), nullable=False),
        sa.Column("operation", sa.String(length=32), nullable=False),
        sa.Column("engine_id", sa.String(length=64), nullable=True),
        sa.Column("delta_compute_units", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("delta_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("cached_input_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("uncached_input_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("output_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("reasoning_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("image_units", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("audio_units", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("file_processing_units", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("tool_calls", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("agent_steps", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("usage_source", sa.String(length=24), nullable=False, server_default="estimated"),
        sa.Column("reason_code", sa.String(length=48), nullable=True),
        sa.Column("provenance_ref", sa.Text(), nullable=True),
        sa.Column("correlation_id", sa.String(length=64), nullable=True),
        sa.Column("requires_reconciliation", sa.Boolean(), nullable=False, server_default="false"),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["reservation_id"], ["usage_reservations.id"], name="fk_usage_ledger_reservation"
        ),
        # COMPOSITE. The ledger denormalises the version string so evidence
        # reads without a join; this makes it impossible for that string to
        # name a different row than the id does. Application validation cannot
        # give this guarantee — a direct INSERT would bypass it.
        sa.ForeignKeyConstraint(
            ["pricing_policy_id", "pricing_policy_version"],
            ["pricing_policy_versions.id", "pricing_policy_versions.policy_version"],
            name="fk_usage_ledger_pricing",
        ),
        sa.UniqueConstraint("reservation_id", "sequence", name="uq_usage_ledger_sequence"),
        sa.CheckConstraint("sequence > 0", name="ck_usage_ledger_sequence_positive"),
        sa.CheckConstraint(
            "event_type IN ('reserved','settled','settled_late','released',"
            "'expired','failed','adjusted')",
            name="ck_usage_ledger_event_type",
        ),
        sa.CheckConstraint(
            "cached_input_tokens >= 0 AND uncached_input_tokens >= 0 "
            "AND output_tokens >= 0 AND reasoning_tokens >= 0 "
            "AND image_units >= 0 AND audio_units >= 0 "
            "AND file_processing_units >= 0 AND tool_calls >= 0 AND agent_steps >= 0",
            name="ck_usage_ledger_non_negative_usage",
        ),
        sa.CheckConstraint(
            "usage_source IN ('provider_reported','estimated')",
            name="ck_usage_ledger_usage_source",
        ),
        sa.CheckConstraint(
            "(event_type IN ('reserved','settled_late') AND delta_compute_units >= 0"
            "  AND delta_micro_usd >= 0)"
            " OR (event_type IN ('released','expired','failed')"
            "     AND delta_compute_units <= 0 AND delta_micro_usd <= 0)"
            " OR event_type IN ('settled','adjusted')",
            name="ck_usage_ledger_delta_sign",
        ),
    )
    for col in (
        "reservation_id",
        "event_type",
        "occurred_at",
        "billing_account_id",
        "tenant_id",
        "product_id",
        "profile_id",
        "correlation_id",
    ):
        op.create_index(f"ix_usage_ledger_events_{col}", "usage_ledger_events", [col])
    op.create_index(
        "ix_usage_ledger_account_time",
        "usage_ledger_events",
        ["billing_account_id", "product_id", "occurred_at"],
    )
    op.create_index(
        "ix_usage_ledger_reconciliation",
        "usage_ledger_events",
        ["requires_reconciliation", "occurred_at"],
    )

    # ---- append-only, enforced by the database -----------------------------
    # A row trigger, not a convention and not a role grant. Roles can be
    # changed by whoever holds the connection string; a BEFORE trigger refuses
    # the statement whatever role issues it, including a console session and
    # including the application's own ORM if a future change ever calls
    # UPDATE on this table by mistake.
    #
    # DROP TABLE is unaffected by row triggers, so the controlled schema path —
    # this revision's own downgrade — still works. That is the distinction:
    # rows are immutable, the table is still governed by migrations.
    if op.get_bind().dialect.name == "postgresql":
        op.execute(
            """
            CREATE OR REPLACE FUNCTION usage_ledger_events_append_only()
            RETURNS trigger AS $$
            BEGIN
              RAISE EXCEPTION
                'usage_ledger_events is append-only; % is refused', TG_OP
                USING ERRCODE = '0A000';
            END;
            $$ LANGUAGE plpgsql;
            """
        )
        op.execute(
            "CREATE TRIGGER trg_usage_ledger_events_append_only "
            "BEFORE UPDATE OR DELETE ON usage_ledger_events "
            "FOR EACH ROW EXECUTE FUNCTION usage_ledger_events_append_only()"
        )

    # ---- reserve-time authority is immutable after INSERT -------------------
    # usage_reservations IS mutable coordination state — the state machine has
    # to advance it, and settlement has to write amounts. But the fields that
    # record WHO authorised WHAT, under WHICH versions, are decided once at
    # reserve time and must never move afterwards.
    #
    # Without this, a single UPDATE could re-point a settled reservation at a
    # cheaper pricing policy, a different billing account, or a wider authorized
    # engine set — laundering unauthorised execution into an audited record.
    # The application never issues such an update; the trigger is what makes
    # that a property of the database rather than a property of the code
    # currently being careful.
    if op.get_bind().dialect.name == "postgresql":
        op.execute(
            """
            CREATE OR REPLACE FUNCTION usage_reservation_authority_immutable()
            RETURNS trigger AS $$
            BEGIN
              IF NEW.billing_account_id     IS DISTINCT FROM OLD.billing_account_id
              OR NEW.tenant_id              IS DISTINCT FROM OLD.tenant_id
              OR NEW.product_id             IS DISTINCT FROM OLD.product_id
              OR NEW.profile_id             IS DISTINCT FROM OLD.profile_id
              OR NEW.entitlement_version_id IS DISTINCT FROM OLD.entitlement_version_id
              OR NEW.pricing_policy_id      IS DISTINCT FROM OLD.pricing_policy_id
              OR NEW.pricing_policy_version IS DISTINCT FROM OLD.pricing_policy_version
              OR NEW.binding_version        IS DISTINCT FROM OLD.binding_version
              OR NEW.authorized_engine_ids::text
                                            IS DISTINCT FROM OLD.authorized_engine_ids::text
              OR NEW.engine_id              IS DISTINCT FROM OLD.engine_id
              OR NEW.idempotency_key        IS DISTINCT FROM OLD.idempotency_key
              OR NEW.request_fingerprint    IS DISTINCT FROM OLD.request_fingerprint
              OR NEW.metering               IS DISTINCT FROM OLD.metering
              OR NEW.created_at             IS DISTINCT FROM OLD.created_at
              THEN
                RAISE EXCEPTION
                  'usage_reservations reserve-time authority is immutable'
                  USING ERRCODE = '0A000';
              END IF;
              RETURN NEW;
            END;
            $$ LANGUAGE plpgsql;
            """
        )
        op.execute(
            "CREATE TRIGGER trg_usage_reservation_authority_immutable "
            "BEFORE UPDATE ON usage_reservations "
            "FOR EACH ROW EXECUTE FUNCTION usage_reservation_authority_immutable()"
        )

    # ---- published governed versions are immutable, enforced by the database
    # A digest proves a row CHANGED; it does not stop the change. Anything that
    # can rewrite ``config`` can rewrite ``config_digest`` in the same
    # statement, and the two then agree on a document nobody published. So the
    # digest and this trigger are complementary rather than redundant: the
    # digest catches an inconsistent edit after the fact, the trigger refuses
    # the edit outright.
    #
    # It is a real boundary, not a formality. Dropping a trigger or setting
    # ``session_replication_role`` requires table ownership or superuser; a
    # runtime role holding only DML cannot do either. So this stops compromised
    # application code, an ORM path that starts UPDATE-ing rows it never should,
    # SQL injection that reaches UPDATE or DELETE, an operator's mistaken
    # console statement, and any non-superuser direct SQL — none of which can
    # escalate to DDL.
    #
    # ``pricing_policy_versions`` is created by this revision.
    # ``package_entitlement_versions`` was created by 0047, which is already
    # deployed and is NOT modified here: the protection is added forward, from
    # this revision, so no deployed migration is rewritten.
    #
    # Legal transitions are the publication lifecycle and nothing else:
    #
    #   effective_until   NULL -> a closing instant, once. Never back to NULL,
    #                     never moved to another instant. Reopening or shifting
    #                     a historical interval would retroactively change which
    #                     version governed a settlement that already happened.
    #   status            'enabled' -> 'retired', once. Never back.
    #   everything else   frozen. Identity, version, config, digest, provenance,
    #                     the pricing binding, effective_from and created_at all
    #                     decide what a published version MEANS.
    #
    # DELETE is refused outright. A superseded version is the document that
    # explains a historical settlement; the only path that may remove one is
    # this revision's own downgrade, which drops these triggers first and only
    # after proving no usage and no later versions exist.
    if op.get_bind().dialect.name == "postgresql":
        op.execute(
            """
            CREATE OR REPLACE FUNCTION governed_version_immutable()
            RETURNS trigger AS $$
            BEGIN
              IF TG_OP = 'DELETE' THEN
                RAISE EXCEPTION
                  '% is append-only; DELETE of a published version is refused',
                  TG_TABLE_NAME
                  USING ERRCODE = '0A000';
              END IF;

              -- Identity and document integrity: frozen, always.
              IF NEW.id             IS DISTINCT FROM OLD.id
              OR NEW.product_id     IS DISTINCT FROM OLD.product_id
              OR NEW.config::text   IS DISTINCT FROM OLD.config::text
              OR NEW.config_digest  IS DISTINCT FROM OLD.config_digest
              OR NEW.provenance_ref IS DISTINCT FROM OLD.provenance_ref
              OR NEW.effective_from IS DISTINCT FROM OLD.effective_from
              OR NEW.created_at     IS DISTINCT FROM OLD.created_at
              THEN
                RAISE EXCEPTION
                  'a published version in % is immutable; supersede it instead',
                  TG_TABLE_NAME
                  USING ERRCODE = '0A000';
              END IF;

              -- effective_until closes once and never reopens or moves.
              IF OLD.effective_until IS NOT NULL
                 AND NEW.effective_until IS DISTINCT FROM OLD.effective_until
              THEN
                RAISE EXCEPTION
                  'effective_until in % is already closed and may not be reopened or moved',
                  TG_TABLE_NAME
                  USING ERRCODE = '0A000';
              END IF;

              -- status moves forward through the publication lifecycle only.
              IF NEW.status IS DISTINCT FROM OLD.status
                 AND NOT (OLD.status = 'enabled' AND NEW.status = 'retired')
              THEN
                RAISE EXCEPTION
                  'status in % may only move from enabled to retired', TG_TABLE_NAME
                  USING ERRCODE = '0A000';
              END IF;

              RETURN NEW;
            END;
            $$ LANGUAGE plpgsql;
            """
        )
        # Per-table columns the shared function cannot name generically.
        op.execute(
            """
            CREATE OR REPLACE FUNCTION package_entitlement_version_immutable()
            RETURNS trigger AS $$
            BEGIN
              IF TG_OP = 'UPDATE' THEN
                IF NEW.package_key             IS DISTINCT FROM OLD.package_key
                OR NEW.version                 IS DISTINCT FROM OLD.version
                OR NEW.pricing_policy_version  IS DISTINCT FROM OLD.pricing_policy_version
                THEN
                  RAISE EXCEPTION
                    'package_entitlement_versions identity and pricing binding are immutable'
                    USING ERRCODE = '0A000';
                END IF;
              END IF;
              RETURN NEW;
            END;
            $$ LANGUAGE plpgsql;
            """
        )
        op.execute(
            """
            CREATE OR REPLACE FUNCTION pricing_policy_version_immutable()
            RETURNS trigger AS $$
            BEGIN
              IF TG_OP = 'UPDATE' THEN
                IF NEW.policy_version IS DISTINCT FROM OLD.policy_version THEN
                  RAISE EXCEPTION
                    'pricing_policy_versions policy_version is immutable'
                    USING ERRCODE = '0A000';
                END IF;
              END IF;
              RETURN NEW;
            END;
            $$ LANGUAGE plpgsql;
            """
        )
        for table, extra in (
            ("package_entitlement_versions", "package_entitlement_version_immutable"),
            ("pricing_policy_versions", "pricing_policy_version_immutable"),
        ):
            op.execute(
                f"CREATE TRIGGER trg_{table}_immutable "  # noqa: S608 - fixed identifiers
                f"BEFORE UPDATE OR DELETE ON {table} "
                "FOR EACH ROW EXECUTE FUNCTION governed_version_immutable()"
            )
            op.execute(
                f"CREATE TRIGGER trg_{table}_identity "  # noqa: S608 - fixed identifiers
                f"BEFORE UPDATE ON {table} "
                f"FOR EACH ROW EXECUTE FUNCTION {extra}()"
            )

    # ---- seed pricing v1 and publish Free v2 -------------------------------
    # NOTE the ordering: the triggers above are already live. The Free v1 -> v2
    # transition below therefore runs THROUGH them, which is the point — the
    # one UPDATE it performs (effective_until NULL -> the transition instant) is
    # the legal closure, so the publication path is proven against the control
    # rather than exempted from it.
    bind = op.get_bind()
    # ONE instant, read once, used for every timestamp in this transition.
    transition_at = _transition_instant(bind)
    pricing, free_v2 = _seed_documents(transition_at)
    bind.execute(
        sa.text(
            "INSERT INTO pricing_policy_versions (id, policy_version, product_id,"
            " effective_from, effective_until, status, config, config_digest,"
            " provenance_ref, created_at) VALUES (:id, :policy_version, :product_id,"
            " :effective_from, :effective_until, :status, :config, :config_digest,"
            " :provenance_ref, :created_at)"
        ),
        {**pricing, "config": json.dumps(pricing["config"], sort_keys=True)},
    )

    # The governed transition, in this transaction: close v1, then open v2.
    # The 0047 partial unique index makes the two-effective-versions state
    # unrepresentable, so a wrong ordering fails loudly instead of silently
    # entitling accounts twice.
    bind.execute(
        sa.text(
            "UPDATE package_entitlement_versions SET effective_until = :at"
            " WHERE package_key = 'free' AND product_id = :product"
            "   AND version = 1 AND effective_until IS NULL"
        ),
        {"at": transition_at, "product": PRODUCT_ID},
    )
    bind.execute(
        sa.text(
            "INSERT INTO package_entitlement_versions (id, package_key, product_id, version,"
            " effective_from, effective_until, status, config, config_digest,"
            " pricing_policy_version, provenance_ref, created_at)"
            " VALUES (:id, :package_key, :product_id, :version, :effective_from,"
            " :effective_until, :status, :config, :config_digest, :pricing_policy_version,"
            " :provenance_ref, :created_at)"
        ),
        {**free_v2, "config": json.dumps(free_v2["config"], sort_keys=True)},
    )


class UsageHistoryPresentError(RuntimeError):
    """Downgrade refused: governed usage exists and would be destroyed."""


def downgrade() -> None:
    """Reverse 0048 — but ONLY on a schema that has recorded no usage.

    Fail-closed guard first, before anything destructive
    ----------------------------------------------------
    Dropping ``usage_ledger_events`` and ``usage_reservations`` would delete
    immutable billing, usage and audit evidence. Deleting that evidence to make
    a foreign key disappear is never an acceptable rollback strategy: the
    ledger is the record of what customers were charged, and a schema
    downgrade is not authorisation to erase it.

    So this counts first and refuses if anything is there. The count runs
    before the trigger drop, before every ``DROP TABLE`` and before the
    entitlement reversal, and Postgres's transactional DDL means the raise
    rolls the whole revision back — every table, row, trigger, both Free
    versions and both digests untouched.

    What remains possible:

    * an empty schema downgrades cleanly, which is what CI's reversibility
      gate exercises;
    * production rollback AFTER usage has begun is an application-level
      forward repair — publish a corrected entitlement version, stop issuing
      reservations, reconcile — not a destructive schema downgrade.

    If an operator genuinely intends to discard the history, that is a
    deliberate act with its own backup and authorisation, not a side effect of
    ``alembic downgrade``.
    """
    bind = op.get_bind()

    ledger_rows = bind.execute(sa.text("SELECT count(*) FROM usage_ledger_events")).scalar_one()
    reservation_rows = bind.execute(sa.text("SELECT count(*) FROM usage_reservations")).scalar_one()
    if ledger_rows or reservation_rows:
        raise UsageHistoryPresentError(
            "refusing to downgrade 0048: "
            f"{ledger_rows} ledger event(s) and {reservation_rows} reservation(s) exist. "
            "Downgrading would destroy immutable billing and audit evidence. "
            "Roll forward with a corrected entitlement/pricing version instead; "
            "if the history is genuinely to be discarded, archive it and clear "
            "these tables deliberately first."
        )

    # Zero usage is not the same as "nothing was published". A schema can be
    # unused and still carry governed versions issued AFTER this revision:
    # a second pricing policy, a Free v3, a Pro package. Dropping
    # pricing_policy_versions would take those with it, and deleting "Free v2"
    # while a v3 supersedes it would leave the package with no effective
    # version at all.
    #
    # 0048 published exactly two things: one pricing policy and Free v2.
    # Anything beyond that was published later, by somebody else, and is not
    # this revision's to remove.
    extra_pricing = bind.execute(
        sa.text("SELECT count(*) FROM pricing_policy_versions WHERE policy_version <> :v"),
        {"v": _SEEDED_PRICING_VERSION},
    ).scalar_one()
    later_entitlements = bind.execute(
        sa.text(
            "SELECT count(*) FROM package_entitlement_versions"
            " WHERE product_id = :product"
            "   AND (package_key <> 'free' OR version > 2)"
        ),
        {"product": PRODUCT_ID},
    ).scalar_one()
    if extra_pricing or later_entitlements:
        raise UsageHistoryPresentError(
            "refusing to downgrade 0048: "
            f"{extra_pricing} pricing-policy version(s) and {later_entitlements} "
            "entitlement version(s) were published after this revision. "
            "Downgrading would destroy governed policy this revision did not create. "
            "Supersede them with a new published version instead."
        )

    # ORDERING IS LOAD-BEARING. Both guards above have now passed, which is the
    # only state in which this revision is allowed to reverse itself: no usage
    # history, no governed version published after it. Only then do the
    # immutability triggers come down.
    #
    # They must come down, and before the reversal below, because that reversal
    # performs the two things the triggers exist to refuse: it DELETEs Free v2,
    # and it reopens v1 by setting effective_until back to NULL. Those are legal
    # here and nowhere else — they restore exactly the state 0047 left, on a
    # schema proven to have no history to lose. Attempting them with the
    # triggers live would raise, and Postgres's transactional DDL would roll the
    # whole revision back rather than leave it half-reversed.
    if bind.dialect.name == "postgresql":
        for table in ("package_entitlement_versions", "pricing_policy_versions"):
            op.execute(f"DROP TRIGGER IF EXISTS trg_{table}_immutable ON {table}")
            op.execute(f"DROP TRIGGER IF EXISTS trg_{table}_identity ON {table}")
        op.execute("DROP FUNCTION IF EXISTS governed_version_immutable()")
        op.execute("DROP FUNCTION IF EXISTS package_entitlement_version_immutable()")
        op.execute("DROP FUNCTION IF EXISTS pricing_policy_version_immutable()")
        op.execute(
            "DROP TRIGGER IF EXISTS trg_usage_ledger_events_append_only " "ON usage_ledger_events"
        )
        op.execute("DROP FUNCTION IF EXISTS usage_ledger_events_append_only()")
        op.execute(
            "DROP TRIGGER IF EXISTS trg_usage_reservation_authority_immutable "
            "ON usage_reservations"
        )
        op.execute("DROP FUNCTION IF EXISTS usage_reservation_authority_immutable()")

    # Dependents first: reservations hold an FK to package_entitlement_versions,
    # so the Free v2 row cannot be removed while the table still exists.
    op.drop_table("usage_ledger_events")
    op.drop_table("usage_reservations")
    op.drop_table("pricing_policy_versions")

    # v1's config and digest were never touched by upgrade(), so reopening it
    # restores exactly the document that was effective before this revision.
    bind.execute(
        sa.text(
            "DELETE FROM package_entitlement_versions"
            " WHERE package_key = 'free' AND product_id = :product AND version = 2"
        ),
        {"product": PRODUCT_ID},
    )
    bind.execute(
        sa.text(
            "UPDATE package_entitlement_versions SET effective_until = NULL"
            " WHERE package_key = 'free' AND product_id = :product AND version = 1"
        ),
        {"product": PRODUCT_ID},
    )
