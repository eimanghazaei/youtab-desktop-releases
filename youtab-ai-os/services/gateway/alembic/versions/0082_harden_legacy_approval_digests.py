"""Require canonical lowercase SHA-256 legacy approval bindings.

Revision ID: 0082_harden_approval_digests
Revises: 0081_mfa_recovery_outbox

Migration 0077 hardened ``approval_decision.effect_digest`` but the source
``loop_checkpoint`` constraint retained the older length-only check.  The
queue and decider must not be the sole authority boundary for rows written by
SQL clients, so this migration closes that database-layer gap.
"""

from __future__ import annotations

import re

import sqlalchemy as sa
from alembic import op

revision = "0082_harden_approval_digests"
down_revision = "0081_mfa_recovery_outbox"
branch_labels = None
depends_on = None

_SHA256 = r"^[0-9a-f]{64}$"

_CHECKPOINT_BINDING = (
    "effect_digest IS NULL AND policy_epoch IS NULL OR "
    f"effect_digest ~ '{_SHA256}' AND policy_epoch IS NOT NULL "
    "AND actor_user_id IS NOT NULL AND actor_user_id <> '' "
    "AND actor_user_id = trim(both from actor_user_id)"
)

_DECISION_BINDING = (
    "effect_digest IS NULL AND policy_epoch IS NULL AND authority_epoch IS NULL "
    "AND approval_expires_at IS NULL OR "
    f"effect_digest ~ '{_SHA256}' AND policy_epoch IS NOT NULL AND ("
    "authority_epoch IS NULL AND approval_expires_at IS NULL OR "
    "authority_epoch IS NOT NULL AND approval_expires_at IS NOT NULL "
    "AND decision = 'approved')"
)

_ACTOR_FK_NAME = "fk_loop_checkpoint_actor_tenant"
_ACTOR_FK_DDL = (
    'FOREIGN KEY (actor_user_id, tenant_id) REFERENCES "public"."users"(id, org_id) '
    "ON DELETE RESTRICT"
)

# PostgreSQL's parsed expression rendering is the retry-time identity. Keeping
# its grouping means a partially installed constraint cannot be substituted by
# a textually similar expression with different boolean authority semantics.
_CHECKPOINT_BINDING_PG_TREE = (
    "(((effect_digest IS NULL) AND (policy_epoch IS NULL)) OR "
    "(((effect_digest)::text ~ '^[0-9a-f]{64}$'::text) AND "
    "(policy_epoch IS NOT NULL) AND (actor_user_id IS NOT NULL) AND "
    "((actor_user_id)::text <> ''::text) AND "
    "((actor_user_id)::text = TRIM(BOTH FROM actor_user_id))))"
)
_DECISION_BINDING_PG_TREE = (
    "(((effect_digest IS NULL) AND (policy_epoch IS NULL) AND "
    "(authority_epoch IS NULL) AND (approval_expires_at IS NULL)) OR "
    "(((effect_digest)::text ~ '^[0-9a-f]{64}$'::text) AND "
    "(policy_epoch IS NOT NULL) AND (((authority_epoch IS NULL) AND "
    "(approval_expires_at IS NULL)) OR ((authority_epoch IS NOT NULL) AND "
    "(approval_expires_at IS NOT NULL) AND "
    "((decision)::text = 'approved'::text)))))"
)


def immutable_effect_authority_ddl(table: str) -> str:
    """Canonical 0080 trigger DDL for fresh create-all schema parity.

    Migration 0080 is immutable history.  The forward migration owns this
    snapshot so bootstrap can reproduce and 0082 can verify the database state
    without editing the already-applied revision.
    """

    if table not in {"effect_approval_requests", "effect_approval_consumptions"}:
        raise ValueError(f"unsupported immutable effect-authority table: {table}")
    return f"""
        CREATE FUNCTION reject_{table}_mutation() RETURNS trigger AS $$
        BEGIN
            RAISE EXCEPTION '{table} is retained immutable evidence';
        END;
        $$ LANGUAGE plpgsql;
        CREATE TRIGGER trg_{table}_immutable
        BEFORE UPDATE OR DELETE ON {table}
        FOR EACH ROW EXECUTE FUNCTION reject_{table}_mutation();
        """


EFFECT_AUTHORITY_FENCE_GUARD_DDL = """
CREATE FUNCTION guard_effect_authority_fence_mutation() RETURNS trigger AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'effect authority fences are retained';
    END IF;
    IF (NEW.tenant_id, NEW.authority_kind, NEW.authority_key)
       IS DISTINCT FROM (OLD.tenant_id, OLD.authority_kind, OLD.authority_key)
    THEN
        RAISE EXCEPTION 'effect authority fence identity is immutable';
    END IF;
    IF NEW.fence_version <> OLD.fence_version + 1
       OR NEW.updated_at <= OLD.updated_at
    THEN
        RAISE EXCEPTION 'effect authority fence updates must advance monotonically';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER trg_effect_authority_fence_guard
BEFORE UPDATE OR DELETE ON effect_authority_fences
FOR EACH ROW EXECUTE FUNCTION guard_effect_authority_fence_mutation();
"""


EFFECT_AUTHORITY_TRIGGER_DDLS: dict[tuple[str, str], str] = {
    ("effect_authority_fences", "trg_effect_authority_fence_guard"): (
        EFFECT_AUTHORITY_FENCE_GUARD_DDL
    ),
    ("effect_approval_requests", "trg_effect_approval_requests_immutable"): (
        immutable_effect_authority_ddl("effect_approval_requests")
    ),
    ("effect_approval_consumptions", "trg_effect_approval_consumptions_immutable"): (
        immutable_effect_authority_ddl("effect_approval_consumptions")
    ),
}


def _normalized_trigger_body(ddl: str) -> str:
    _prefix, separator, remainder = ddl.partition("AS $$")
    body, closing, _suffix = remainder.partition("$$ LANGUAGE plpgsql")
    if not separator or not closing:
        raise RuntimeError("0082 trigger snapshot has an unrecognized function body")
    return " ".join(body.split())


def _verify_effect_authority_triggers(bind: object) -> None:
    """Refuse a head claim when migration-0080 authority guards are absent."""

    expected_functions = {
        "trg_effect_authority_fence_guard": "guard_effect_authority_fence_mutation",
        "trg_effect_approval_requests_immutable": ("reject_effect_approval_requests_mutation"),
        "trg_effect_approval_consumptions_immutable": (
            "reject_effect_approval_consumptions_mutation"
        ),
    }
    for (table, trigger_name), ddl in EFFECT_AUTHORITY_TRIGGER_DDLS.items():
        trigger = (
            bind.execute(  # type: ignore[attr-defined]
                sa.text(
                    "SELECT t.tgenabled, t.tgtype, t.tgqual IS NULL AS no_when, "
                    "t.tgattr::text AS update_columns, p.proname, l.lanname, "
                    "p.prosecdef, p.prosrc, proc_ns.nspname AS proc_schema "
                    "FROM pg_trigger AS t "
                    "JOIN pg_proc AS p ON p.oid = t.tgfoid "
                    "JOIN pg_language AS l ON l.oid = p.prolang "
                    "JOIN pg_namespace AS proc_ns ON proc_ns.oid = p.pronamespace "
                    "WHERE t.tgname = :trigger_name "
                    "AND t.tgrelid = to_regclass(:table_name) "
                    "AND NOT t.tgisinternal"
                ),
                {"trigger_name": trigger_name, "table_name": f"public.{table}"},
            )
            .mappings()
            .one_or_none()
        )
        expected = {
            "tgenabled": "O",
            "tgtype": 27,
            "no_when": True,
            "update_columns": "",
            "proname": expected_functions[trigger_name],
            "lanname": "plpgsql",
            "prosecdef": False,
            "proc_schema": "public",
            "prosrc": _normalized_trigger_body(ddl),
        }
        if trigger is None or any(
            (" ".join(str(trigger[name]).split()) if name == "prosrc" else trigger[name]) != value
            for name, value in expected.items()
        ):
            raise RuntimeError(
                "0082 upgrade refused: missing or altered effect authority trigger "
                f"{table}.{trigger_name}"
            )


def _normalized_check_expression(value: str) -> str:
    value = re.sub(r"::(?:character varying|text|bpchar)", "", value, flags=re.I)
    value = value.replace('"', "")
    return re.sub(r"\s", "", value).lower().replace("!=", "<>")


def _constraint_state(bind: object, *, table: str, name: str) -> dict[str, object] | None:
    return (
        bind.execute(  # type: ignore[attr-defined]
            sa.text(
                "SELECT c.contype, c.convalidated, "
                "pg_get_expr(c.conbin, c.conrelid) AS expression, "
                "c.confrelid = to_regclass('public.users') AS targets_public_users, "
                "ARRAY(SELECT a.attname FROM unnest(c.conkey) WITH ORDINALITY "
                "  AS key(attnum, ord) JOIN pg_attribute AS a "
                "  ON a.attrelid = c.conrelid AND a.attnum = key.attnum "
                "  ORDER BY key.ord) AS local_columns, "
                "ARRAY(SELECT a.attname FROM unnest(c.confkey) WITH ORDINALITY "
                "  AS key(attnum, ord) JOIN pg_attribute AS a "
                "  ON a.attrelid = c.confrelid AND a.attnum = key.attnum "
                "  ORDER BY key.ord) AS foreign_columns, "
                "c.confdeltype, c.confupdtype, c.confmatchtype, "
                "c.condeferrable, c.condeferred "
                "FROM pg_constraint AS c "
                "WHERE c.conname = :name "
                "AND c.conrelid = to_regclass(:table_name)"
            ),
            {"name": name, "table_name": f"public.{table}"},
        )
        .mappings()
        .one_or_none()
    )


def _ensure_pending_check(
    bind: object,
    *,
    table: str,
    canonical_name: str,
    expression: str,
    expected_pg_tree: str,
) -> None:
    pending_name = f"{canonical_name}_0082"
    state = _constraint_state(bind, table=table, name=pending_name)
    if state is None:
        bind.execute(  # type: ignore[attr-defined]
            sa.text(
                f'ALTER TABLE "public"."{table}" ADD CONSTRAINT "{pending_name}" '
                f"CHECK ({expression}) NOT VALID"
            )
        )
        state = _constraint_state(bind, table=table, name=pending_name)
    if (
        state is None
        or state["contype"] != "c"
        or _normalized_check_expression(str(state["expression"]))
        != _normalized_check_expression(expected_pg_tree)
    ):
        raise RuntimeError(
            f"0082 upgrade refused: altered resumable constraint {table}.{pending_name}"
        )
    if not state["convalidated"]:
        bind.execute(  # type: ignore[attr-defined]
            sa.text(f'ALTER TABLE "public"."{table}" ' f'VALIDATE CONSTRAINT "{pending_name}"')
        )


def _ensure_actor_fk(bind: object) -> None:
    state = _constraint_state(bind, table="loop_checkpoint", name=_ACTOR_FK_NAME)
    if state is None:
        bind.execute(  # type: ignore[attr-defined]
            sa.text(
                'ALTER TABLE "public"."loop_checkpoint" '
                f'ADD CONSTRAINT "{_ACTOR_FK_NAME}" {_ACTOR_FK_DDL} NOT VALID'
            )
        )
        state = _constraint_state(bind, table="loop_checkpoint", name=_ACTOR_FK_NAME)
    if (
        state is None
        or state["contype"] != "f"
        or state["targets_public_users"] is not True
        or list(state["local_columns"]) != ["actor_user_id", "tenant_id"]
        or list(state["foreign_columns"]) != ["id", "org_id"]
        or state["confdeltype"] != "r"
        or state["confupdtype"] != "a"
        or state["confmatchtype"] != "s"
        or state["condeferrable"] is not False
        or state["condeferred"] is not False
    ):
        raise RuntimeError("0082 upgrade refused: altered checkpoint actor tenant authority FK")
    if not state["convalidated"]:
        bind.execute(  # type: ignore[attr-defined]
            sa.text(
                'ALTER TABLE "public"."loop_checkpoint" ' f'VALIDATE CONSTRAINT "{_ACTOR_FK_NAME}"'
            )
        )


def upgrade() -> None:
    bind = op.get_bind()
    bind.execute(sa.text("SET LOCAL lock_timeout = '5s'"))
    _verify_effect_authority_triggers(bind)
    invalid = int(
        bind.execute(
            sa.text(
                "SELECT "
                "(SELECT count(*) FROM public.loop_checkpoint "
                " WHERE (effect_digest IS NULL) <> (policy_epoch IS NULL) "
                "    OR (effect_digest IS NOT NULL AND (effect_digest !~ :sha256 "
                "        OR actor_user_id IS NULL OR actor_user_id = '' "
                "        OR actor_user_id <> trim(both from actor_user_id))) "
                "    OR (actor_user_id IS NOT NULL AND NOT EXISTS ("
                "        SELECT 1 FROM public.users "
                "        WHERE users.id = loop_checkpoint.actor_user_id "
                "        AND users.org_id = loop_checkpoint.tenant_id))) + "
                "(SELECT count(*) FROM public.approval_decision "
                " WHERE (effect_digest IS NULL) <> (policy_epoch IS NULL) "
                "    OR (effect_digest IS NOT NULL AND effect_digest !~ :sha256))"
            ),
            {"sha256": _SHA256},
        ).scalar_one()
    )
    if invalid:
        raise RuntimeError(
            "0082 upgrade refused: repair malformed retained approval authority "
            "before installing the authority constraint"
        )

    # Each ADD commits before validation so its ACCESS EXCLUSIVE lock is
    # released before the table scan. Partial progress is deliberately
    # resumable: a retry verifies and reuses only exact pending constraints.
    replacements = (
        (
            "loop_checkpoint",
            "ck_loop_checkpoint_effect_binding",
            _CHECKPOINT_BINDING,
            _CHECKPOINT_BINDING_PG_TREE,
        ),
        (
            "approval_decision",
            "ck_approval_decision_effect_binding",
            _DECISION_BINDING,
            _DECISION_BINDING_PG_TREE,
        ),
    )
    with op.get_context().autocommit_block():
        bind.execute(sa.text("SET lock_timeout = '5s'"))
        for table, canonical_name, expression, expected_pg_tree in replacements:
            _ensure_pending_check(
                bind,
                table=table,
                canonical_name=canonical_name,
                expression=expression,
                expected_pg_tree=expected_pg_tree,
            )
        _ensure_actor_fk(bind)

    # The expensive scans are committed. Only the metadata swap now takes
    # ACCESS EXCLUSIVE, bounded by the session lock timeout above.
    for table, canonical_name, _expression, _expected_pg_tree in replacements:
        pending_name = f"{canonical_name}_0082"
        op.drop_constraint(canonical_name, table, type_="check", schema="public")
        op.execute(
            sa.text(
                f'ALTER TABLE "public"."{table}" RENAME CONSTRAINT "{pending_name}" '
                f'TO "{canonical_name}"'
            )
        )


def downgrade() -> None:
    bind = op.get_bind()
    bind.execute(sa.text("SET LOCAL lock_timeout = '5s'"))
    retained = int(
        bind.execute(
            sa.text(
                "SELECT "
                "(SELECT count(*) FROM public.loop_checkpoint WHERE effect_digest IS NOT NULL) + "
                "(SELECT count(*) FROM public.approval_decision WHERE effect_digest IS NOT NULL)"
            )
        ).scalar_one()
    )
    if retained:
        raise RuntimeError(
            "0082 downgrade refused: retained approval authority must not be "
            "placed behind a weaker digest constraint"
        )

    op.drop_constraint(_ACTOR_FK_NAME, "loop_checkpoint", type_="foreignkey", schema="public")

    op.drop_constraint(
        "ck_approval_decision_effect_binding",
        "approval_decision",
        type_="check",
        schema="public",
    )
    op.create_check_constraint(
        "ck_approval_decision_effect_binding",
        "approval_decision",
        _DECISION_BINDING,
        schema="public",
    )
    op.drop_constraint(
        "ck_loop_checkpoint_effect_binding",
        "loop_checkpoint",
        type_="check",
        schema="public",
    )
    op.create_check_constraint(
        "ck_loop_checkpoint_effect_binding",
        "loop_checkpoint",
        "(effect_digest IS NULL AND policy_epoch IS NULL) OR "
        "(length(effect_digest) = 64 AND policy_epoch IS NOT NULL)",
        schema="public",
    )
