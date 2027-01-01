from __future__ import annotations

import hashlib
import importlib.util
import re
from contextlib import contextmanager
from pathlib import Path

import pytest
from sqlalchemy.dialects import postgresql

MIGRATION = (
    Path(__file__).resolve().parents[2]
    / "alembic"
    / "versions"
    / "0082_harden_legacy_approval_digests.py"
)
MIGRATION_0080 = (
    Path(__file__).resolve().parents[2]
    / "alembic"
    / "versions"
    / "0080_canonical_effect_intent_admission.py"
)


def migration():
    spec = importlib.util.spec_from_file_location("_migration_0082", MIGRATION)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _result(value: int):
    return type("Result", (), {"scalar_one": lambda self: value})()


class _Context:
    @contextmanager
    def autocommit_block(self):
        yield


def test_0082_is_linear_and_replaces_both_digest_constraints(monkeypatch) -> None:
    item = migration()
    statements: list[str] = []
    drops: list[tuple[str, str]] = []
    pending: list[tuple[str, str, str]] = []
    actor_fks: list[object] = []
    bind = type("Bind", (), {"execute": lambda self, _statement, _params=None: _result(0)})()
    monkeypatch.setattr(item.op, "get_bind", lambda: bind)
    monkeypatch.setattr(item.op, "get_context", _Context)
    monkeypatch.setattr(item, "_verify_effect_authority_triggers", lambda _bind: None)
    monkeypatch.setattr(
        item.op,
        "drop_constraint",
        lambda name, table, **_kwargs: drops.append((name, table)),
    )
    monkeypatch.setattr(item.op, "execute", lambda statement: statements.append(str(statement)))
    monkeypatch.setattr(
        item,
        "_ensure_pending_check",
        lambda received, *, table, canonical_name, expression, expected_pg_tree: pending.append(
            (table, canonical_name, expression)
        ),
    )
    monkeypatch.setattr(item, "_ensure_actor_fk", lambda received: actor_fks.append(received))

    item.upgrade()

    assert item.revision == "0082_harden_approval_digests"
    assert item.down_revision == "0081_mfa_recovery_outbox"
    assert set(drops) == {
        ("ck_loop_checkpoint_effect_binding", "loop_checkpoint"),
        ("ck_approval_decision_effect_binding", "approval_decision"),
    }
    assert len(pending) == 2
    assert all("actor_user_id IS NOT NULL" in call[2] for call in pending[:1])
    assert actor_fks == [bind]
    assert "\n".join(statements).count("RENAME CONSTRAINT") == 2


def test_0082_refuses_malformed_existing_authority(monkeypatch) -> None:
    item = migration()
    bind = type("Bind", (), {"execute": lambda self, _statement, _params=None: _result(1)})()
    monkeypatch.setattr(item.op, "get_bind", lambda: bind)
    monkeypatch.setattr(item, "_verify_effect_authority_triggers", lambda _bind: None)
    with pytest.raises(RuntimeError, match="malformed retained approval authority"):
        item.upgrade()


def test_0082_uses_bounded_low_blocking_constraint_replacement() -> None:
    source = MIGRATION.read_text(encoding="utf-8")
    assert "SET LOCAL lock_timeout = '5s'" in source
    assert source.count("NOT VALID") >= 1
    assert "VALIDATE CONSTRAINT" in source
    assert "actor_user_id IS NULL OR actor_user_id = ''" in source


def test_0082_actor_fk_retry_requires_the_exact_public_users_authority(
    monkeypatch,
) -> None:
    item = migration()
    state = {
        "contype": "f",
        "convalidated": True,
        "targets_public_users": False,
        "local_columns": ["actor_user_id", "tenant_id"],
        "foreign_columns": ["id", "org_id"],
        "confdeltype": "r",
        "confupdtype": "a",
        "confmatchtype": "s",
        "condeferrable": False,
        "condeferred": False,
    }
    monkeypatch.setattr(item, "_constraint_state", lambda *_args, **_kwargs: state)
    bind = type("Bind", (), {"execute": lambda self, _statement: None})()
    with pytest.raises(RuntimeError, match="actor tenant authority FK"):
        item._ensure_actor_fk(bind)

    state["targets_public_users"] = True
    item._ensure_actor_fk(bind)

    state["foreign_columns"] = ["org_id", "id"]
    with pytest.raises(RuntimeError, match="actor tenant authority FK"):
        item._ensure_actor_fk(bind)


def test_0082_retry_refuses_an_altered_pending_check(monkeypatch) -> None:
    item = migration()
    state = {
        "contype": "c",
        "convalidated": True,
        "expression": "effect_digest IS NULL",
    }
    monkeypatch.setattr(item, "_constraint_state", lambda *_args, **_kwargs: state)
    bind = type("Bind", (), {"execute": lambda self, _statement: None})()

    with pytest.raises(RuntimeError, match="altered resumable constraint"):
        item._ensure_pending_check(
            bind,
            table="loop_checkpoint",
            canonical_name="ck_loop_checkpoint_effect_binding",
            expression=item._CHECKPOINT_BINDING,
            expected_pg_tree=item._CHECKPOINT_BINDING_PG_TREE,
        )


def test_0082_downgrade_refuses_to_weaken_retained_authority(monkeypatch) -> None:
    item = migration()
    bind = type("Bind", (), {"execute": lambda self, _statement: _result(1)})()
    monkeypatch.setattr(item.op, "get_bind", lambda: bind)
    with pytest.raises(RuntimeError, match="weaker digest constraint"):
        item.downgrade()


def test_0082_postgresql_constraints_match_orm_lowercase_sha256_shape() -> None:
    from app.db.cognitive_loop_models import ApprovalDecisionRow, LoopCheckpointRow

    expected = {
        "ck_loop_checkpoint_effect_binding": migration()._CHECKPOINT_BINDING,
        "ck_approval_decision_effect_binding": migration()._DECISION_BINDING,
    }
    for row in (LoopCheckpointRow, ApprovalDecisionRow):
        constraint = next(item for item in row.__table__.constraints if item.name in expected)
        compiled = str(
            constraint.sqltext.compile(
                dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
            )
        )

        def normalize(value: str) -> str:
            value = re.sub(r"\b(?:loop_checkpoint|approval_decision)\.", "", value.lower())
            value = re.sub(r"::(?:text|character varying)", "", value)
            value = re.sub(r"\s", "", value).replace("!=", "<>")
            return value.replace("trim(actor_user_id)", "trim(bothfromactor_user_id)")

        assert normalize(compiled) == normalize(expected[constraint.name])


def test_0082_upgrade_downgrade_reupgrade_preserves_linear_constraints(monkeypatch) -> None:
    item = migration()
    statements: list[str] = []
    creates: list[tuple[str, str]] = []
    verifications: list[object] = []
    pending: list[tuple[str, str]] = []
    bind = type("Bind", (), {"execute": lambda self, _statement, _params=None: _result(0)})()
    monkeypatch.setattr(item.op, "get_bind", lambda: bind)
    monkeypatch.setattr(item.op, "get_context", _Context)
    monkeypatch.setattr(
        item,
        "_verify_effect_authority_triggers",
        lambda received: verifications.append(received),
    )
    monkeypatch.setattr(item.op, "drop_constraint", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(item.op, "execute", lambda statement: statements.append(str(statement)))
    monkeypatch.setattr(
        item,
        "_ensure_pending_check",
        lambda _bind, *, table, canonical_name, expression, expected_pg_tree: pending.append(
            (table, canonical_name)
        ),
    )
    monkeypatch.setattr(item, "_ensure_actor_fk", lambda _bind: None)
    monkeypatch.setattr(
        item.op,
        "create_check_constraint",
        lambda name, table, _expression, **_kwargs: creates.append((name, table)),
    )

    item.upgrade()
    item.downgrade()
    item.upgrade()

    assert verifications == [bind, bind]
    assert creates == [
        ("ck_approval_decision_effect_binding", "approval_decision"),
        ("ck_loop_checkpoint_effect_binding", "loop_checkpoint"),
    ]
    assert pending == [
        ("loop_checkpoint", "ck_loop_checkpoint_effect_binding"),
        ("approval_decision", "ck_approval_decision_effect_binding"),
        ("loop_checkpoint", "ck_loop_checkpoint_effect_binding"),
        ("approval_decision", "ck_approval_decision_effect_binding"),
    ]


def test_0080_history_is_byte_immutable_and_0082_snapshots_its_trigger_contract() -> None:
    assert hashlib.sha256(MIGRATION_0080.read_bytes()).hexdigest() == (
        "92f97acd81bb97cde65ebe9492b4745505299721e751e9e2f471b410a14ab474"
    )
    source = MIGRATION_0080.read_text(encoding="utf-8")
    item = migration()
    for required in (
        "RAISE EXCEPTION 'effect authority fences are retained'",
        "RAISE EXCEPTION 'effect authority fence identity is immutable'",
        "RAISE EXCEPTION 'effect authority fence updates must advance monotonically'",
    ):
        assert required in source
        assert required in item.EFFECT_AUTHORITY_FENCE_GUARD_DDL
    for table in ("effect_approval_requests", "effect_approval_consumptions"):
        rendered = item.immutable_effect_authority_ddl(table)
        assert f"reject_{table}_mutation" in rendered
        assert f"{table} is retained immutable evidence" in rendered
        assert "reject_{table}_mutation" in source
        assert "{table} is retained immutable evidence" in source


def test_0082_trigger_verifier_accepts_only_exact_0080_authority_guards() -> None:
    item = migration()
    functions = {
        "trg_effect_authority_fence_guard": "guard_effect_authority_fence_mutation",
        "trg_effect_approval_requests_immutable": ("reject_effect_approval_requests_mutation"),
        "trg_effect_approval_consumptions_immutable": (
            "reject_effect_approval_consumptions_mutation"
        ),
    }

    class Result:
        def __init__(self, row):
            self.row = row

        def mappings(self):
            return self

        def one_or_none(self):
            return self.row

    class Bind:
        def execute(self, _statement, params):
            key = (params["table_name"].removeprefix("public."), params["trigger_name"])
            ddl = item.EFFECT_AUTHORITY_TRIGGER_DDLS[key]
            return Result(
                {
                    "tgenabled": "O",
                    "tgtype": 27,
                    "no_when": True,
                    "update_columns": "",
                    "proname": functions[params["trigger_name"]],
                    "lanname": "plpgsql",
                    "prosecdef": False,
                    "proc_schema": "public",
                    "prosrc": item._normalized_trigger_body(ddl),
                }
            )

    item._verify_effect_authority_triggers(Bind())

    class MissingBind:
        def execute(self, _statement, _params):
            return Result(None)

    with pytest.raises(RuntimeError, match="missing or altered effect authority trigger"):
        item._verify_effect_authority_triggers(MissingBind())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tgtype", 19),  # BEFORE ROW UPDATE only: DELETE would be unguarded.
        ("tgtype", 25),  # AFTER ROW UPDATE OR DELETE.
        ("tgtype", 26),  # statement-level BEFORE UPDATE OR DELETE.
        ("no_when", False),
        ("update_columns", "2"),
    ],
)
def test_0082_trigger_verifier_refuses_weakened_trigger_wiring(field, value) -> None:
    item = migration()

    class Result:
        def __init__(self, row):
            self.row = row

        def mappings(self):
            return self

        def one_or_none(self):
            return self.row

    class Bind:
        def execute(self, _statement, params):
            key = (params["table_name"].removeprefix("public."), params["trigger_name"])
            ddl = item.EFFECT_AUTHORITY_TRIGGER_DDLS[key]
            function = (
                "guard_effect_authority_fence_mutation"
                if params["trigger_name"] == "trg_effect_authority_fence_guard"
                else "reject_"
                + params["trigger_name"].removeprefix("trg_").removesuffix("_immutable")
                + "_mutation"
            )
            row = {
                "tgenabled": "O",
                "tgtype": 27,
                "no_when": True,
                "update_columns": "",
                "proname": function,
                "lanname": "plpgsql",
                "prosecdef": False,
                "proc_schema": "public",
                "prosrc": item._normalized_trigger_body(ddl),
            }
            row[field] = value
            return Result(row)

    with pytest.raises(RuntimeError, match="missing or altered effect authority trigger"):
        item._verify_effect_authority_triggers(Bind())
