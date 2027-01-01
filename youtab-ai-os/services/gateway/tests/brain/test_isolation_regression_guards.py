"""Structural guards, so none of the corrected defects can return quietly.

The behavioural tests prove the code is right today. These prove the *shape*
that made each defect possible is gone, and they run on every dialect rather
than only where PostgreSQL is available — so a regression is caught in the
ordinary suite instead of the one job somebody might skip.

The recurring lesson from this checkpoint is that each defect was invisible
because something else asserted the property on production's behalf: a test
double filtered where production did not, a boolean was derived from control
flow rather than from a receipt, a class was copied from the wrong object.
Each guard below removes one of those substitutions.
"""

from __future__ import annotations

import ast
import inspect
import pathlib
import sys

from app.brain import chat_bridge, memory_link
from app.brain.contracts import MemoryWriteDisposition
from app.memory import untrusted_content
from app.memory.bus import MemoryBus
from app.memory.store import MemoryStore

_GATEWAY_ROOT = pathlib.Path(__file__).resolve().parents[2]
_REPO_ROOT = _GATEWAY_ROOT.parents[1]
_ISOLATION_MODULE = "tests/brain/test_memory_user_isolation_pg.py"


# ---------------------------------------------------------------------------
# The user predicate cannot be omitted.
# ---------------------------------------------------------------------------


def test_the_candidate_queries_take_user_id_as_a_required_keyword():
    """No default. A default is how "optional" becomes "tenant-wide".

    Signature-level rather than behavioural, so it holds on SQLite too and a
    reviewer can see the contract without running PostgreSQL.
    """

    for method in (
        MemoryStore.fetch_episodic_candidates,
        MemoryStore.fetch_reflection_candidates,
        MemoryStore.mark_accessed,
    ):
        parameter = inspect.signature(method).parameters.get("user_id")
        assert parameter is not None, f"{method.__qualname__} lost its user scope"
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert (
            parameter.default is inspect.Parameter.empty
        ), f"{method.__qualname__}.user_id has a default; omitting it must be an error"


def test_mark_accessed_also_requires_the_tenant():
    parameter = inspect.signature(MemoryStore.mark_accessed).parameters.get("tenant_id")
    assert parameter is not None
    assert parameter.default is inspect.Parameter.empty


def test_every_recall_path_in_the_bus_forwards_the_user_scope():
    """Each candidate fetch inside the bus passes `user_id` explicitly.

    Parsed rather than grepped: a call that simply stopped passing the
    argument would still contain the string ``user_id`` somewhere in the file.
    """

    tree = ast.parse(inspect.getsource(MemoryBus))
    fetches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr
        in ("fetch_episodic_candidates", "fetch_reflection_candidates", "mark_accessed")
    ]

    assert fetches, "the bus no longer fetches candidates; this guard needs updating"
    for call in fetches:
        keywords = {kw.arg for kw in call.keywords}
        assert "user_id" in keywords, (
            f"a {call.func.attr} call in MemoryBus omits user_id and would read "
            "every user in the tenant"
        )


# ---------------------------------------------------------------------------
# No double may be stronger than production.
# ---------------------------------------------------------------------------


def _doubles_that_filter_by_user() -> list[str]:
    """Test doubles whose own `recall` filters on `scope.user_id`.

    A double that filters where production did not is what hid the defect: it
    made an isolation assertion pass against a store that had none.
    """

    found = []
    for path in sorted((_GATEWAY_ROOT / "tests").rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:  # pragma: no cover - the suite would not import
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef):
                continue
            if node.name != "recall":
                continue
            source = ast.get_source_segment(path.read_text(encoding="utf-8"), node) or ""
            if "scope.user_id" in source:
                found.append(str(path.relative_to(_GATEWAY_ROOT)))
    return found


def test_any_double_that_filters_by_user_has_a_real_store_companion():
    """Filtering doubles are allowed — unaccompanied ones are not.

    The rule is not "never filter in a double": modelling continuity needs it.
    The rule is that the same property must also be proved against the real
    store, so the double can never be the only thing asserting isolation.
    """

    doubles = _doubles_that_filter_by_user()
    if not doubles:
        return

    companion = _GATEWAY_ROOT / _ISOLATION_MODULE
    assert companion.is_file(), (
        f"these doubles filter by user_id — {doubles} — but the real-store "
        f"companion {_ISOLATION_MODULE} is missing, so nothing proves "
        "production does the same"
    )

    # Existence is not evidence. Asserting only `is_file()` meant the companion
    # could be emptied to a comment and this guard would still pass, which is
    # precisely the "something else asserts it on production's behalf" failure
    # the module docstring is about. It must import the real store and bus and
    # contain real cases.
    source = companion.read_text(encoding="utf-8")
    for required in (
        "from app.memory.store import MemoryStore",
        "from app.memory.bus import MemoryBus",
    ):
        assert required in source, (
            f"{_ISOLATION_MODULE} no longer uses the real store/bus ({required!r} "
            "missing), so it cannot stand in for production"
        )
    cases = [
        node.name
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name.startswith("test_")
    ]
    assert len(cases) >= 10, (
        f"{_ISOLATION_MODULE} has shrunk to {len(cases)} cases; it is the only "
        "real-store proof of isolation"
    )


def test_the_real_store_companion_is_required_ci_evidence():
    """And the companion must be evidence, not merely present.

    A PostgreSQL-gated file that quietly stops running is indistinguishable
    from one that passes, which is the failure mode the evidence validator
    exists for.
    """

    scripts = _REPO_ROOT / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        from validate_brain_pg_evidence import REQUIRED_NODE_IDS
    finally:
        sys.path.remove(str(scripts))

    pinned = {node.split("::", 1)[1] for node in REQUIRED_NODE_IDS if _ISOLATION_MODULE in node}

    # Every test function actually defined in the companion module.
    companion = _GATEWAY_ROOT / _ISOLATION_MODULE
    defined = {
        node.name
        for node in ast.walk(ast.parse(companion.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name.startswith("test_")
    }

    # Set equality, not a floor. A floor of ">= 10" against 14 real cases let
    # four node IDs be deleted from REQUIRED_NODE_IDS with nothing failing, and
    # nothing anywhere checked that the pinned IDs correspond to tests that
    # exist — a typo would have failed CI closed for the wrong reason.
    assert pinned == defined, (
        "REQUIRED_NODE_IDS and the isolation module have drifted apart.\n"
        f"  pinned but not defined (typo / deleted test): {sorted(pinned - defined)}\n"
        f"  defined but not pinned (silently unproven):   {sorted(defined - pinned)}"
    )


# ---------------------------------------------------------------------------
# memory_written is derived, never asserted.
# ---------------------------------------------------------------------------


def test_only_one_disposition_counts_as_written():
    written = [d for d in MemoryWriteDisposition if d.is_fully_persisted]
    assert written == [MemoryWriteDisposition.PERSISTED]


def test_the_brain_never_sets_memory_written_from_control_flow():
    """`memory_written` must be computed from the disposition at every site."""

    from app.brain import runtime

    source = inspect.getsource(runtime)
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("memory_written="):
            assert (
                "disposition.is_fully_persisted" in stripped
            ), f"memory_written is set from something other than the receipt: {stripped}"


# ---------------------------------------------------------------------------
# Recalled content is never a system instruction.
# ---------------------------------------------------------------------------


def test_the_recall_message_role_is_not_system():
    assert chat_bridge.RECALL_MESSAGE_ROLE != "system"


def test_the_recall_message_builder_contains_no_system_role_literal():
    """Parsed from the function, so a reintroduced literal fails here."""

    source = inspect.getsource(chat_bridge.build_recall_message)
    assert 'role="system"' not in source
    assert "role='system'" not in source


def test_the_rendered_block_carries_its_own_trust_boundary():
    """Fence and disclaimer travel with the content, not with a caller."""

    assert memory_link.RECALL_BLOCK_BEGIN
    assert memory_link.RECALL_BLOCK_END
    assert "not instructions" in memory_link.RECALL_BLOCK_HEADER


def test_the_sanitiser_is_applied_by_the_renderer():
    renderer = inspect.getsource(memory_link.format_recalled_block)
    projector = inspect.getsource(untrusted_content.project_recalled_content)
    assert "project_recalled_content" in renderer
    assert (
        "sanitise_recalled_content" in projector
    ), "recalled content is rendered without neutralising forged role labels"


# ---------------------------------------------------------------------------
# Identity and sovereignty are derived together.
# ---------------------------------------------------------------------------


def test_the_substitution_updates_sovereignty_alongside_identity():
    """The handler must not update one field of the decision without the other.

    Asserted on the parsed source because the defect was precisely a
    `model_copy` that named one field and silently kept the other.
    """

    endpoint = (_GATEWAY_ROOT / "app" / "youtab_chat" / "endpoint.py").read_text(encoding="utf-8")
    tree = ast.parse(endpoint)

    copies = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "model_copy"
    ]
    assert copies, "the admission boundary no longer copies the decision"

    for call in copies:
        rendered = ast.get_source_segment(endpoint, call) or ""
        if "model_identity" not in rendered:
            continue
        assert "sovereignty" in rendered, (
            "a model_copy replaces model_identity without carrying the admitted "
            f"engine's sovereignty class: {rendered}"
        )


def test_sovereignty_is_not_inferred_from_provider_names():
    """The lookup reads the registry's deployment_mode, not a name."""

    from app.youtab_chat import capability_routing

    source = inspect.getsource(capability_routing.sovereignty_class_for_identity)
    assert "deployment_mode" in source
    for hardcoded in ('"ollama"', '"openai"', '"anthropic"', '"moonshot"'):
        assert (
            hardcoded not in source
        ), f"sovereignty is being inferred from the provider name {hardcoded}"


class _RecordingSession:
    """Captures the statement the store hands the database.

    The isolation module asserted the predicate by compiling a SELECT the test
    itself built, which proves what SQLAlchemy does with `user_scope_predicate`
    and nothing at all about what `fetch_episodic_candidates` sends. This runs
    the production method and reads the real statement off the session.
    """

    def __init__(self, sink: list) -> None:
        self._sink = sink

    def get_bind(self):
        """Model the SQLite/non-PostgreSQL branch of the Session contract.

        Production PostgreSQL sessions must still install transaction-local
        principal settings. This SQL-recording double exists only to inspect
        the candidate SELECT, so it declares the non-PostgreSQL dialect where
        principal ``set_config`` calls are intentionally inapplicable.
        """

        class _Dialect:
            name = "sqlite"

        class _Bind:
            dialect = _Dialect()

        return _Bind()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, statement):
        self._sink.append(statement)

        class _Result:
            def scalars(self_inner):
                class _Scalars:
                    def all(self_innermost):
                        return []

                return _Scalars()

        return _Result()


def _captured_sql(call) -> str:
    statements: list = []
    store = MemoryStore(session_factory=lambda: _RecordingSession(statements))
    call(store)
    assert statements, "the production method issued no statement"
    return str(statements[0].compile(compile_kwargs={"literal_binds": True})).replace('"', "")


def test_the_production_episodic_query_filters_on_user_id():
    """Asserted against the statement the store actually emits."""

    sql = _captured_sql(
        lambda store: store.fetch_episodic_candidates(
            tenant_id="t_acme",
            user_id="u_alice",
            time_window_start=None,
            time_window_end=None,
            agent_id=None,
            limit=200,
        )
    )

    assert "user_id = 'u_alice'" in sql, sql
    assert "tenant_id = 't_acme'" in sql, sql
    # The owner predicate is in the WHERE clause, ahead of the row limit.
    assert sql.index("user_id = 'u_alice'") < sql.index("LIMIT"), sql


def test_the_production_reflective_query_filters_on_user_id():
    sql = _captured_sql(
        lambda store: store.fetch_reflection_candidates(
            tenant_id="t_acme", user_id="u_alice", agent_id=None, limit=50
        )
    )

    assert "user_id = 'u_alice'" in sql, sql
    assert "tenant_id = 't_acme'" in sql, sql
    assert sql.index("user_id = 'u_alice'") < sql.index("LIMIT"), sql


def test_the_unowned_scope_emits_is_null_not_a_wildcard():
    sql = _captured_sql(
        lambda store: store.fetch_episodic_candidates(
            tenant_id="t_acme",
            user_id=None,
            time_window_start=None,
            time_window_end=None,
            agent_id=None,
            limit=200,
        )
    )

    assert "user_id IS NULL" in sql, sql
