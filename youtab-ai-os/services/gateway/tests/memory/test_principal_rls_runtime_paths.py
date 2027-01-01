"""Runtime principal propagation required by FORCE RLS."""

from __future__ import annotations

from contextlib import nullcontext
from uuid import UUID

from app.memory import store as store_module
from app.memory.store import MemoryStore
from app.memory.types import MemoryKind


class _Rows:
    def scalars(self):
        return self

    def all(self):
        return []

    def __iter__(self):
        return iter(())


class _Session:
    def __init__(self) -> None:
        self.statements = []
        self.committed = False

    def execute(self, statement, *_args, **_kwargs):
        self.statements.append(statement)
        return _Rows()

    def commit(self) -> None:
        self.committed = True


def test_derived_recall_binds_exact_agent_principal(monkeypatch) -> None:
    session = _Session()
    bound = []
    monkeypatch.setattr(
        store_module,
        "_bind_memory_principal",
        lambda _db, **context: bound.append(context),
    )
    store = MemoryStore(session_factory=lambda: nullcontext(session))

    assert (
        store.fetch_semantic_candidates(
            tenant_id="tenant-a",
            user_id=None,
            agent_id="agent-a",
            limit=10,
        )
        == []
    )

    assert bound == [
        {
            "tenant_id": "tenant-a",
            "user_id": None,
            "agent_id": "agent-a",
            "workspace": None,
        }
    ]


def test_tenant_only_scope_remains_a_bound_unowned_partition() -> None:
    from app.db.principal_context import DatabasePrincipalContext

    assert DatabasePrincipalContext(tenant_id="tenant-a").tenant_id == "tenant-a"


def test_soft_forget_uses_the_injected_maintenance_session(monkeypatch) -> None:
    runtime_session = _Session()
    maintenance_session = _Session()
    store = MemoryStore(
        session_factory=lambda: nullcontext(runtime_session),
        maintenance_session_factory=lambda: nullcontext(maintenance_session),
    )
    seen = []
    monkeypatch.setattr(
        store,
        "_apply_disposition",
        lambda _ref, **kwargs: seen.append(kwargs) or "archived",
    )

    from app.memory.types import MemoryRef

    outcome = store.soft_forget(
        MemoryRef(
            id=UUID("d73e4585-6ec3-4d79-ae62-c1e7ca9055d1"),
            kind=MemoryKind.EPISODIC,
            tenant_id="tenant-a",
        ),
        "decay",
    )

    assert outcome == "archived"
    assert seen[0]["session_factory"] is store._maintenance_session_factory


def test_mark_accessed_preserves_agent_and_filters_the_update(monkeypatch) -> None:
    session = _Session()
    bound = []
    monkeypatch.setattr(
        store_module,
        "_bind_memory_principal",
        lambda _db, **context: bound.append(context),
    )
    store = MemoryStore(session_factory=lambda: nullcontext(session))

    store.mark_accessed(
        kind=MemoryKind.SEMANTIC,
        ids=["memory-a"],
        tenant_id="tenant-a",
        user_id=None,
        agent_id="agent-a",
    )

    assert bound[0]["agent_id"] == "agent-a"
    assert session.committed
    compiled = str(session.statements[-1].compile(compile_kwargs={"literal_binds": True}))
    assert "memory_semantic.agent_id = 'agent-a'" in compiled
    assert "memory_semantic.user_id IS NULL" in compiled
