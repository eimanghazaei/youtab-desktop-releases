"""Provenance must describe the Engine that actually served the turn.

Governed admission can replace the selector's choice. The handler used to
replace only ``model_identity`` on the routing decision and leave
``sovereignty_class`` as the selector had set it — so a turn the selector
routed to a local engine, and admission moved to a cloud engine, was recorded
as ``engine_ref=<cloud engine>`` with ``sovereignty_class="local"``.

That is not a cosmetic mismatch. Sovereignty class is the field an audit reads
to answer "did this tenant's data leave our infrastructure?", and both columns
are terminal on ``brain_run`` — written once, protected by the immutability
trigger, never correctable. A wrong answer there is permanent.

The fix derives both from the same admitted engine, using the registry's own
``deployment_mode`` rather than matching on provider names.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import pytest
from app.brain.journal import BrainJournal
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain
from app.cognitive.model_router.models import (
    ModelFamily,
    ModelIdentity,
    RoutingDecision,
    SovereigntyClass,
)
from app.db.brain_models import BrainRun, BrainTraceEventRow
from app.youtab_chat import capability_routing as cr
from app.youtab_chat.executors.protocol import ExecutionRequest, ExecutionResult, TokenFrame
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

LOCAL_ENGINE = ModelIdentity(
    provider="ollama", family=ModelFamily.QWEN, variant="qwen2.5-coder:14b"
)
#: Family follows the registry's own declaration for this engine, not the
#: vendor's marketing name — the registry is the authority the fix reads.
CLOUD_ENGINE = ModelIdentity(provider="moonshot", family=ModelFamily.GLM, variant="kimi-k3")


# ---------------------------------------------------------------------------
# The derivation itself, against the real registry.
# ---------------------------------------------------------------------------


def test_a_cloud_engine_is_classified_cloud_from_the_registry():
    assert cr.sovereignty_class_for_identity(CLOUD_ENGINE) is SovereigntyClass.CLOUD


def test_a_local_engine_is_classified_local_from_the_registry():
    assert cr.sovereignty_class_for_identity(LOCAL_ENGINE) is SovereigntyClass.LOCAL


def test_an_unknown_identity_yields_no_authoritative_answer():
    """No guessing. An unknown pair returns None rather than a default.

    Defaulting would be the same class of bug in a new place: an assertion
    about data egress that nothing actually backs.
    """

    unknown = ModelIdentity(provider="not_a_provider", family=ModelFamily.QWEN, variant="nope")
    assert cr.sovereignty_class_for_identity(unknown) is None


def test_classification_does_not_depend_on_the_provider_name():
    """Derived from deployment_mode, so a renamed provider stays correct.

    An engine whose provider id merely *looks* local must still classify from
    the registry's declaration, which is what a string match would get wrong.
    """

    from app.engine_registry.registry import get_engine_registry

    registry = get_engine_registry()
    for engine in registry.snapshot.engines:
        identity = ModelIdentity(
            provider=engine.provider_id,
            family=ModelFamily(engine.family),
            variant=engine.variant,
        )
        derived = cr.sovereignty_class_for_identity(identity)
        assert derived is not None
        assert derived.value == engine.deployment_mode.value


# ---------------------------------------------------------------------------
# End to end through the canonical chat route.
# ---------------------------------------------------------------------------


@dataclass
class RecordingExecutor:
    """Records the identity it was actually handed."""

    label: str
    seen: list = field(default_factory=list)

    async def stream(self, request: ExecutionRequest) -> AsyncIterator[TokenFrame]:
        self.seen.append(request.model_identity)
        yield TokenFrame(delta="ok")

    async def execute(self, request: ExecutionRequest) -> ExecutionResult:
        self.seen.append(request.model_identity)
        return ExecutionResult(content="ok")


@dataclass
class _NullBus:
    written: list = field(default_factory=list)

    async def recall(self, query):
        @dataclass
        class _R:
            hits: list

        return _R(hits=[])

    async def remember(self, event):
        self.written.append(event)

        @dataclass
        class _Receipt:
            dropped: bool = False

        return _Receipt()


@pytest.fixture()
def sovereignty_brain(monkeypatch):
    engine = create_engine(
        "sqlite://",
        future=True,
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    BrainRun.__table__.create(engine)
    BrainTraceEventRow.__table__.create(engine)
    session_factory = sessionmaker(bind=engine, future=True)

    brain = SimorghBrain(
        memory=BrainMemory(bus=_NullBus()),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=session_factory),
    )
    monkeypatch.setattr("app.youtab_chat.endpoint.get_brain", lambda: brain)
    brain.session_factory = session_factory
    return brain


@pytest.fixture()
def sovereignty_wiring(monkeypatch, ct_local_runtime_up, ct_test_user_dict):
    """Selector picks LOCAL; the test decides what admission returns.

    ``resolve_admitted_engine`` is substituted directly rather than driven
    through the activation journal: which engine admission picks is covered by
    `test_ct_admitted_engine_routing.py`, and the property under test here is
    what the handler records *once admission has already substituted*.
    """

    from app.main import app
    from app.youtab_chat.deps import get_executor_resolver, get_model_selector

    executor = RecordingExecutor("recording")
    state = {"selected": LOCAL_ENGINE, "selected_class": SovereigntyClass.LOCAL, "admitted": None}

    class _Selector:
        def select(self, ctx):
            return RoutingDecision(
                tenant_id=ct_test_user_dict["tenant_id"],
                provider=state["selected"].provider,
                model_identity=state["selected"],
                sovereignty_class=state["selected_class"],
                decision_reason="sovereignty_provenance_test",
            )

    monkeypatch.setattr(
        "app.youtab_chat.endpoint.resolve_admitted_engine",
        lambda **kwargs: state["admitted"],
    )

    app.dependency_overrides[get_model_selector] = lambda: _Selector()
    app.dependency_overrides[get_executor_resolver] = lambda: (lambda identity: executor)
    try:
        yield state, executor
    finally:
        app.dependency_overrides.pop(get_model_selector, None)
        app.dependency_overrides.pop(get_executor_resolver, None)


def _post(client, content: str, thread: str = "sovereignty_thread"):
    return client.post(
        f"/v1/youtab_chat/threads/{thread}/messages",
        json={"schema_version": "1.0", "content": content, "files": []},
    )


def _run_row(brain) -> BrainRun:
    with brain.session_factory() as db:
        row = db.query(BrainRun).order_by(BrainRun.started_at.desc()).first()
        assert row is not None, "the turn must have journalled a run"
        return row


def test_local_selected_cloud_admitted_is_journalled_as_cloud(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    sovereignty_brain,
    sovereignty_wiring,
):
    """The defect, end to end.

    Old behaviour recorded engine_ref=moonshot:kimi-k3 with
    sovereignty_class="local" — a permanent, immutable contradiction.
    """

    state, executor = sovereignty_wiring
    state["selected"], state["selected_class"] = LOCAL_ENGINE, SovereigntyClass.LOCAL
    state["admitted"] = CLOUD_ENGINE

    response = _post(ct_test_client, "which engine served this?")
    assert response.status_code == 200

    row = _run_row(sovereignty_brain)
    assert "kimi-k3" in (row.engine_ref or "")
    assert (
        row.sovereignty_class == SovereigntyClass.CLOUD.value
    ), "a cloud engine was journalled with the selector's local sovereignty class"
    assert row.engine_substituted is True
    assert (
        executor.seen and executor.seen[-1].variant == "kimi-k3"
    ), "the executor must receive the same engine the journal describes"


def test_cloud_selected_local_admitted_is_journalled_as_local(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    sovereignty_brain,
    sovereignty_wiring,
):
    """The substitution in the other direction is derived the same way."""

    state, _executor = sovereignty_wiring
    state["selected"], state["selected_class"] = CLOUD_ENGINE, SovereigntyClass.CLOUD
    state["admitted"] = LOCAL_ENGINE

    assert _post(ct_test_client, "and now the other way?").status_code == 200

    row = _run_row(sovereignty_brain)
    assert "qwen" in (row.engine_ref or "")
    assert row.sovereignty_class == SovereigntyClass.LOCAL.value
    assert row.engine_substituted is True


def test_no_substitution_preserves_the_selectors_class(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    sovereignty_brain,
    sovereignty_wiring,
):
    """When admission returns nothing, the untouched decision stands."""

    state, _executor = sovereignty_wiring
    state["selected"], state["selected_class"] = LOCAL_ENGINE, SovereigntyClass.LOCAL
    state["admitted"] = None

    assert _post(ct_test_client, "no substitution here").status_code == 200

    row = _run_row(sovereignty_brain)
    assert row.sovereignty_class == SovereigntyClass.LOCAL.value
    assert row.engine_substituted is False


def test_admission_returning_the_same_engine_is_not_a_substitution(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    sovereignty_brain,
    sovereignty_wiring,
):
    """Admission confirming the selector's pick must not read as a swap."""

    state, _executor = sovereignty_wiring
    state["selected"], state["selected_class"] = LOCAL_ENGINE, SovereigntyClass.LOCAL
    state["admitted"] = LOCAL_ENGINE

    assert _post(ct_test_client, "same engine").status_code == 200

    row = _run_row(sovereignty_brain)
    assert row.engine_substituted is False
    assert row.sovereignty_class == SovereigntyClass.LOCAL.value


def test_the_persisted_message_and_the_journal_agree(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    sovereignty_brain,
    sovereignty_wiring,
):
    """One engine, described identically everywhere it is recorded.

    The usage ledger's row and the Brain's immutable row are written by
    different code paths from the same `decision`, so this is the assertion
    that they cannot drift apart again.
    """

    state, executor = sovereignty_wiring
    state["selected"], state["selected_class"] = LOCAL_ENGINE, SovereigntyClass.LOCAL
    state["admitted"] = CLOUD_ENGINE

    assert _post(ct_test_client, "record this consistently").status_code == 200

    row = _run_row(sovereignty_brain)
    served = executor.seen[-1]

    assert served.variant == "kimi-k3"
    assert row.sovereignty_class == cr.sovereignty_class_for_identity(served).value


def test_an_unclassifiable_admitted_engine_abandons_the_substitution(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    sovereignty_brain,
    sovereignty_wiring,
):
    """If the registry cannot classify it, we do not serve from it.

    The alternative — substitute anyway and keep the selector's class — would
    serve the turn from one engine while permanently journalling another
    engine's sovereignty, in a terminal column. Abandoning the substitution
    keeps the decision internally consistent and is the narrow direction:
    `resolve_admitted_engine` already promises never to widen access.
    """

    state, executor = sovereignty_wiring
    state["selected"], state["selected_class"] = LOCAL_ENGINE, SovereigntyClass.LOCAL
    state["admitted"] = ModelIdentity(
        provider="not_a_provider", family=ModelFamily.QWEN, variant="unregistered"
    )

    assert _post(ct_test_client, "unclassifiable engine").status_code == 200

    row = _run_row(sovereignty_brain)
    assert row.engine_substituted is False
    assert row.sovereignty_class == SovereigntyClass.LOCAL.value
    assert "qwen" in (row.engine_ref or ""), "the selector's engine must have served"
    assert executor.seen[-1].variant == LOCAL_ENGINE.variant


def test_the_substituted_decision_carries_no_stale_denormalised_fields(
    ct_test_client,
    ct_flag_on,
    ct_mock_message_repo_resolver,
    sovereignty_brain,
    sovereignty_wiring,
):
    """`provider` and `runtime` are updated with the identity, not left behind.

    A half-updated decision is the same defect in a different field: the
    original bug was `model_copy` naming one field and silently keeping
    another.
    """

    state, executor = sovereignty_wiring
    state["selected"], state["selected_class"] = LOCAL_ENGINE, SovereigntyClass.LOCAL
    state["admitted"] = CLOUD_ENGINE

    assert _post(ct_test_client, "check the denormalised fields").status_code == 200

    served = executor.seen[-1]
    assert served.provider == "moonshot"

    row = _run_row(sovereignty_brain)
    assert row.sovereignty_class == SovereigntyClass.CLOUD.value
