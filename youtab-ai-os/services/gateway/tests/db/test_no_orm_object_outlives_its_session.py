"""No ORM instance may be read after the session that loaded it is closed.

The defect this exists for
--------------------------
``handle_twilio_stream`` loaded the ``VoiceCall`` row, extracted what it needed,
committed a ``stream_opened`` event, closed the session in a ``finally`` — and
then, forty lines later and outside the ``try``, read one more attribute off the
same instance::

    db = SessionLocal()
    try:
        row = db.get(VoiceCall, call_id)
        ...
        db.commit()          # expire_on_commit defaults True: every attribute expired
    finally:
        db.close()           # and now the instance is detached
    ...
    instructions=_resolve_instructions(
        agent_spec, getattr(row, "call_instructions", None)    # <- raises
    ),

``getattr(..., None)`` does not help: its default only swallows ``AttributeError``,
and ``call_instructions`` is a real mapped column, so the access is a refresh
attempt on a detached instance and SQLAlchemy raises ``DetachedInstanceError``.
The exception escaped the ASGI handler, the WebSocket was torn down, Twilio
reported 31921, and **every Agent Call ended about 250ms after it connected**.

Why a unit test could not have caught it
---------------------------------------
Every test that mocks the session hands back a plain object with real
attributes, and a plain object has no session to be detached from. The bug is a
property of the *lifetime*, not of the logic, so it is invisible to any test
that does not use a real session.

Why this is a static check and not one more case
------------------------------------------------
Fixing the one line would leave the shape intact everywhere else. This walks
every module and fails on the shape itself, so the next handler that reads an
instance after its ``finally: db.close()`` fails here rather than in production
on a paying customer's call.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[2] / "app"

#: Calls that hand back a mapped instance (or a list of them). Matched on the
#: method name, because the receiver is a session under a dozen different local
#: names across this codebase (`db`, `session`, `database`, `s`).
LOADERS = frozenset({"get", "first", "one", "one_or_none", "scalar", "scalars", "all"})

#: Attribute names that are never a mapped column — reading one of these off a
#: detached instance cannot emit SQL, so it cannot raise. `__class__` and
#: friends are resolved from the type, not the instance state.
INERT = frozenset({"__class__", "__dict__", "__module__"})


def _modules() -> list[Path]:
    return sorted(p for p in APP.rglob("*.py") if "__pycache__" not in p.parts)


#: Methods no dict, set or list has. Used to decide whether `with X() as y` is
#: holding a Session, without hardcoding `SessionLocal` — the codebase also
#: reaches sessions through other factories, and a guard that only knows one
#: spelling stops guarding the moment someone adds a second.
SESSION_TELLS = frozenset({"commit", "query", "flush", "refresh", "execute", "rollback"})


def _closes_a_session(node: ast.Try) -> str | None:
    """The session name this ``try`` closes in its ``finally``, if any."""
    for stmt in ast.walk(ast.Module(body=node.finalbody, type_ignores=[])):
        if (
            isinstance(stmt, ast.Call)
            and isinstance(stmt.func, ast.Attribute)
            and stmt.func.attr == "close"
            and isinstance(stmt.func.value, ast.Name)
        ):
            return stmt.func.value.id
    return None


def _session_bound_by(node: ast.With | ast.AsyncWith) -> str | None:
    """The session name a ``with``/``async with`` binds, if it binds one.

    ``with SessionLocal() as db:`` closes the session on exit exactly as a
    ``finally`` does — but it does NOT unbind ``db`` or anything loaded from it.
    Python scopes names to the function, not the block, so::

        with SessionLocal() as db:
            row = db.get(VoiceCall, call_id)
            db.commit()
        return row.call_instructions      # detached, identical defect

    is the same bug in the shape this codebase uses 44 times. The first version
    of this sweep looked only at ``try``/``finally`` and would have passed all
    44 of them, which is how a guard reports a clean audit while guarding
    nothing.

    Identified by behaviour rather than by the factory's name: whatever is bound
    counts as a session if the block calls something on it that no dict, set or
    list has.
    """
    for item in node.items:
        target = item.optional_vars
        if not isinstance(target, ast.Name):
            continue
        for inner in ast.walk(node):
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Attribute)
                and inner.func.attr in SESSION_TELLS
                and isinstance(inner.func.value, ast.Name)
                and inner.func.value.id == target.id
            ):
                return target.id
    return None


def _instances_loaded_from(session: str, node: ast.stmt) -> set[str]:
    """Names bound inside the block from a query on that session."""
    found: set[str] = set()
    for stmt in ast.walk(node):
        if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Call):
            continue
        func = stmt.value.func
        if not isinstance(func, ast.Attribute) or func.attr not in LOADERS:
            continue
        # Walk back down the chain — `db.query(X).filter(...).first()` — to see
        # whether this session is the root of it.
        root = func.value
        while isinstance(root, ast.Call):
            root = root.func
            if isinstance(root, ast.Attribute):
                root = root.value
        if not (isinstance(root, ast.Name) and root.id == session):
            continue
        for target in stmt.targets:
            if isinstance(target, ast.Name):
                found.add(target.id)
    return found


def _reads_after(names: set[str], statements: list[ast.stmt]) -> list[tuple[str, int]]:
    """Every attribute read of a tracked name in the statements that follow."""
    hits: list[tuple[str, int]] = []
    for statement in statements:
        for node in ast.walk(statement):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in names
                and node.attr not in INERT
            ):
                hits.append((f"{node.value.id}.{node.attr}", node.lineno))
            # `getattr(row, "col", None)` is the same read wearing a hat, and it
            # is exactly how the production defect was written.
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in names
            ):
                label = getattr(node.args[1], "value", "?") if len(node.args) > 1 else "?"
                hits.append((f"getattr({node.args[0].id}, {label!r})", node.lineno))
    return hits


def _offences(module: Path) -> list[str]:
    tree = ast.parse(module.read_text(encoding="utf-8"), filename=str(module))
    out: list[str] = []
    for scope in ast.walk(tree):
        body = getattr(scope, "body", None)
        if not isinstance(body, list):
            continue
        for index, statement in enumerate(body):
            if isinstance(statement, ast.Try):
                session = _closes_a_session(statement)
                closer = f"{session}.close()" if session else ""
            elif isinstance(statement, (ast.With, ast.AsyncWith)):
                session = _session_bound_by(statement)
                closer = f"the `with` block that owns {session}" if session else ""
            else:
                continue
            if session is None:
                continue
            tracked = _instances_loaded_from(session, statement)
            if not tracked:
                continue
            for name, line in _reads_after(tracked, body[index + 1 :]):
                out.append(
                    f"{module.relative_to(APP.parent)}:{line}: {name} is read after "
                    f"{closer}; the instance is detached by then"
                )
    return out


def test_the_detector_finds_the_shape_it_was_written_for(tmp_path) -> None:
    """A control run. Without it, a broken detector reports a clean sweep."""
    sample = tmp_path / "app" / "sample.py"
    sample.parent.mkdir(parents=True)
    sample.write_text(
        "def handler(call_id):\n"
        "    db = SessionLocal()\n"
        "    try:\n"
        "        row = db.get(VoiceCall, call_id)\n"
        "        db.commit()\n"
        "    finally:\n"
        "        db.close()\n"
        "    return getattr(row, 'call_instructions', None)\n",
        encoding="utf-8",
    )
    global APP
    original, APP = APP, sample.parent
    try:
        offences = _offences(sample)
    finally:
        APP = original
    assert offences, "the detector cannot see the production defect it was written for"
    assert "call_instructions" in offences[0]


def test_a_read_inside_the_session_is_not_reported(tmp_path) -> None:
    """The other half of the control: no false positive on the correct shape."""
    sample = tmp_path / "app" / "ok.py"
    sample.parent.mkdir(parents=True)
    sample.write_text(
        "def handler(call_id):\n"
        "    db = SessionLocal()\n"
        "    try:\n"
        "        row = db.get(VoiceCall, call_id)\n"
        "        instructions = row.call_instructions\n"
        "        db.commit()\n"
        "    finally:\n"
        "        db.close()\n"
        "    return instructions\n",
        encoding="utf-8",
    )
    assert _offences(sample) == []


def _offences_for(tmp_path: Path, name: str, source: str) -> list[str]:
    sample = tmp_path / "app" / name
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_text(source, encoding="utf-8")
    global APP
    original, APP = APP, sample.parent
    try:
        return _offences(sample)
    finally:
        APP = original


def test_the_detector_sees_the_same_defect_in_a_with_block(tmp_path) -> None:
    """The shape the first version of this sweep was blind to.

    A `with SessionLocal() as db:` closes the session on exit just as a
    `finally` does, and does NOT unbind anything loaded inside it — Python
    scopes names to the function, not the block. This codebase uses that form
    44 times, and every one of them passed the try/finally-only version.
    """
    offences = _offences_for(
        tmp_path,
        "with_form.py",
        "def handler(call_id):\n"
        "    with SessionLocal() as db:\n"
        "        row = db.get(VoiceCall, call_id)\n"
        "        db.commit()\n"
        "    return row.call_instructions\n",
    )
    assert offences, "a detached read after a `with` block is not detected"
    assert "call_instructions" in offences[0]


def test_an_async_with_block_is_covered_too(tmp_path) -> None:
    offences = _offences_for(
        tmp_path,
        "async_with_form.py",
        "async def handler(call_id):\n"
        "    async with SessionLocal() as db:\n"
        "        row = db.get(VoiceCall, call_id)\n"
        "        db.commit()\n"
        "    return row.call_instructions\n",
    )
    assert offences, "`async with` escapes the sweep"


def test_a_read_inside_a_with_block_is_not_reported(tmp_path) -> None:
    assert (
        _offences_for(
            tmp_path,
            "with_ok.py",
            "def handler(call_id):\n"
            "    with SessionLocal() as db:\n"
            "        row = db.get(VoiceCall, call_id)\n"
            "        brief = row.call_instructions\n"
            "        db.commit()\n"
            "    return brief\n",
        )
        == []
    )


def test_a_with_block_that_holds_no_session_is_not_reported(tmp_path) -> None:
    """No false positive on `with open(...)`, or on any other context manager.

    A session is identified by behaviour — a method no dict, set or list has —
    rather than by the factory's name, so a mapping that happens to be reached
    through `.get()` inside a `with` is not mistaken for one.
    """
    assert (
        _offences_for(
            tmp_path,
            "not_a_session.py",
            "def handler(key):\n"
            "    with open('f.json') as fh:\n"
            "        data = json.load(fh)\n"
            "    row = data.get(key)\n"
            "    return row.anything\n",
        )
        == []
    )


def test_the_sweep_actually_reaches_both_session_shapes() -> None:
    """A clean audit is only worth what the recogniser covers.

    Every test above proves the detector fires on a defect it is shown. None of
    them proves it fires on THIS codebase — a recogniser that quietly matches
    nothing real reports 500 green modules and guards none of them. That is not
    hypothetical: the first version of this file matched zero `with` blocks and
    reported a clean sweep across all 44 of them.

    So the counts are asserted. The floors sit below what is there today, since
    the number moves with ordinary work; they are here to catch a recogniser
    that has stopped recognising, not to pin an exact figure.
    """
    tries = withs = 0
    for module in _modules():
        tree = ast.parse(module.read_text(encoding="utf-8"), filename=str(module))
        for node in ast.walk(tree):
            if isinstance(node, ast.Try) and _closes_a_session(node):
                tries += 1
            elif isinstance(node, (ast.With, ast.AsyncWith)) and _session_bound_by(node):
                withs += 1

    assert tries >= 100, f"only {tries} try/finally session blocks recognised"
    assert withs >= 40, f"only {withs} with-block sessions recognised"


@pytest.mark.parametrize("module", _modules(), ids=lambda p: str(p.relative_to(APP)))
def test_no_module_reads_an_orm_instance_after_closing_its_session(module: Path) -> None:
    offences = _offences(module)
    assert not offences, "\n".join(offences)
