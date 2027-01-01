"""Backward-compatibility contract for the renamed agent exceptions (#551).

Eight agent exception classes were renamed to carry the PEP 8 / ruff-N818
``Error`` suffix. Every historical public name is retained INDEFINITELY as an
alias bound to the exact same class object. This module is the executable
contract for that promise:

* the old public name still imports (from its module and from re-export
  packages) and the new canonical name imports;
* ``old is new`` — one class object, so there is no second identity to diverge;
* raising the canonical class is caught by ``except OldName`` and raising via
  the old name is caught by ``except NewName`` (a direct consequence of the
  shared identity, asserted explicitly so a future edit that split them fails);
* the class' ``__name__`` is the canonical ``*Error`` spelling;
* both spellings appear in ``__all__`` for the modules that publish one.

If any assertion here fails, the compatibility contract has been broken and the
change must not merge.
"""

from __future__ import annotations

import importlib

import pytest

# (module, old_public_name, canonical_error_name)
CASES = [
    ("app.agents.permissions", "PermissionDenied", "PermissionDeniedError"),
    ("app.agents.budgets", "BudgetExceeded", "BudgetExceededError"),
    ("app.agents.grants", "GrantExhausted", "GrantExhaustedError"),
    ("app.agents.child_runtime", "ChildDelegationRefused", "ChildDelegationRefusedError"),
    ("app.agents.goal_runtime", "GoalCancellationRequested", "GoalCancellationRequestedError"),
    ("app.agents.goal_runtime", "GoalDeadlineExpired", "GoalDeadlineExpiredError"),
    ("app.agents.tools.registry", "IncompatibleToolMajor", "IncompatibleToolMajorError"),
    ("app.agents.strategies.registry", "UnknownStrategy", "UnknownStrategyError"),
]

# Re-export packages that must surface both spellings too.
REEXPORTS = [
    ("app.agents.tools", "IncompatibleToolMajor", "IncompatibleToolMajorError"),
    ("app.agents.strategies", "UnknownStrategy", "UnknownStrategyError"),
]

# Modules that publish an __all__ carrying these names.
ALL_EXPORTERS = {
    "app.agents.grants": ("GrantExhausted", "GrantExhaustedError"),
    "app.agents.child_runtime": ("ChildDelegationRefused", "ChildDelegationRefusedError"),
    "app.agents.tools.registry": ("IncompatibleToolMajor", "IncompatibleToolMajorError"),
    "app.agents.tools": ("IncompatibleToolMajor", "IncompatibleToolMajorError"),
    "app.agents.strategies": ("UnknownStrategy", "UnknownStrategyError"),
}


def _construct(cls: type[BaseException]) -> BaseException:
    """Build a valid instance regardless of the class' constructor shape."""
    if cls.__name__ == "GrantExhaustedError":
        return cls("refused", ledger_run_id="r1", requested={"input": 1}, remaining={"input": 0})
    return cls("boom")


@pytest.mark.parametrize(("module", "old", "new"), CASES + REEXPORTS)
def test_old_and_new_names_both_import(module: str, old: str, new: str) -> None:
    mod = importlib.import_module(module)
    assert hasattr(mod, old), f"{module}.{old} (historical name) must still import"
    assert hasattr(mod, new), f"{module}.{new} (canonical name) must import"


@pytest.mark.parametrize(("module", "old", "new"), CASES + REEXPORTS)
def test_alias_is_the_same_object(module: str, old: str, new: str) -> None:
    mod = importlib.import_module(module)
    assert getattr(mod, old) is getattr(mod, new), "alias must bind the SAME class object"


@pytest.mark.parametrize(("module", "old", "new"), CASES)
def test_canonical_name_is_error_suffixed(module: str, old: str, new: str) -> None:
    cls = getattr(importlib.import_module(module), new)
    assert cls.__name__ == new
    assert cls.__name__.endswith("Error")


@pytest.mark.parametrize(("module", "old", "new"), CASES)
def test_raise_canonical_is_caught_by_old_name(module: str, old: str, new: str) -> None:
    mod = importlib.import_module(module)
    old_cls = getattr(mod, old)
    new_cls = getattr(mod, new)
    with pytest.raises(old_cls):
        raise _construct(new_cls)


@pytest.mark.parametrize(("module", "old", "new"), CASES)
def test_raise_old_name_is_caught_by_canonical(module: str, old: str, new: str) -> None:
    mod = importlib.import_module(module)
    old_cls = getattr(mod, old)
    new_cls = getattr(mod, new)
    with pytest.raises(new_cls):
        raise _construct(old_cls)


@pytest.mark.parametrize(("module", "names"), sorted(ALL_EXPORTERS.items()))
def test_both_spellings_in_public_all(module: str, names: tuple[str, str]) -> None:
    mod = importlib.import_module(module)
    exported = getattr(mod, "__all__", None)
    assert exported is not None, f"{module} must define __all__"
    old, new = names
    assert old in exported, f"{module}.__all__ must keep the historical {old}"
    assert new in exported, f"{module}.__all__ must publish the canonical {new}"


def test_inheritance_bases_are_preserved() -> None:
    """The rename must not change what each exception is a kind of."""
    from app.agents.budgets import BudgetExceededError
    from app.agents.grants import GrantExhaustedError
    from app.agents.permissions import PermissionDeniedError
    from app.agents.strategies.registry import UnknownStrategyError
    from app.agents.tools.registry import IncompatibleToolMajorError

    assert issubclass(BudgetExceededError, RuntimeError)
    assert issubclass(GrantExhaustedError, RuntimeError)
    assert issubclass(PermissionDeniedError, Exception)
    assert issubclass(UnknownStrategyError, KeyError)
    assert issubclass(IncompatibleToolMajorError, ValueError)
