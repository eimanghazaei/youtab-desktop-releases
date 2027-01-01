"""Runtime resolution of cognitive limits, and the readback that makes them visible.

Owner mandate §7, continued. A cognitive ceiling that lives in a compiled
constant cannot be changed by the person who owns the product; a ceiling that
*claims* to be env-tunable but whose variable is declared in no compose file is
worse, because it looks configurable and is not.

Every limits module in this service used to carry its own private copy of::

    def _env_int(name: str, default: int) -> int:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default          # empty  -> compiled default, SILENTLY
        try:
            return int(raw)
        except ValueError:
            return default          # invalid -> compiled default, SILENTLY

Six copies, six identical defects:

1. **Silent on empty.** A declared-but-unset variable arrives as the empty
   string, so an operator who set a value that got dropped during a deploy edit
   sees the shipped ceiling and no explanation.
2. **Silent on invalid.** A typo produces the shipped ceiling and no log line.
3. **No absence.** ``default`` is always a number, so "unset" can only ever
   mean "the ceiling I was shipped with" — precisely the ceiling nobody chose.
4. **No readback.** Nothing anywhere could report what the process actually
   resolved, so the only way to learn the effective value was to read the
   source of the running image.
5. **Import-time only.** ``Final[int]`` at module scope, resolved once.
6. **Undeclared.** All 31 names were absent from every compose file.

This module replaces all six copies. The differences that matter:

* **Absence is typed.** ``default=None`` means *this system asserts no
  artificial limit here*. ``None`` is never substituted for a number at read
  time and is never widened into ``sys.maxsize`` or any other "effectively
  infinite" constant — the mandate forbids replacing a ceiling with an enormous
  one, and a large sentinel is still a ceiling that will one day be hit and be
  unexplainable.
* **A ceiling can be REMOVED at runtime.** Setting a variable to one of
  :data:`UNBOUNDED_TOKENS` (``unbounded`` / ``unset`` / ``none`` / ``off``)
  resolves to ``None``. This is what makes the shipped defaults honest: the
  Owner can lift any ceiling on a deploy without a code change, so a default
  that some Accepted ADR fixes by value is no longer a cage.
* **Nothing degrades to a restrictive sentinel.** A non-numeric value, or a
  number ``<= 0``, is refused and *logged at warning*, then treated as unset.
  Zero is refused precisely because ``0`` read as a ceiling is a total denial,
  and "the operator fat-fingered a value" must never become "the subsystem is
  switched off".
* **Every resolution is recorded** in :func:`effective_limits`, with its source,
  so the effective configuration of a running process is answerable over the
  Superadmin API instead of by reading the image.
* **Comparison goes through :func:`exceeds`**, so a consumer can never
  accidentally compare an ``int`` against ``None``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Final, Literal

log = logging.getLogger(__name__)

#: Values an operator may set to assert "no artificial ceiling here". Compared
#: case-insensitively after stripping. ``0`` is deliberately NOT one of these:
#: see the module docstring.
UNBOUNDED_TOKENS: Final[frozenset[str]] = frozenset(
    {"unbounded", "unset", "none", "off", "no-limit", "nolimit"}
)

LimitSource = Literal[
    "environment",
    "environment_unbounded",
    "unbounded_refused",
    "shipped_default",
    "shipped_unset",
    "declared_but_empty",
    "invalid_env_ignored",
]


@dataclass(frozen=True, slots=True)
class LimitResolution:
    """What one limit resolved to in this process, and why."""

    #: The environment variable consulted.
    env_name: str
    #: The module-level constant it feeds, for cross-referencing source.
    constant: str
    #: The module that owns it.
    module: str
    #: The resolved value. ``None`` means no artificial ceiling is asserted.
    value: int | float | None
    #: Where :attr:`value` came from.
    source: LimitSource
    #: What the code ships when the environment says nothing. May be ``None``.
    shipped_default: int | float | None
    #: Whether an operator may remove this ceiling entirely at runtime. False
    #: means some consumer still requires a number; the readback reports it so
    #: the remaining work is visible rather than folklore.
    removable: bool = False

    @property
    def bounded(self) -> bool:
        """True when this limit actually constrains anything."""
        return self.value is not None


_REGISTRY: dict[str, LimitResolution] = {}


def _record(resolution: LimitResolution) -> None:
    _REGISTRY[resolution.env_name] = resolution


def _resolve(
    env_name: str,
    *,
    default: float | None,
    constant: str,
    module: str,
    cast: type[int] | type[float],
    allow_unbounded: bool,
) -> int | float | None:
    raw_present = env_name in os.environ
    raw = os.environ.get(env_name, "")
    stripped = raw.strip()

    def finish(value: float | None, source: LimitSource) -> int | float | None:
        _record(
            LimitResolution(
                env_name=env_name,
                constant=constant,
                module=module,
                value=value,
                source=source,
                shipped_default=default,
                removable=allow_unbounded,
            )
        )
        return value

    if not stripped:
        # Absent, or declared-but-empty. Both mean "the operator said nothing",
        # and they are recorded differently because they fail differently: a
        # declared-but-empty variable is the signature of a value dropped during
        # a deploy edit, and it used to be indistinguishable from unset.
        source: LimitSource
        if raw_present:
            source = "declared_but_empty"
        elif default is None:
            source = "shipped_unset"
        else:
            source = "shipped_default"
        return finish(default, source)

    if stripped.casefold() in UNBOUNDED_TOKENS:
        if not allow_unbounded:
            # Refused LOUDLY rather than silently ignored. Some consumers of a
            # limit still compare an int directly and would raise TypeError, or
            # worse iterate forever, if handed None. Saying so is the honest
            # answer: the operator learns the ceiling is not yet removable here
            # and which constant to raise instead. Never a silent no-op.
            log.warning(
                "limits_policy env_name=%s outcome=unbounded_refused_not_yet_supported "
                "constant=%s module=%s shipped_default=%s — this limit's consumers "
                "still require a number; set an explicit larger value instead",
                env_name,
                constant,
                module,
                default,
            )
            return finish(default, "unbounded_refused")
        log.info(
            "limits_policy env_name=%s outcome=ceiling_removed_by_operator "
            "constant=%s module=%s shipped_default=%s",
            env_name,
            constant,
            module,
            default,
        )
        return finish(None, "environment_unbounded")

    try:
        parsed = cast(stripped)
    except (TypeError, ValueError):
        # LOUD, and treated as unset — never as the shipped ceiling silently,
        # and never as 0.
        log.warning(
            "limits_policy env_name=%s outcome=invalid_value_ignored raw=%r "
            "constant=%s module=%s falling_back_to=%s",
            env_name,
            stripped,
            constant,
            module,
            default,
        )
        return finish(default, "invalid_env_ignored")

    if parsed <= 0:
        # A ceiling of zero is a total denial. An operator who wants no ceiling
        # says so with a word (see UNBOUNDED_TOKENS); nobody means "forbid
        # everything" by typing 0, and a negative value is always a mistake.
        log.warning(
            "limits_policy env_name=%s outcome=non_positive_value_refused raw=%r "
            "constant=%s module=%s falling_back_to=%s — a ceiling of zero would "
            "deny the whole subsystem; set one of %s to remove the ceiling",
            env_name,
            stripped,
            constant,
            module,
            default,
            sorted(UNBOUNDED_TOKENS),
        )
        return finish(default, "invalid_env_ignored")

    return finish(parsed, "environment")


def resolve_int(
    env_name: str,
    *,
    default: int | None,
    constant: str,
    module: str,
    allow_unbounded: bool = False,
) -> int | None:
    """Resolve an integer limit.

    ``default=None`` means the code itself asserts no artificial ceiling.
    ``allow_unbounded=True`` additionally lets an operator remove the ceiling at
    runtime by setting the variable to one of :data:`UNBOUNDED_TOKENS`; it is
    opt-in per limit because every consumer of that limit must first be able to
    accept ``None``. Where it is still ``False`` the token is refused with a
    warning rather than silently ignored — see :func:`_resolve`.
    """

    value = _resolve(
        env_name,
        default=default,
        constant=constant,
        module=module,
        cast=int,
        allow_unbounded=allow_unbounded,
    )
    return None if value is None else int(value)


def resolve_float(
    env_name: str,
    *,
    default: float | None,
    constant: str,
    module: str,
    allow_unbounded: bool = False,
) -> float | None:
    """Resolve a float limit. See :func:`resolve_int`."""

    value = _resolve(
        env_name,
        default=default,
        constant=constant,
        module=module,
        cast=float,
        allow_unbounded=allow_unbounded,
    )
    return None if value is None else float(value)


def resolve_int_required(
    env_name: str,
    *,
    default: int,
    constant: str,
    module: str,
) -> int:
    """:func:`resolve_int` for a limit that is not yet removable.

    Exists so the call site can be typed ``int`` honestly instead of carrying a
    ``type: ignore``. With a numeric ``default`` and ``allow_unbounded=False``
    there is no input that yields ``None`` — invalid, empty, non-positive and
    unbounded-token inputs all fall back to ``default`` — so the narrowing is a
    fact about the resolver, not a suppression. The ``assert`` states that fact
    where a reader will see it, and would fire loudly if the resolver ever
    changed underneath this claim.
    """

    value = resolve_int(
        env_name, default=default, constant=constant, module=module, allow_unbounded=False
    )
    assert value is not None  # noqa: S101 — invariant of a numeric default
    return value


def resolve_float_required(
    env_name: str,
    *,
    default: float,
    constant: str,
    module: str,
) -> float:
    """:func:`resolve_float` for a limit that is not yet removable. See
    :func:`resolve_int_required`."""

    value = resolve_float(
        env_name, default=default, constant=constant, module=module, allow_unbounded=False
    )
    assert value is not None  # noqa: S101 — invariant of a numeric default
    return value


def exceeds(observed: float, limit: int | float | None) -> bool:
    """True when ``observed`` breaches ``limit``.

    ``limit is None`` asserts no artificial ceiling, so nothing can breach it.
    Consumers call this instead of writing ``observed > limit`` so that an
    unset limit can never raise ``TypeError`` and can never be silently
    coerced into ``0``.
    """

    return limit is not None and observed > limit


def clamp(requested: int, limit: int | None) -> int:
    """Narrow ``requested`` to ``limit`` when one is asserted.

    Returns ``requested`` unchanged when ``limit is None``. Never returns 0 for
    an unset limit — the failure mode this whole module exists to prevent.
    """

    if limit is None:
        return requested
    return min(requested, limit)


def effective_limits() -> tuple[LimitResolution, ...]:
    """Every limit this process has resolved, newest resolution per name.

    The readback the mandate requires: an operator can ask the running gateway
    what its cognitive ceilings actually are, rather than reading the source of
    the image. Sorted by module then constant so the output is stable enough to
    diff between deploys.
    """

    return tuple(sorted(_REGISTRY.values(), key=lambda r: (r.module, r.constant)))


def effective_limits_payload() -> list[dict[str, object]]:
    """:func:`effective_limits` as JSON-friendly rows for the admin surface."""

    return [
        {
            "env_name": r.env_name,
            "constant": r.constant,
            "module": r.module,
            "value": r.value,
            "bounded": r.bounded,
            "source": r.source,
            "shipped_default": r.shipped_default,
            "removable": r.removable,
        }
        for r in effective_limits()
    ]


def reset_for_tests() -> None:
    """Drop the recorded resolutions. Test hook only."""

    _REGISTRY.clear()


__all__ = [
    "LimitResolution",
    "LimitSource",
    "UNBOUNDED_TOKENS",
    "clamp",
    "effective_limits",
    "effective_limits_payload",
    "exceeds",
    "reset_for_tests",
    "resolve_float",
    "resolve_float_required",
    "resolve_int",
    "resolve_int_required",
]
