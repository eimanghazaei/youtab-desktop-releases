"""Small read-only operations for explicitly enabled interactive profiles."""
from decimal import Decimal, ROUND_HALF_UP, localcontext
from inspect import signature
import json
import re

from tools.registry import registry, tool_error
from youtab_time import now


def _system_version(args, **kw):
    """Report only the OS version. Never expose the hostname, account or environment."""
    import platform
    if args:
        return tool_error("system_version takes no arguments")
    return json.dumps({"system": platform.system(), "version": platform.version()})


def _clock(args, **kw):
    if args:
        return tool_error("get_time takes no arguments")
    stamp = now()
    return json.dumps({"iso": stamp.isoformat(), "weekday": stamp.weekday()})


def _number(value):
    if not isinstance(value, str) or not re.fullmatch(r"-?[0-9]{1,14}(?:\.[0-9]{1,6})?", value):
        raise ValueError
    return Decimal(value)


def _table(rows, scale):
    if not isinstance(rows, list) or not 1 <= len(rows) <= 64 or scale <= 0:
        raise ValueError
    totals = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError
        group, unit, state, amount = row
        if not (isinstance(group, str) and re.fullmatch(r"[\w -]{1,32}", group)
                and isinstance(unit, str) and re.fullmatch("[A-Z]{3}", unit)
                and state in ("paid", "pending", "refund")):
            raise ValueError
        value = _number(amount)
        if value < 0:
            raise ValueError
        key = (unit, state, group)
        totals[key] = totals.get(key, Decimal(0)) + value
    cells = []
    for key, value in sorted(totals.items()):
        blocks = int((value / scale).to_integral_value(rounding=ROUND_HALF_UP))
        if blocks > 80:
            raise ValueError
        cells.append([*key, format(value, "f"), "█" * blocks])
    return {"rows": cells, "scale": str(scale)}


def calculate(args, **kw):
    """No expression evaluation, file paths, network or executable input."""
    try:
        with localcontext() as ctx:
            ctx.prec = 64
            op = args["operation"]
            if op == "summary" and set(args) == {"operation", "rows", "scale"}:
                return json.dumps(_table(args["rows"], _number(args["scale"])), ensure_ascii=False)
            if set(args) != {"operation", "values"} or not isinstance(args["values"], list):
                raise ValueError
            values = args["values"]
            if op == "surface" and len(values) == 3:
                a, b, c = map(_number, values)
                if min(a, b, c) <= 0:
                    raise ValueError
                result = 2 * (a*b + b*c + a*c)
            elif len(values) == 2:
                a, b = map(_number, values)
                result = {"+": a+b, "-": a-b, "*": a*b}[op]
                from youtab_agent_cli.network_policy import MODE
                if MODE == "Offline":
                    from fractions import Fraction
                    x, y = map(Fraction, values)
                    if Fraction(result) != {"+": x+y, "-": x-y, "*": x*y}[op]:
                        return tool_error("Local verification failed")
                    return json.dumps({"value": format(result, "f"), "verification": "verified",
                                       "verifier": "local_fraction"})
            else:
                raise ValueError
            return json.dumps({"value": format(result, "f")})
    except (ArithmeticError, KeyError, TypeError, ValueError):
        return tool_error("Invalid operands, rows or chart scale")


def _enabled():
    import os
    from tools.tool_search import load_config
    config = load_config()
    from youtab_agent_cli.network_policy import MODE
    return ((MODE != "Online" or (config.enabled == "on" and config.defer_core))
            and not os.getenv("YOUTAB_AGENT_KANBAN_TASK")
            and os.getenv("YOUTAB_RUNTIME_TRUST_MODE", "").strip().lower() in ("", "local-standalone"))


def _effect(kind):
    # Older standalone registries do not yet accept managed effect metadata.
    return {"side_effect_class": kind} if "side_effect_class" in signature(registry.register).parameters else {}


registry.register(
    name="system_version", toolset="local_facts", **_effect("read"), handler=_system_version,
    check_fn=_enabled, schema={"description": "Read the local operating system name and version.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
)

registry.register(
    name="get_time", toolset="local_facts", **_effect("read"), handler=_clock,
    check_fn=_enabled, schema={"description": "Read current system date, local time, weekday and UTC offset.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
)

registry.register(
    name="calculate_facts", toolset="local_facts", **_effect("none"), handler=calculate,
    check_fn=_enabled, schema={
        "description": "Exact arithmetic on two decimals, surface of a rectangular box, or financial "
                       "data analysis. For summary supply rows [group, ISO currency code, paid/pending/refund, "
                       "nonnegative amount] and a positive scale per chart block. Never invent data.",
        "parameters": {"type": "object", "properties": {
            "operation": {"type": "string", "enum": ["+", "-", "*", "surface", "summary"]},
            "values": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
            "rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"},
                     "minItems": 4, "maxItems": 4}, "maxItems": 64},
            "scale": {"type": "string"}},
            "required": ["operation"], "additionalProperties": False}},
)
