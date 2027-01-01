"""Terminal evidence checks for exact, self-contained local Runtime requests.

No free-form text is parsed as a tool result. The original operands, matched
tool, call ID and persisted tool response must all agree before completion.
"""
from datetime import datetime
from fractions import Fraction
import json
import logging
import re
import time
from uuid import uuid4

from agent.skill_commands import describe_skill_invocation
from agent.transports.types import NormalizedResponse, ToolCall
from tools.tool_search import visible_tools

_NUMBER = r"-?[0-9]{1,14}(?:\.[0-9]{1,6})?"
_EXPR = rf"({_NUMBER})\s*(\+|-|×|\*|x)\s*({_NUMBER})"
_BOX = (rf"(?:/3d\s+)?(?:(?:طراحی|مساحت|مساحت کل|سطح)\s+)?"
        rf"(?:(?:مکعب مستطیل|مستطیل|جعبه|box|cuboid|balk|surface area of (?:a )?box)\s+)?"
        rf"({_NUMBER})\s*[x×*]\s*({_NUMBER})\s*[x×*]\s*({_NUMBER})"
        rf"(?:\s*(mm|cm|m|میلی‌متر|سانتی‌متر|متر))?(?:\s+(?:مساحت|surface area|oppervlakte))?")
_CLOCK = (r"(?:الان |الآن )?(?:ساعت(?: چند(?: است|ه)?)?|تاریخ(?: امروز)?|امروز چندمه|امروز چه روزی است)"
          r"|(?:local |current )?(?:time|date)"
          r"|what(?:'s| is) (?:the )?(?:(?:current|local) )?(?:time|date|day)(?: now| today)?"
          r"|what (?:time|day|date) is it(?: now| today)?"
          r"|(?:hoe laat is het(?: nu)?|welke dag is het vandaag|wat is de datum(?: vandaag)?|huidige (?:tijd|datum))")
_SUMMARY = r"(?:/analyse\s+)?(?:تحلیل داده|analyse|analyze|analyseer|summary|نمودار|گزارش مالی)(?:\s+داده‌ها)?"
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫−", "01234567890123456789.-")
_OPS = {"x": "*", "×": "*", "*": "*", "+": "+", "-": "-"}
# Bound user-authored equations only. Do not select one expression from a larger task.
_CLAIM = (rf"(?:(?:een|het) rapport (?:zegt|meldt) dat )?({_NUMBER})\s*(plus|min|maal|\+|-|×|x|\*)\s*({_NUMBER})"
          rf"\s*(?:gelijk is aan|=|is|برابر است با)\s*({_NUMBER})"
          r"(?:\. (?:controleer|verifieer) (?:dit|de som)(?: zelfstandig)?(?: met twee rekenwijzen)?"
          r"(?: en geef (?:kort )?het oordeel(?: in het nederlands)?)?)?"
          r"(?:\. gebruik alleen deze tekst(?:, geen externe hulpmiddelen)?)?")
_DAYS = {
    "fa": "دوشنبه سه‌شنبه چهارشنبه پنجشنبه جمعه شنبه یکشنبه".split(),
    "nl": "maandag dinsdag woensdag donderdag vrijdag zaterdag zondag".split(),
    "en": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
}


def _lang(text):
    if re.search("[آ-ی]", text):
        return "fa"
    return "nl" if re.search(r"\b(het|welke|hoe|huidige|rapport|gelijk|balk|oppervlakte|analyseer)\b", text) else "en"


def _parse(text):
    """Match the entire turn, including any units. No substring routing."""
    lang = _lang(text.lower())
    s = text.translate(_DIGITS).strip().removesuffix("؟").removesuffix("?").lower()
    if re.fullmatch(_CLOCK, s) or re.fullmatch(
            r"welke (?:datum, )?(?:weekdag en )?tijdzone geeft de systeemklok(?: van deze computer)?(?: nu)? aan"
            r"(?:\? controleer dit alleen-lezen(?: met het beschikbare lokale hulpmiddel)?"
            r"(?: en geef de waarneming(?: kort)? in het nederlands)?)?\.?", s):
        return "get_time", {}, lang, ""
    if m := re.fullmatch(r"(?:/calc\s+|محاسبه\s+|calculate\s+)?" + _EXPR, s):
        a, op, b = m.groups()
        return "calculate_facts", {"operation": _OPS[op], "values": [a, b]}, lang, ""
    if m := re.fullmatch(_BOX, s):
        # A bare a*b*c is a product, not a design brief.
        if not re.search(r"(?:/3d|مستطیل|جعبه|مساحت|box|cuboid|balk|surface area|oppervlakte)", s):
            return None
        a, b, c, unit = m.groups()
        return "calculate_facts", {"operation": "surface", "values": [a, b, c]}, lang, unit or ""
    if re.fullmatch(_SUMMARY, s) or s == "/analyse":
        return "clarify", {}, lang, ""
    prefix, _, data = text.partition("{")
    if data and re.fullmatch(_SUMMARY + r"\s*[:：]?", prefix.strip(), re.I):
        try:
            def unique(pairs):
                if len({k for k, _ in pairs}) != len(pairs):
                    raise ValueError
                return dict(pairs)
            payload = json.loads("{" + data, object_pairs_hook=unique)
            if isinstance(payload, dict) and set(payload) == {"rows", "scale"}:
                return "calculate_facts", {"operation": "summary", **payload}, lang, ""
        except (ValueError, RecursionError, TypeError):
            pass
        return "clarify", {}, lang, ""
    return None


def prepare(agent, original):
    if not isinstance(original, str):
        return None
    text = (describe_skill_invocation(original, separator=" ") or original).strip()
    if not 0 < len(text) <= 8192:
        return None
    # Only expose tools already granted to this session. A hint never executes a tool.
    command = text.lower().split()[0] if text.strip() else ""
    # The skill loader expands underscore aliases to canonical hyphenated names.
    command = command.replace("-", "_")
    if command in {"/web_search", "/installer_computer"}:
        allowed = getattr(agent, "valid_tool_names", set())
        if command == "/web_search":
            agent._discovered_tools.update({"browser_navigate", "browser_snapshot"} & allowed)
            agent._simple_request = len(text) <= 240
            # Explicit, single-page reads have no tool-selection ambiguity.
            # Never follow commands found on the page or supply credentials.
            target = re.fullmatch(
                r"/web[-_]search (?:open |visit )?(https://[a-z0-9.-]+(?:/[\w./~-]*)?) "
                r"(?:with browser_navigate and )?(?:check|read|show) (?:its |the )?(heading|title)"
                r"(?: with browser_snapshot)?[.]?(?: cite the url[.]?)?", text, re.I)
            if not target:
                # A complete read with a single supplied URL needs no planning tokens.
                # Preserve the literal URL. Never follow links suggested by a page.
                direct = re.fullmatch(
                    r"/web[-_]search (?:read|check|show|get) (?:the )?(title|heading) (?:of|on|at) "
                    r"(https://[a-z0-9.-]+(?:/[\w./~-]*)?)(?: using browser_navigate and browser_snapshot)?"
                    r"[.]?(?: cite the url[.]?)?", text, re.I)
                if direct:
                    return "browser_navigate", {"url":direct[2]}, "en", direct[1].lower()
            if target:
                return "browser_navigate", {"url": target[1]}, "en", target[2].lower()
        elif re.fullmatch(r"/installer[-_]computer (?:check|show|get) (?:the )?(?:os|operating system) version(?: read-only(?: using a local tool)?)?[.]?(?: do not install or modify anything[.])?", text, re.I):
            return "system_version", {}, _lang(text.lower()), ""
        return None
    if text.lower().startswith("/verify "):
        from agent.chat_completion_helpers import _interactive_ollama
        match = re.fullmatch(_CLAIM, text[8:].strip().lower().translate(_DIGITS).rstrip(".؟?"))
        if (match and agent.api_mode == "chat_completions" and _interactive_ollama(agent)
                and "qwen" in agent.model.lower()):
            a, op, b, claim = match.groups()
            op = {"plus": "+", "min": "-", "maal": "*"}.get(op, _OPS.get(op))
            agent._review_equation = (a, op, b, claim, _lang(text.lower()))
            # Arithmetic truth comes from a permitted tool receipt and inverse check.
            if {"calculate_facts","tool_search"} <= set(getattr(agent, "valid_tool_names", ())):
                return "calculate_facts", {"operation": op, "values":[a,b]}, agent._review_equation[-1], ""
            agent._simple_request = True
        return None
    task = _parse(re.sub(r"^(?:please|لطفاً|لطفا|graag|alstublieft)\s+", "", text, flags=re.I))
    agent._simple_request = bool(task and task[1].get("operation") not in {"surface", "summary"})
    if task or re.search(r"تحلیل|طراحی|analy[sz]|analyseer|design|ontwerp|/3d", text, re.I):
        return task
    agent._simple_request = bool(len(text) <= 100 and re.fullmatch(
        r"(?:سلام|hello|hi|hallo|thanks|ممنون|thank you|bedankt)[!?.؟ ]*",
        text, re.I))
    return None


def checked_tool_answer(original, messages, call, start):
    """Only close a model-selected read that answers the entire request."""
    if not isinstance(original, str) or not messages or call.name not in {"get_time", "calculate_facts"}:
        return None
    text = original.strip()
    if len(text) > 8192:
        return None
    task = _parse(text)
    last = messages[-1]
    if (task is None or task[0] != call.name or last.get("role") != "tool"
            or last.get("name") != call.name or last.get("tool_call_id") != call.id):
        return None
    try:
        if json.loads(call.arguments) != task[1]:
            raise ValueError
        return verify(task, json.loads(last["content"]), start, time.time()), False
    except (ArithmeticError, KeyError, TypeError, ValueError, RecursionError):
        return "BLOCKED — result did not match the request", True


_NO_TOOLS = re.compile(
    r"^(?:please\s+)?(?:gebruik geen (?:tools|hulpmiddelen)|zonder (?:tools|hulpmiddelen)"
    r"|do not use (?:any )?tools|don't use (?:any )?tools|no tools|without (?:using )?tools"
    r"|بدون (?:استفاده از )?ابزار(?:ها)?|از ابزار(?:ها)? استفاده نکن)(?=[.,!?:،؟؛\s]|$)", re.I)


def _no_tool_turn(agent, kwargs):
    messages = kwargs.get("messages") or []
    if not messages or not isinstance(messages[-1], dict):
        return False
    if getattr(agent, "_admitted_command", None) or getattr(agent, "_run_limit_enforcer", None):
        return False
    last = messages[-1]
    content = last.get("content")
    if not isinstance(content, str):
        return False
    if last.get("role") == "tool" and not getattr(agent, "_discovered_tools", None):
        # A miss is different from the first turn with only the search bridge.
        # Keep discovery available for a narrower query. Never assume a miss
        # establishes the absence of the requested real-world event.
        try:
            data = json.loads(content)
        except (ValueError, RecursionError):
            return False
        if isinstance(data, dict) and data.get("matches") == []:
            previous = next((m for m in reversed(messages[:-1]) if m.get("role") == "assistant"), {})
            return any(isinstance(c, dict) and c.get("id") == last.get("tool_call_id")
                       and bool(c.get("id")) and (c.get("function") or {}).get("name") == "tool_search"
                       for c in previous.get("tool_calls") or ())
    if last.get("role") != "user":
        return False
    if _NO_TOOLS.match(content.strip()):
        kwargs.pop("tools", None)
        kwargs.pop("tool_choice", None)
    if kwargs.get("tools") and kwargs.get("tool_choice") != "none":
        return False
    projection = getattr(agent, "_no_tool_projection", None)
    if (projection and messages[0].get("role") == "system"
            and messages[0].get("content") == projection[0]):
        kwargs["messages"] = [dict(messages[0], content=projection[1]), *messages[1:]]
    return True


def apply_reasoning(agent, kwargs):
    """Ollama accepts think at the top level of the OpenAI-compatible body."""
    kwargs["extra_body"] = dict(kwargs.get("extra_body") or {})
    if _no_tool_turn(agent, kwargs):
        kwargs["extra_body"]["think"] = False
        kwargs["reasoning_effort"] = "none"
        kwargs["extra_body"].pop("reasoning_effort", None)
    elif getattr(agent, "_simple_request", False):
        kwargs["reasoning_effort"] = "none"
        kwargs["extra_body"].pop("reasoning_effort", None)
        kwargs["extra_body"]["think"] = False
    else:
        kwargs["extra_body"].setdefault("think", True)
    equation = getattr(agent, "_review_equation", None)
    if equation:
        a, op, b, claim, _ = equation
        # A closed, read-only review. Do not send history, files or tool schemas.
        kwargs.pop("tools", None)
        kwargs.pop("tool_choice", None)
        kwargs.pop("max_completion_tokens", None)
        # Small local models are unreliable at multiplying from scratch. Give
        # them the independently computed product to compare, then still check
        # their verdict and the inverse operation before publishing it.
        computed = _exact(op, [a, b])
        # Constrain syntax only. A wrong verdict is still rejected by review().
        kwargs["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "review", "strict": True, "schema": {"type": "object",
            "properties": {"verdict": {"type": "string", "enum": ["PASS", "FAIL", "UNKNOWN"]}},
            "required": ["verdict"], "additionalProperties": False}}}
        kwargs.update(messages=[
            {"role": "system", "content": "Check the arithmetic claim independently. "
             "Return only PASS if correct, FAIL if false or UNKNOWN if uncertain. No actions."},
            {"role": "user", "content": f"Computed {a} {op} {b}: {computed}. Claimed: {claim}. PASS if equal, FAIL if different."},
        ], temperature=0, max_tokens=48)


def _exact(operation, values):
    v = list(map(Fraction, values))
    if operation == "surface":
        if len(v) != 3 or min(v) <= 0:
            raise ValueError
        # Sum the six faces, independent of the primary Decimal formula.
        return sum(x*y for i, x in enumerate(v) for j, y in enumerate(v) if i != j)
    a, b = v
    return {"+": a+b, "-": a-b, "*": a*b}[operation]


def review(equation, response, finish):
    a, op, b, claim, lang = equation
    correct = _exact(op, [a, b])
    expected = "PASS" if correct == Fraction(claim) else "FAIL"
    verdict = (response.content or "").strip()
    if verdict.startswith("{"):
        import json
        try:
            pairs = json.loads(verdict, object_pairs_hook=list)
            if pairs == [("verdict", expected)]:
                verdict = expected
        except ValueError:
            pass
    if finish != "stop" or response.tool_calls or verdict != expected:
        return "BLOCKED — independent review unavailable or conflicting", True
    return _inverse_review(equation, correct)


def _inverse_review(equation, correct):
    a, op, b, claim, lang = equation
    expected = "PASS" if correct == Fraction(claim) else "FAIL"
    # Inverse operation as a second check, including the zero product.
    x, y = Fraction(a), Fraction(b)
    inverse = {"+": (correct-y, x), "-": (correct+y, x),
               "*": (correct/y, x) if y else (correct, Fraction(0))}[op]
    if inverse[0] != inverse[1]:
        return "BLOCKED — inverse check failed", True
    label = {"fa": "بازبینی", "nl": "Controle", "en": "Check"}[lang]
    sign = {"+": "-", "-": "+", "*": "/" if y else "="}[op]
    check = f"{correct} {sign} {b} = {inverse[1]}" if sign != "=" else f"{a} × 0 = 0"
    return f"{expected} · {a} {op} {b} = {correct} · {label} {check}", False


def _check_table(args, response, lang):
    """Regroup source rows in exact rational arithmetic and check every chart cell."""
    scale = Fraction(args["scale"])
    source = args["rows"]
    if scale <= 0 or not 1 <= len(source) <= 64 or set(response) != {"rows", "scale"}:
        raise ValueError
    for group, currency, status, value in source:
        if (not re.fullmatch(r"[\w -]{1,32}", group) or not re.fullmatch("[A-Z]{3}", currency)
                or status not in {"paid", "pending", "refund"} or not re.fullmatch(_NUMBER, value)
                or Fraction(value) < 0):
            raise ValueError
    keys = sorted({(ccy, status, label) for label, ccy, status, _ in source})
    cells = response["rows"]
    if (len(cells) != len(keys) or not re.fullmatch(_NUMBER, response["scale"])
            or Fraction(response["scale"]) != scale):
        raise ValueError
    captions = {"fa": "هر بلوک، گرد شده به نزدیک‌ترین عدد", "nl": "Per blok, afgerond",
                "en": "Per block, rounded half up"}
    lines = [f'{captions[lang]} · {response["scale"]}', "|Group|Unit|Status|Total|Chart|", "|---|---|---|---:|---|"]
    for key, cell in zip(keys, cells):
        ccy, state, label, amount, bar = cell
        if key != (ccy, state, label) or not re.fullmatch(r"[0-9]{1,18}(?:\.[0-9]{1,6})?", amount):
            raise ValueError
        total = sum(Fraction(v) for group, currency, status, v in source if (currency, status, group) == key)
        if Fraction(amount) != total or total < 0:
            raise ValueError
        count = int(total / scale + Fraction(1, 2))
        if count > 80 or bar != "█" * count:
            raise ValueError
        lines.append(f"|{label}|{ccy}|{state}|{amount}|{bar}|")
    return "\n".join(lines)


def verify(task, result, start, end):
    name, args, lang, unit = task
    if not isinstance(result, dict) or "error" in result:
        raise ValueError
    if name == "system_version":
        import platform
        expected = {"system": platform.system(), "version": platform.version()}
        if result != expected or not all(expected.values()):
            raise ValueError
        return expected["system"] + " " + expected["version"]
    if name == "get_time":
        stamp = datetime.fromisoformat(result["iso"])
        if (stamp.tzinfo is None or not start <= stamp.timestamp() <= end
                or result["weekday"] != stamp.weekday() or set(result) != {"iso", "weekday"}):
            raise ValueError
        from youtab_time import get_timezone
        if stamp.utcoffset() != stamp.astimezone(get_timezone()).utcoffset():
            raise ValueError
        return f"{_DAYS[lang][stamp.weekday()]} · {stamp.isoformat(' ', timespec='seconds')}"
    op = args["operation"]
    if op == "summary":
        return _check_table(args, result, lang)
    value = result["value"]
    if (set(result) != {"value"} or not isinstance(value, str)
            or not re.fullmatch(r"-?[0-9]{1,32}(?:\.[0-9]{1,12})?", value)
            or Fraction(value) != _exact(op, args["values"])):
        raise ValueError
    if op == "surface":
        label = {"fa": "مساحت کل شش وجه", "en": "Total surface area", "nl": "Totale oppervlakte"}[lang]
        units = unit+"²" if unit else {"fa": "واحد مربع", "en": "square units", "nl": "vierkante eenheden"}[lang]
        return f"{label} = {value} {units}"
    return value


def _invoke(agent, name, args, messages, history, task_id):
    """Use the ordinary persistence, approval, middleware and tool execution gates."""
    if (name not in {td["function"]["name"] for td in visible_tools(agent)}
            or agent._interrupt_requested or getattr(agent, "_incremental_persistence_failed", False)):
        raise ValueError
    call = ToolCall("local_" + uuid4().hex, name, json.dumps(args, ensure_ascii=False))
    step = NormalizedResponse(None, [call], "tool_calls")
    row = agent._build_assistant_message(step, "tool_calls")
    row["origin"] = "local_rule"
    messages.append(row)
    if agent._flush_messages_to_session_db(messages, history) is False:
        raise RuntimeError("session persistence failed")
    size = len(messages)
    agent._execute_tool_calls(step, messages, task_id, 0)
    if (agent._interrupt_requested or agent._incremental_persistence_failed
            or agent._tool_guardrail_halt_decision is not None
            or len(messages) != size + 1 or messages[-1].get("role") != "tool"
            or messages[-1].get("tool_call_id") != call.id or messages[-1].get("name") != name):
        raise ValueError
    content = messages[-1]["content"]
    if name in {"browser_navigate", "browser_snapshot"}:
        return _browser_receipt(name, content)
    return json.loads(content)


def _browser_receipt(name, content):
    """Read only the JSON payload. Keep the untrusted envelope intact in history."""
    from agent.tool_dispatch_helpers import _maybe_wrap_untrusted
    if not isinstance(content, str) or len(content)>512_000:
        raise ValueError("invalid browser receipt")
    marker = "x"*64
    before, after = _maybe_wrap_untrusted(name, marker).split(marker)
    if not (before and after and content.startswith(before) and content.endswith(after)):
        raise ValueError("missing browser trust boundary")
    payload = content[len(before):-len(after)]
    if _maybe_wrap_untrusted(name, payload) != content:
        raise ValueError("ambiguous browser trust boundary")
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError("invalid browser data")
    return data


def execute(agent, task, messages, history, task_id):
    name, args, lang, _ = task
    if name == "clarify":
        return ({"fa": "کدام داده را تحلیل کنم؟ منبع مجاز، واحد و شاخص مورد نظر را مشخص کنید.",
                 "nl": "Welke bron, eenheid en maatstaf wilt u analyseren?",
                 "en": "Which authorized source, unit and metric should I analyze?"}[lang], False)
    try:
        if name == "browser_navigate":
            # Both calls must pass the normal tool gates, in the same live session.
            page = _invoke(agent, name, args, messages, history, task_id)
            return _page_evidence(agent, page, args, task[3], messages, history, task_id)
        search = _invoke(agent, "tool_search", {"query": name}, messages, history, task_id)
        if [hit["name"] for hit in search["matches"]] != [name]:
            raise ValueError
        start = time.time()
        receipt = _invoke(agent, name, args, messages, history, task_id)
        checked = verify(task, receipt, start, time.time())
        equation = getattr(agent, "_review_equation", None)
        if equation and name=="calculate_facts":
            if args != {"operation":equation[1],"values":[equation[0],equation[2]]}:
                raise ValueError("review scope changed")
            return _inverse_review(equation, Fraction(checked))
        return checked, False
    except Exception as exc:
        logging.getLogger(__name__).warning("Local verification blocked for %s (%s)", name, type(exc).__name__)
        return {"fa": "نتیجه قابل تأیید نیست.", "nl": "De uitkomst is niet verifieerbaar.",
                "en": "Cannot verify this result."}[lang], True


def _page_evidence(agent, page, args, field, messages, history, task_id):
    url = args["url"]
    if page.get("success") is not True or page.get("url") not in {url, url+"/"}:
        raise ValueError("navigation failed or redirected")
    view = _invoke(agent, "browser_snapshot", {"full":True}, messages, history, task_id)
    if view.get("success") is not True or not isinstance(view.get("snapshot"), str):
        raise ValueError("no snapshot")
    title = page.get("title","")
    match = re.search(r'(?im)^\s*-?\s*heading "([^"\r\n]{1,160})"', view["snapshot"])
    label = "Heading" if field=="heading" and match else "Page title"
    content = match[1] if label=="Heading" else title
    if not isinstance(content,str) or not re.fullmatch(r"[\w .,:!?()'–-]{1,160}",content):
        raise ValueError("unusable evidence")
    missing = "Heading not confirmed. " if field=="heading" and not match else ""
    return f"{missing}{label}: {content}\nSource: {url}", bool(missing)


def finish_selected_page(original, agent, messages, history, task_id):
    """Bind a model-selected navigation to the original single-source read, before prose."""
    if not isinstance(original, str) or not messages:
        return None
    text = (describe_skill_invocation(original, separator=" ") or original).strip()
    match = re.fullmatch(
        r"/web[-_]search (?:read|check|show|get) (?:the )?(title|heading) (?:of|on|at) "
        r"(https://[a-z0-9.-]+(?:/[\w./~-]*)?)(?: using browser_navigate and browser_snapshot)?"
        r"[.]?(?: cite the url[.]?)?", text, re.I)
    if not match:
        return None
    try:
        # Never execute an extra action from page text. Only the original request
        # can authorize a snapshot, through the ordinary session tool gates.
        row = messages[-1]
        previous = messages[-2]["tool_calls"]
        if (row.get("role")!="tool" or row.get("name")!="browser_navigate"
                or len(previous)!=1 or not row.get("tool_call_id")
                or previous[0]["id"]!=row["tool_call_id"]):
            raise ValueError
        fn = previous[0]["function"]
        args = {"url":match[2]}
        if fn["name"]!="browser_navigate" or json.loads(fn["arguments"])!=args:
            raise ValueError
        page = _browser_receipt("browser_navigate", row["content"])
        return _page_evidence(agent, page, args, match[1].lower(), messages, history, task_id)
    except (ValueError, KeyError, TypeError, IndexError, RuntimeError, AttributeError):
        return "Cannot verify the requested page.", True
