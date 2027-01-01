"""Closed, effect-free arithmetic; unknown intent stays with governed Chat."""
from __future__ import annotations

import ast
import json
import re
from decimal import Decimal
from fractions import Fraction

from . import code_first_eval, code_first_finance, code_first_verify
from .code_first_eval import (
    _DIGITS,
    _LITERAL,
    _MAX_EXPONENT,
    _MAX_STEPS,
    _ChainParser,
    _chain_eval,
    _chain_tokens,
    _evaluate_expression,
)

_NUMBER = r"-?\d{1,16}(?:\.\d{1,16})?"
_EXPRESSION = re.compile(rf"(?:(?:/calc|calculate|bereken)\s+)?({_NUMBER})\s*([+*/\-]|x|div)\s*({_NUMBER})", re.ASCII)
_PERCENT_OF = re.compile(
    rf"(?:(?:/calc|calculate|bereken|محاسبه)\s+)?({_NUMBER})\s*"
    rf"(?:%|٪|percent|procent|درصد)\s+(?:of|van|از)\s+({_NUMBER})",
    re.ASCII,
)
_PERSIAN_EXPRESSION = re.compile(rf"فقط حاصل\s+({_NUMBER})\s*([+*/\-])\s*({_NUMBER})\s+را بنویس\.?", re.ASCII)
_PERSIAN_STEPS = re.compile(
    r"مراحل +محاسبه(?:ٔ|‌ی)? +([0-9.()+*/^;؛ \-]+) +را +توضیح +بده[.؟]?", re.ASCII
)
_MULTIPLY = re.compile(
    rf"(?:multiply\s+({_NUMBER})\s+by\s+({_NUMBER})|"
    rf"vermenigvuldig\s+({_NUMBER})\s+met\s+({_NUMBER})|"
    rf"({_NUMBER})\s+ضرب\s+در\s+({_NUMBER}))", re.ASCII
)
_FORMULA = re.compile(r"[0-9.()+*/\- \t\r\n]+", re.ASCII)
_INVOICE_PREFIX = "invoice "
_INVOICE_KEYS = {"version", "currency", "minor_units", "items", "discount_percent",
                 "discount_if_subtotal_gt", "vat_percent", "order", "rounding"}

# Lexical subset of the existing arithmetic grammar, not a meaning oracle.
TRANSLATION_PROGRAM_PATTERN = r"^/calc (?:[0-9]+(?:\.[0-9]+)?|ans|first result|second result|[-+*/%(); ])+$"

# Interpretation data, not an arithmetic operation or a grant to execute one.
# Quantities remain exact strings and keep their original source occurrence.
_QUANTITY_WORDS = {
    **dict(zip(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"), range(13), strict=True)),
    **dict(zip(("nul", "een", "twee", "drie", "vier", "vijf", "zes", "zeven", "acht", "negen", "tien", "elf", "twaalf"), range(13), strict=True)),
    **dict(zip(("صفر", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه", "ده", "یازده", "دوازده"), range(13), strict=True)),
}
_QUANTITY = re.compile(r"(?<!\w)(?P<digits>[+\u2212-]?(?:\d+(?:[.,٬\u066b]\d+)*|[.\u066b]\d+)(?:/\d+|[eE][+-]?\d+)?)(?!\w)|(?<!\w)(?P<word>"
    + "|".join(_QUANTITY_WORDS) + r")(?!\w)", re.IGNORECASE)
_QUANTITY_UNIT = re.compile(
    r"\s*(?:(?P<pp>percentage\s+points?|procentpunten?|procentpunt|واحد\s+درصد)(?!\w)"
    r"|(?P<percent>[%٪]|percent(?:age)?(?!\w)|procent(?!\w)|درصد(?!\w))"
    r"|(?P<month>months?|maand(?:en)?|ماه)(?!\w)|(?P<year>years?|jaar|jaren|سال)(?!\w)"
    r"|(?P<currency>EUR|USD|GBP|[€$£])(?!\w))", re.IGNORECASE)
_BUSINESS_WORDS = re.compile(r"profit|loss|margin|production|customer|invoice|payroll|tax|waste|department|"
    r"winst|verlies|marge|productie|klant|factur|loon|belasting|verspilling|afdeling|"
    r"سود|ضرر|زیان|حاشیه|تولید|مشتری|فاکتور|حقوق|مالیات|اتلاف|دپارتمان", re.IGNORECASE)


def exact_constraint_value(value: str) -> Fraction:
    """Finite bounded exact values; no float conversion or rounding."""
    if not isinstance(value, str) or len(value) > 96:
        raise ValueError("numeric_constraint_bound")
    exponent = re.search(r"[eE]([+-]?\d+)$", value)
    if exponent and abs(int(exponent[1])) > 100:
        raise ValueError("numeric_constraint_exponent_bound")
    return Fraction(value)


def request_numeric_constraints(text: str) -> list[dict]:
    if len(text) > 8192:
        raise ValueError("request_constraint_input_bound")
    if re.search(r"(?<=\d)[\u2212\u2013-](?=\d)", text):
        raise ValueError("numeric_constraint_range_or_date_requires_clarification")
    quantities = []
    for match in _QUANTITY.finditer(text):
        suffix = _QUANTITY_UNIT.match(text, match.end())
        if match["word"] and suffix is None:
            continue  # "one of" is not a measured quantity.
        raw = match.group()
        if (match.start() and text[match.start() - 1] in "+\u2212-"
                and raw[0] not in "+\u2212-"):
            raise ValueError("numeric_constraint_sign_requires_clarification")
        value = str(_QUANTITY_WORDS[raw.lower()]) if match["word"] else raw.translate(_DIGITS)
        if "," in value:
            # A bare three-digit comma suffix is locale-ambiguous: refuse to
            # guess whether 1,234 means a decimal or a grouped integer.
            if "." in value or value.count(",") != 1 or len(value.rsplit(",", 1)[1]) == 3:
                raise ValueError("numeric_constraint_separator_ambiguous")
            value = value.replace(",", ".")
        if "٬" in value:
            if not re.fullmatch(r"[+-]?\d{1,3}(?:٬\d{3})+(?:\.\d+)?", value):
                raise ValueError("numeric_constraint_grouping_invalid")
            value = value.replace("٬", "")
        exact_constraint_value(value)
        unit = suffix.lastgroup if suffix else "number"
        if unit == "pp":
            unit = "percentage_points"
        elif unit == "currency":
            currency = suffix["currency"].upper()
            unit = {"€": "EUR", "$": "USD", "£": "GBP"}.get(currency, currency)
        elif suffix is None:
            prefix = re.search(r"(?:^|\W)(EUR|USD|GBP|[€$£])\s*$", text[:match.start()], re.I)
            if prefix:
                currency = prefix[1].upper()
                unit = {"€": "EUR", "$": "USD", "£": "GBP"}.get(currency, currency)
        quantities.append({"raw": raw, "value": value, "unit": unit,
                           "start": match.start(), "end": match.end()})
        if len(quantities) > 64:
            raise ValueError("numeric_constraint_count_bound")
    return quantities


def request_fidelity_context(text: str) -> dict | None:
    if not text or not (_BUSINESS_WORDS.search(text) or _QUANTITY.search(text)):
        return None
    try:
        quantities = request_numeric_constraints(text)
    except (ValueError, ZeroDivisionError):
        return {"status": "clarification_required", "reason": "numeric_constraints_not_unambiguous"}
    financial = bool(re.search(r"profit|loss|margin|winst|verlies|marge|سود|ضرر|زیان|حاشیه", text, re.I))
    prospective = bool(re.search(r"how\s+(?:can|could)|target|aim|how\s+to|want|would\s+like|"
        r"hoe\s+(?:kunnen|kan)|doel|\bwil(?:len)?\b|verhoog|verlaag|verlag|verminder|"
        r"\b(?:increase|reduce|decrease|raise|lower)\b|چطور|چگونه|هدف|می‌توان|می‌خواه|میخواه|برسان", text, re.I))
    if re.search(r"\bwhy\b|\bwaarom\b|چرا", text, re.I):
        prospective = False  # Historical explanation is not a desired change.
    negated = bool(re.search(r"do\s+not|don't|niet|نمی‌|نکن", text, re.I))
    target = financial and prospective and not negated and any(
        q["unit"] in {"percent", "percentage_points", "EUR", "USD", "GBP"} for q in quantities)
    return {"status": "source_constraints", "numeric_constraints": quantities,
            "required_primary_intent": "finance.profit_target" if target else None,
            "execution_authority": False}


def _invoice(raw: str) -> dict:
    def reject_constant(_):
        raise ValueError("invalid_number")

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate_invoice_field")
            result[key] = value
        return result

    data = json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=reject_constant)
    if not isinstance(data, dict) or set(data) != _INVOICE_KEYS or type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("invalid_invoice_contract")
    if (not isinstance(data["currency"], str)
            or not re.fullmatch(r"[A-Z]{3}", data["currency"], re.ASCII)
            or type(data["minor_units"]) is not int or not 0 <= data["minor_units"] <= 4
            or data["order"] != "discount_then_vat" or data["rounding"] != "half_up_final"):
        raise ValueError("invalid_invoice_policy")
    items = data["items"]
    if not isinstance(items, list) or not 1 <= len(items) <= 32:
        raise ValueError("invalid_invoice_items")

    def amount(value: str) -> Fraction:
        if not isinstance(value, str) or not _LITERAL.fullmatch(value):
            raise ValueError("invalid_invoice_amount")
        return Fraction(value)

    for item in items:
        if (not isinstance(item, dict) or set(item) != {"quantity", "unit_price"}
                or not isinstance(item["quantity"], str)
                or not re.fullmatch(r"[1-9]\d{0,5}", item["quantity"], re.ASCII)):
            raise ValueError("invalid_invoice_item")
        amount(item["unit_price"])
    for key in ("discount_percent", "discount_if_subtotal_gt", "vat_percent"):
        amount(data[key])
    if amount(data["discount_percent"]) > 100 or amount(data["vat_percent"]) > 100:
        raise ValueError("invalid_invoice_rate")
    return data


def _decimal_invoice_total(data: dict) -> Decimal:
    return code_first_finance.decimal_invoice_total(data, decimal=Decimal)


def isolated_user_history(messages, utterance: str) -> bool:
    """Admit only one exact text request without hidden context or tool content."""
    return len(messages) == 1 and (
        messages[0].role == "user"
        and messages[0].content == utterance
        and not messages[0].tool_calls
        and messages[0].tool_call_id is None
        and not getattr(messages[0], "content_parts", ())
        and not messages[0].image_urls
        and not messages[0].files
    )


def requests_explicit_calculation(text: str | None) -> bool:
    """Identify the reserved command, leaving ordinary text to the normal router."""
    return re.match(r"^/calc(?:\s|$)", (text or "").lstrip(), re.IGNORECASE) is not None


def match_calculation(text: str | None) -> tuple[str, str, str] | None:
    """Match the WHOLE request without executing it.

    # ponytail: closed grammar, extend only for independently verified demand;
    # no substring intent guesses, eval, generated code or effectful tools.
    """
    if not text:
        return None
    if text.startswith(_INVOICE_PREFIX):
        if len(text) > 4096:
            return None
        raw = text[len(_INVOICE_PREFIX):]
        try:
            _invoice(raw)
        except (ValueError, TypeError, RecursionError):
            return None
        return raw, "invoice", ""
    if len(text) > 320:
        return None
    normalized = text.strip().lower().translate(_DIGITS)
    # Strip only a complete request for arithmetic steps. Preserve the
    # untouched utterance for the proof and opt in to no model here.
    steps = _PERSIAN_STEPS.fullmatch(normalized) or re.fullmatch(
        r"(?:explain(?: the steps (?:of|for))?|leg uit|توضیح بده)\s+(.+)", normalized,
    )
    if steps:
        normalized = steps.group(1).strip()
    # Keep dependent arithmetic inside the existing dual evaluator.
    operand = rf"({_NUMBER})"
    for pattern, expression in (
        (rf"multiply {operand} by {operand},? then add {operand},? then subtract {operand}", "({}*{})+{}-{}"),
        (rf"bereken {operand} maal {operand} en tel er {operand} bij op", "({}*{})+{}"),
        (rf"calculate {operand} [*×] {operand} then take {operand} percent of that result", "({}*{})*{}/100"),
    ):
        match = re.fullmatch(pattern + r"\.?", normalized)
        if match:
            program = expression.format(*match.groups())
            return (program, "chain", "") if _chain(program) is not None else None
    # Bind both operands and consume the entire request, including the financial basis.
    n = rf"({_NUMBER})"
    for pattern, op in (
        (rf"(?:what is |hoeveel is |حاصل )?{n} (?:times|keer|ضربدر) {n}(?: چیست| چقدر است)?", "*"),
        (rf"(?:calculate |bereken )?{n}\s*(?:%|percent|procent) (?:tax on|btw over) {n}", "tax"),
        (rf"مالیات {n}\s*(?:درصد|٪|%) (?:روی|بر) {n}(?: چقدر است)?", "tax"),
        (rf"gross profit with sales {n} and cost of goods sold {n}", "-"),
        (rf"brutowinst bij omzet {n} en kostprijs {n}", "-"),
        (rf"سود ناخالص با فروش {n} و بهای تمام[ ‌]شده {n}", "-"),
    ):
        intent = re.fullmatch(pattern + r"[?؟]?", normalized)
        if intent:
            left, right = intent.groups()
            if op == "tax":
                if not 0 <= Decimal(left) <= 100:
                    return None
                return f"({left}/100)*({right})", "evaluate", ""
            return f"({left}){op}({right})", "evaluate", ""
    # Named finance grammars cannot start with a numeric/formula token.
    # Preserve the inexpensive existing literal arithmetic path.
    named_finance = _finance_text(normalized)[:1] not in "0123456789+-(/"
    loan = _loan_spec(normalized) if named_finance else None
    if loan is not None:
        return (json.dumps(loan), "loan", "") if _loan_result(loan) is not None else None
    irr = _irr_spec(normalized) if named_finance else None
    if irr is not None:
        return (json.dumps(irr), "irr", "") if _irr_result(irr) is not None else None
    fx = _fx_spec(normalized) if named_finance else None
    if fx is not None:
        return (json.dumps(fx), "fx", "") if _chain(fx["program"]) is not None else None
    depreciation = _ddb_spec(normalized) if named_finance else None
    if depreciation is not None:
        return (json.dumps(depreciation), "ddb", "") if _ddb_result(depreciation) is not None else None
    ratios = _finance_ratios(normalized) if named_finance else None
    if ratios is not None:
        program, percent = ratios
        return (program, "rate" if percent else "chain", "") if _chain(program) is not None else None
    finance = _finance_chain(normalized) if named_finance else None
    if finance is not None:
        return (finance, "chain", "") if _chain(finance) is not None else None
    percentage = _PERCENT_OF.fullmatch(normalized)
    if percentage:
        rate, amount = percentage.groups()
        return f"({rate}/100)*({amount})", "evaluate", ""
    match = _EXPRESSION.fullmatch(normalized) or _PERSIAN_EXPRESSION.fullmatch(normalized)
    if match:
        left, operator, right = match.groups()
        operator = {"x": "*", "div": "/"}.get(operator, operator)
    else:
        match = _MULTIPLY.fullmatch(normalized)
        if match:
            left, right = (value for value in match.groups() if value is not None)
            operator = "*"
        else:
            formula = re.fullmatch(r"(?:/calc|calculate|bereken)\s+(.+)", normalized, re.DOTALL)
            expression = formula.group(1).strip() if formula else ""
            if not expression or not _FORMULA.fullmatch(expression):
                chain = expression if formula else normalized
                chain = re.sub(r"^(?:first|ابتدا|eerst)\s+", "", chain)
                if normalized.startswith("bereken ") or _DUTCH_CHAIN.search(chain):
                    chain = re.sub(r"(?<=[0-9]),(?=[0-9])", ".", chain)
                return (chain, "chain", "") if _chain(chain) is not None else None
            try:
                tree = ast.parse(expression, mode="eval")
                if len(list(ast.walk(tree))) > 80:
                    return None
                _evaluate_expression(tree.body, expression, Fraction)
            except (SyntaxError, ValueError, TypeError, ArithmeticError):
                return None
            return expression, "evaluate", ""
    if operator == "/" and Fraction(right) == 0:
        return None
    return left, operator, right


def _finance_text(text: str) -> str:
    text = " ".join(text.lower().translate(_DIGITS).replace("\u200c", " ").split()).removesuffix(".")
    return re.sub(r"^(?:calculate|bereken|محاسبه)\s+", "", text)


def _finance_ratios(text: str) -> tuple[str, bool] | None:
    """Remaining R4 fincalc closed ratios, never a ledger/tax-policy query."""
    n, sep = rf"({_NUMBER})", r"\s*[,،]\s*"
    patterns = (
        ("margin", rf"gross margin with price {n}{sep}cost {n}"),
        ("margin", rf"حاشیه سود ناخالص با قیمت {n}{sep}بهای {n}"),
        ("margin", rf"brutomarge met prijs {n}{sep}kostprijs {n}"),
        ("markup", rf"markup with price {n}{sep}cost {n}"),
        ("markup", rf"درصد افزایش قیمت با قیمت {n}{sep}بهای {n}"),
        ("markup", rf"opslagpercentage met prijs {n}{sep}kostprijs {n}"),
        ("margin_to_markup", rf"markup for gross margin {n}%"),
        ("margin_to_markup", rf"درصد افزایش قیمت برای حاشیه سود ناخالص {n} درصد"),
        ("margin_to_markup", rf"opslagpercentage voor brutomarge {n} procent"),
        ("markup_to_margin", rf"gross margin for markup {n}%"),
        ("markup_to_margin", rf"حاشیه سود ناخالص برای افزایش قیمت {n} درصد"),
        ("markup_to_margin", rf"brutomarge voor opslagpercentage {n} procent"),
        ("discount_margin", rf"gross margin with cost {n}{sep}markup {n}%{sep}discount {n}%"),
        ("discount_margin", rf"حاشیه سود ناخالص با بهای {n}{sep}افزایش قیمت {n} درصد{sep}تخفیف {n} درصد"),
        ("discount_margin", rf"brutomarge met kostprijs {n}{sep}opslag {n} procent{sep}korting {n} procent"),
        ("net", rf"net from vat-inclusive gross {n} at {n}%"),
        ("net", rf"خالص از مبلغ شامل مالیات {n} با نرخ {n} درصد"),
        ("net", rf"netto uit bruto inclusief btw {n} tegen {n} procent"),
        ("vat", rf"vat component from vat-inclusive gross {n} at {n}%"),
        ("vat", rf"مبلغ مالیات از مبلغ شامل مالیات {n} با نرخ {n} درصد"),
        ("vat", rf"btw-deel uit bruto inclusief btw {n} tegen {n} procent"),
        ("gross", rf"vat-inclusive gross from net {n} at {n}%"),
        ("gross", rf"مبلغ شامل مالیات از خالص {n} با نرخ {n} درصد"),
        ("gross", rf"bruto inclusief btw uit netto {n} tegen {n} procent"),
        ("revenue_ratio", rf"break-even revenue with fixed costs {n}{sep}contribution margin {n}%"),
        ("revenue_ratio", rf"درآمد سر به سر با هزینه ثابت {n}{sep}حاشیه مشارکت {n} درصد"),
        ("revenue_ratio", rf"break-even omzet met vaste kosten {n}{sep}contributiemarge {n} procent"),
        ("revenue", rf"break-even revenue with fixed costs {n}{sep}variable cost {n}{sep}price {n}"),
        ("revenue", rf"درآمد سر به سر با هزینه ثابت {n}{sep}هزینه متغیر {n}{sep}قیمت {n}"),
        ("revenue", rf"break-even omzet met vaste kosten {n}{sep}variabele kosten {n}{sep}prijs {n}"),
    )
    for method, pattern in patterns:
        match = re.fullmatch(pattern, _finance_text(text), re.ASCII)
        if match is None:
            continue
        values = match.groups()
        exact = [Fraction(value) for value in values]
        a = values[0]
        if method in {"margin_to_markup", "markup_to_margin"}:
            if exact[0] < 0 or method == "margin_to_markup" and exact[0] >= 100:
                return None
            sign = "-" if method == "margin_to_markup" else "+"
            return f"100{sign}({a});({a})/ans*100", True
        b = values[1]
        x, y = exact[:2]
        if method in {"margin", "markup"}:
            if x <= 0 or y <= 0:
                return None
            return f"({a})-({b});ans/({a if method == 'margin' else b})*100", True
        if method == "discount_margin":
            c, z = values[2], exact[2]
            if x <= 0 or y < 0 or not 0 <= z < 100:
                return None
            return f"({a})*(1+({b})/100)*(1-({c})/100);(ans-({a}))/ans*100", True
        if method in {"net", "vat", "gross"}:
            if x < 0 or y <= 0:
                return None
            program = f"1+({b})/100;({a})" + ("*ans" if method == "gross" else "/ans")
            return (program + f";({a})-ans" if method == "vat" else program), False
        if method == "revenue_ratio":
            if x <= 0 or not 0 < y < 100:
                return None
            return f"({b})/100;({a})/ans", False
        c, z = values[2], exact[2]
        if x <= 0 or y < 0 or z <= y:
            return None
        return f"({c})-({b});({a})*({c})/ans", False
    return None


def _loan_spec(text: str) -> dict[str, str] | None:
    """R4 finref._loan formulas; explicit stated terms, not donor loan fixtures."""
    if not text or len(text) > 320:
        return None
    p = rf"(?P<principal>{_NUMBER}) (?P<currency>[a-z]{{3}})"
    r = rf"(?P<rate>{_NUMBER})"
    n = r"(?P<months>[0-9]{1,3})"
    patterns = (
        rf"loan (?P<kind>payment|balance|interest|principal) with principal {p}, annual nominal rate {r}%, months {n}(?:, (?:after (?P<after>[0-9]{{1,3}}) payments|instalment (?P<nth>[0-9]{{1,3}})))?",
        rf"(?P<kind>قسط|مانده|بهره|اصل) وام با اصل {p}، نرخ اسمی سالانه {r} درصد، ماه {n}(?:، (?:بعد از (?P<after>[0-9]{{1,3}}) قسط|قسط شماره (?P<nth>[0-9]{{1,3}})))?",
        rf"lening (?P<kind>termijnbedrag|saldo|rente|aflossing) met hoofdsom {p}, nominale jaarrente {r} procent, maanden {n}(?:, (?:na (?P<after>[0-9]{{1,3}}) termijnen|termijn (?P<nth>[0-9]{{1,3}})))?",
    )
    kinds = {"payment": "payment", "قسط": "payment", "termijnbedrag": "payment",
             "balance": "balance", "مانده": "balance", "saldo": "balance",
             "interest": "interest", "بهره": "interest", "rente": "interest",
             "principal": "principal", "اصل": "principal", "aflossing": "principal"}
    for pattern in patterns:
        match = re.fullmatch(pattern, _finance_text(text), re.ASCII)
        if match is None:
            continue
        data = match.groupdict()
        kind, months = kinds[data["kind"]], int(data["months"])
        if Fraction(data["principal"]) <= 0 or not 0 <= Fraction(data["rate"]) <= 100 or not 1 <= months <= 600:
            return None
        if kind == "payment":
            if data["after"] is not None or data["nth"] is not None:
                return None
            index = 0
        elif kind == "balance":
            if data["after"] is None or data["nth"] is not None:
                return None
            index = int(data["after"])
            if not 0 <= index <= months:
                return None
        else:
            if data["nth"] is None or data["after"] is not None:
                return None
            index = int(data["nth"])
            if not 1 <= index <= months:
                return None
        return {"kind": kind, "principal": data["principal"], "currency": data["currency"].upper(),
                "annual_nominal_percent": data["rate"], "months": str(months), "index": str(index)}
    return None


def _loan_result(spec: dict[str, str]) -> dict[str, str] | None:
    return code_first_finance.loan_result(spec, decimal=Decimal, render=_render)


def _ddb_spec(text: str) -> dict[str, str] | None:
    n, sep = rf"({_NUMBER})", r"\s*[,،]\s*"
    patterns = (
        rf"double-declining (book value|depreciation) with cost {n}{sep}salvage {n}{sep}life {n} years?{sep}year {n}",
        rf"(ارزش دفتری|استهلاک) نزولی مضاعف با بهای {n}{sep}اسقاط {n}{sep}عمر {n} سال{sep}سال {n}",
        rf"dubbel degressieve (boekwaarde|afschrijving) met kostprijs {n}{sep}restwaarde {n}{sep}levensduur {n} jaar{sep}jaar {n}",
    )
    for pattern in patterns:
        match = re.fullmatch(pattern, _finance_text(text), re.ASCII)
        if match is None:
            continue
        kind, cost, salvage, life, year = match.groups()
        c, s, n, k = (Fraction(value) for value in (cost, salvage, life, year))
        if not 0 <= s <= c or n.denominator != 1 or k.denominator != 1 or not 1 <= k <= n <= 64:
            return None
        return {"kind": "book" if kind in {"book value", "ارزش دفتری", "boekwaarde"} else "depreciation",
                "cost": cost, "salvage": salvage, "life": life, "year": year}
    return None


def _ddb_result(spec: dict[str, str]) -> dict[str, str]:
    return code_first_finance.ddb_result(spec, decimal=Decimal, render=_render)


def _fx_spec(text: str) -> dict | None:
    """R4 realised settlement FX; each rate explicitly means base/foreign."""
    if not text or len(text) > 320:
        return None
    amount = rf"(?P<amount>{_NUMBER}) (?P<foreign>[a-z]{{3}})"
    booked = rf"(?P<booked>{_NUMBER}) (?P<base>[a-z]{{3}})/(?P=foreign)"
    settled = rf"(?P<settled>{_NUMBER}) (?P=base)/(?P=foreign)"
    patterns = (
        rf"realised fx (?P<side>receivable|payable) {amount} booked at {booked} settled at {settled}",
        rf"سود و زیان ارزی تحقق یافته (?P<side>مطالبات|بدهی) {amount} نرخ ثبت {booked} نرخ تسویه {settled}",
        rf"gerealiseerd valutaverschil (?P<side>vordering|schuld) {amount} geboekt tegen {booked} afgewikkeld tegen {settled}",
    )
    for pattern in patterns:
        match = re.fullmatch(pattern, _finance_text(text), re.ASCII)
        if match is None:
            continue
        data = match.groupdict()
        if (data["base"] == data["foreign"] or Fraction(data["amount"]) < 0
                or Fraction(data["booked"]) <= 0 or Fraction(data["settled"]) <= 0):
            return None
        receivable = data["side"] in {"receivable", "مطالبات", "vordering"}
        data["side"] = "receivable" if receivable else "payable"
        first, second = (data["settled"], data["booked"]) if receivable else (data["booked"], data["settled"])
        data["program"] = f"({first})-({second});({data['amount']})*ans"
        data["base"], data["foreign"] = data["base"].upper(), data["foreign"].upper()
        return data
    return None


def _irr_spec(text: str) -> list[str] | None:
    """Closed periodic cash-flow list, not dates, XIRR or arbitrary IRR roots."""
    if not text or len(text) > 320:
        return None
    flows = rf"\[({_NUMBER}(?:\s*[,،]\s*{_NUMBER}){{1,8}})\]"
    for prefix in ("irr with cash flows", "نرخ بازده داخلی با جریان نقدی", "interne rentabiliteit met kasstromen"):
        match = re.fullmatch(rf"{prefix} {flows}", _finance_text(text), re.ASCII)
        if match:
            values = re.split(r"\s*[,،]\s*", match[1])
            exact = [Fraction(value) for value in values]
            # Conventional investment only: NPV is strictly decreasing on
            # r > -1, so a sign-changing bracket certifies a UNIQUE root.
            if exact[0] < 0 and all(value >= 0 for value in exact[1:]) and any(exact[1:]):
                return values
            return None
    return None


def calculation_provenance(text: str) -> tuple[str, str]:
    """Source-derived numeric proof kind; no client-supplied capability flag."""
    return (("finance.irr", "irr_bracket_recomputation") if _irr_spec(text) is not None
            else ("arithmetic.exact", "fraction_recomputation"))


def _irr_npv_decimal(flows: list[str], rate: Decimal) -> Decimal:
    return code_first_finance.irr_npv_decimal(flows, rate, decimal=Decimal)


def _irr_result(flows: list[str]) -> dict[str, str] | None:
    return code_first_finance.irr_result(
        flows, decimal=Decimal, npv_decimal=_irr_npv_decimal, render=_render,
    )


def _finance_chain(text: str) -> str | None:
    """Adapt R4 fincalc closed formulas into the EXISTING arithmetic grammar.

    All parameters and the whole question must match, without inference,
    defaults or data lookup. No donor global Decimal context, sandbox, result
    envelope or authority is imported. The existing dual evaluator and Brain
    recheck this lowering from the original question at each proof consumer.
    IRR roots are deliberately excluded from an exact-arithmetic contract.
    """
    text = _finance_text(text)
    n = rf"({_NUMBER})"
    sep = r"\s*[,،]\s*"
    patterns = (
        ("interest", rf"simple interest on {n} at {n}% for {n} (years?|months?)"),
        ("interest", rf"بهره ساده اصل {n} با نرخ {n} درصد برای {n} (سال|ماه)"),
        ("interest", rf"enkelvoudige rente over {n} tegen {n} procent gedurende {n} (jaar|maanden)"),
        ("break_even", rf"break-even units with fixed costs {n}{sep}variable cost {n}{sep}price {n}"),
        ("break_even", rf"تعداد سر به سر با هزینه ثابت {n}{sep}هزینه متغیر {n}{sep}قیمت {n}"),
        ("break_even", rf"break-even aantal met vaste kosten {n}{sep}variabele kosten {n}{sep}prijs {n}"),
        ("straight_line", rf"straight-line depreciation with cost {n}{sep}salvage {n}{sep}life {n} years?"),
        ("straight_line", rf"استهلاک خط مستقیم با بهای {n}{sep}اسقاط {n}{sep}عمر {n} سال"),
        ("straight_line", rf"lineaire afschrijving met kostprijs {n}{sep}restwaarde {n}{sep}levensduur {n} jaar"),
        ("declining", rf"declining-balance book value with cost {n}{sep}rate {n}%{sep}years {n}"),
        ("declining", rf"ارزش دفتری نزولی با بهای {n}{sep}نرخ {n} درصد{sep}مدت {n} سال"),
        ("declining", rf"degressieve boekwaarde met kostprijs {n}{sep}percentage {n} procent{sep}jaren {n}"),
        ("syd", rf"sum-of-years-digits depreciation with cost {n}{sep}salvage {n}{sep}life {n} years?{sep}year {n}"),
        ("syd", rf"استهلاک مجموع سنوات با بهای {n}{sep}اسقاط {n}{sep}عمر {n} سال{sep}سال {n}"),
        ("syd", rf"afschrijving volgens jaarsom met kostprijs {n}{sep}restwaarde {n}{sep}levensduur {n} jaar{sep}jaar {n}"),
        ("npv", rf"npv at {n}% with cash flows \[({_NUMBER}(?:\s*,\s*{_NUMBER}){{1,8}})\]"),
        ("npv", rf"ارزش فعلی خالص با نرخ {n} درصد و جریان نقدی \[({_NUMBER}(?:\s*[,،]\s*{_NUMBER}){{1,8}})\]"),
        ("npv", rf"netto contante waarde tegen {n} procent met kasstromen \[({_NUMBER}(?:\s*,\s*{_NUMBER}){{1,8}})\]"),
    )
    for method, pattern in patterns:
        match = re.fullmatch(pattern, text, re.ASCII)
        if match is None:
            continue
        values = match.groups()
        if method == "npv":
            rate, flows = values
            amounts = re.split(r"\s*[,،]\s*", flows)
            if not -100 < Fraction(rate) <= 10000 or Fraction(amounts[0]) >= 0:
                return None
            # t=0 is the explicitly signed initial flow; each later flow is
            # discounted at its list position. No guessed dates or currency.
            terms = [f"({amounts[0]})+({amounts[1]})/ans"]
            terms.extend(f"ans+({amount})/(1+({rate})/100)**{i}"
                         for i, amount in enumerate(amounts[2:], 2))
            program = f"1+({rate})/100;" + ";".join(terms)
        else:
            a, b, c = values[:3]
            x, y, z = (Fraction(value) for value in (a, b, c))
            if method == "interest":
                if x < 0 or y < 0 or z <= 0:
                    return None
                divisor = "/12" if values[3] in {"month", "months", "ماه", "maanden"} else ""
                program = f"({a})*({b})/100;ans*({c}){divisor}"
            elif method == "break_even":
                if x < 0 or y < 0 or z <= y:
                    return None
                program = f"({c})-({b});({a})/ans"
            elif method == "declining":
                if x < 0 or not 0 <= y <= 100 or z.denominator != 1 or not 1 <= z <= _MAX_EXPONENT:
                    return None
                program = f"(1-({b})/100)**({c});({a})*ans"
            else:
                if not 0 <= y <= x or z.denominator != 1 or not 1 <= z <= _MAX_EXPONENT:
                    return None
                if method == "syd":
                    year = values[3]
                    if Fraction(year).denominator != 1 or not 1 <= Fraction(year) <= z:
                        return None
                    program = f"({c})*(({c})+1)/2;(({a})-({b}))*(({c})-({year})+1)/ans"
                else:
                    program = f"({a})-({b});ans/({c})"
        # Preserve current program/token/node/step/number limits. A complete
        # request outside these limits is refused, never partially executed.
        return program if len(program) <= 320 else None
    return None


def calculate(text: str | None) -> str | None:
    operands = match_calculation(text)
    if operands is None:
        return None
    left, operator, right = operands
    if operator == "loan":
        spec = json.loads(left)
        last = _loan_result(spec)
        if last is None:
            raise ArithmeticError("amortisation exceeds numeric bounds")
        value = f"{last['exact']} (≈ {last['value']})" if "exact" in last else last["value"]
        return spec["currency"] + " " + value
    if operator == "ddb":
        last = _ddb_result(json.loads(left))
        return f"{last['exact']} (≈ {last['value']})" if "exact" in last else last["value"]
    if operator == "irr":
        certificate = _irr_result(json.loads(left))
        if certificate is None:
            raise ArithmeticError("IRR no longer bracketed")
        return f"IRR ≈ {certificate['rate_percent']}% per period"
    if operator == "fx":
        spec = json.loads(left)
        steps = _chain(spec["program"])
        if steps is None:
            raise ArithmeticError("FX no longer evaluates")
        last = steps[-1]
        amount = f"{last['exact']} (≈ {last['value']})" if "exact" in last else last["value"]
        return spec["base"] + " " + amount
    if operator == "invoice":
        return code_first_finance.invoice_result(
            _invoice(left), decimal=Decimal, decimal_total=_decimal_invoice_total,
        )
    if operator in {"chain", "rate"}:
        steps = _chain(left)
        if steps is None:
            raise ArithmeticError("chain no longer evaluates")
        last = steps[-1]
        answer = f"{last['exact']} (≈ {last['value']})" if "exact" in last else last["value"]
        return answer + "%" if operator == "rate" else answer
    return code_first_eval.evaluate_operands(left, operator, right, decimal=Decimal)


_DUTCH_CHAIN = re.compile(r"\b(?:procent|daarna|vervolgens|gedeeld door|maal)\b")



def _render(value: Fraction) -> tuple[str, str | None]:
    return code_first_eval.render(value, decimal=Decimal)


def _chain(text: str) -> list[dict] | None:
    return code_first_eval.evaluate_chain(text, decimal=Decimal, evaluate=_chain_eval)


def _translation_reference(source: str) -> str | None:
    """Closed source alignment, not general NLU. Consume every source clause.

    A model may propose a program, but cannot supply its own meaning oracle.
    Unknown words, conditions, effects and negations never become executable.
    """
    if not source or len(source) > 4096:
        return None
    text = " ".join(source.translate(_DIGITS).lower().split()).removesuffix(".")
    text = re.sub(r"([;؛،]|,(?!\d))\s*(?:and then|then|en daarna|daarna|و سپس|سپس)\s+", r"\1", text)
    clauses = re.split(r"\s*(?:[;؛،]|,(?!\d)|\b(?:and then|then|en daarna|daarna)\b|و سپس|سپس)\s*", text)
    if not 1 <= len(clauses) <= _MAX_STEPS or any(not c for c in clauses):
        return None
    result = r"(?:the result|het resultaat|نتیجه|حاصل)"
    earlier = rf"(?:{result}|first result|second result|نتیجه اول|نتیجه دوم|eerste resultaat|tweede resultaat)"
    patterns = (
        (rf"multiply ({_NUMBER}) by ({_NUMBER})", lambda m: f"{m[1]}*{m[2]}"),
        (rf"vermenigvuldig ({_NUMBER}) met ({_NUMBER})", lambda m: f"{m[1]}*{m[2]}"),
        (rf"({_NUMBER}) را در ({_NUMBER}) ضرب کن", lambda m: f"{m[1]}*{m[2]}"),
        (rf"subtract ({_NUMBER}) from ({earlier})", lambda m: f"{m[2]}-{m[1]}"),
        (rf"از ({earlier}) ({_NUMBER}) کم کن", lambda m: f"{m[1]}-{m[2]}"),
        (rf"trek ({_NUMBER}) af van ({earlier})", lambda m: f"{m[2]}-{m[1]}"),
        (rf"add ({_NUMBER}) to ({earlier})", lambda m: f"{m[2]}+{m[1]}"),
        (rf"({earlier}) را ({_NUMBER}) (درصد|٪|%) (افزایش|کاهش) بده", lambda m: f"{m[1]}{'+' if m[4] == 'افزایش' else '-'}{m[2]}%"),
        (rf"(increase|decrease) ({earlier}) by ({_NUMBER}) (?:percent|%)", lambda m: f"{m[2]}{'+' if m[1] == 'increase' else '-'}{m[3]}%"),
        (rf"(verhoog|verlaag) ({earlier}) met ({_NUMBER}) procent", lambda m: f"{m[2]}{'+' if m[1] == 'verhoog' else '-'}{m[3]}%"),
        (rf"divide ({earlier}) by ({_NUMBER})", lambda m: f"{m[1]}/{m[2]}"),
        (rf"({earlier}) را بر ({_NUMBER}) تقسیم کن", lambda m: f"{m[1]}/{m[2]}"),
        (rf"deel ({earlier}) door ({_NUMBER})", lambda m: f"{m[1]}/{m[2]}"),
    )
    program = []
    for index, clause in enumerate(clauses):
        clause = re.sub(r"^(?:first|eerst|ابتدا)\s+", "", clause) if index == 0 else clause
        for pattern, render in patterns:
            matched = re.fullmatch(pattern, clause)
            if matched:
                expression = render(matched)
                expression = expression.replace("نتیجه اول", "first result").replace("نتیجه دوم", "second result")
                expression = re.sub(result, "ans", expression)
                program.append(expression)
                break
        else:
            return None
    return "/calc " + "; ".join(program)


def _translation_trees(program: str) -> tuple:
    matched = match_calculation(program)
    if matched is None or matched[1] == "invoice":
        raise ValueError("translation_program_not_admitted")
    text = matched[0] if matched[1] in ("chain", "evaluate") else f"{matched[0]}{matched[1]}{matched[2]}"
    tokens = _chain_tokens(text)
    if not tokens:
        raise ValueError("translation_program_not_admitted")
    groups = [[]]
    for symbol in tokens:
        if symbol == ";":
            groups.append([])
        else:
            groups[-1].append(symbol)
    def canonical(tree):
        if tree[0] == "num":
            return ("num", Fraction(tree[1]))
        return tuple(canonical(x) if isinstance(x, tuple) else x for x in tree)
    return tuple(canonical(_ChainParser((["ans"] if i and g and g[0] in ("+", "-", "*", "/", "**") else []) + g).parse())
                 for i, g in enumerate(groups))


def translation_source_supported(source: str) -> bool:
    """Whether the existing source-alignment checks cover the whole request."""
    return _translation_reference(source) is not None


def translated_calculation(source: str, proposal: str) -> tuple[str, str] | None:
    return code_first_verify.translated_calculation(
        source, proposal, reference_for=_translation_reference, verify_program=verify_translated_program,
    )


def verify_translated_program(source: str, program: str) -> str:
    return code_first_verify.verify_translated_program(
        source, program, reference_for=_translation_reference,
        parse_program=_translation_trees, calculate=calculate,
    )
