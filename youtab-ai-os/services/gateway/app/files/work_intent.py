"""Conservative semantic lowering for Work. No model, network or file authority here."""
from __future__ import annotations

import csv
import re
import unicodedata

from pydantic import BaseModel, ConfigDict
from typing import Literal


class FileIntent(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    operation: Literal["sum", "avg", "min", "max", "count_rows", "count_distinct", "forecast", "clarify"]
    measure: Literal["hours", "rows", "customer", "employee", "revenue", "costs", "tax",
                     "profit", "price", "amount", "unknown"]


class PersonalIntent(FileIntent):
    # Shipping lead time comes from calendar dates, never an hourly timesheet.
    measure: Literal["hours", "rows", "customer", "employee", "revenue", "costs", "tax",
                     "profit", "price", "amount", "unknown", "days"]
    operation: Literal["sum", "avg", "min", "max", "count_rows", "count_distinct", "forecast",
                       "reconcile", "net", "clarify", "chart", "customer_profit", "vat", "overdue",
                       "invoice_match", "duplicates", "shipment_gap", "inflation", "efficiency",
                       "churn", "purchase", "demand", "delivery", "decisions"]


def personal_intent(question, proposal=None):
    """Consume all qualifiers independently of the untrusted model proposal."""
    import json
    text, sheet = split_reference(question)
    folded = _fold(text.rstrip(".!؟?")).replace("لطفاً","لطفا")
    if re.search(r"(?<!\w)(?:این سه فایل|هر سه فایل|سه فایل|these three (?:files|workbooks)|deze drie bestanden)(?!\w)", folded):
        raise ValueError("work_clarify_reconciliation")
    folded = re.sub(r"(?<!\w)(?:درآوردیم|در آوردیم|درامد|درآمدها|درآمد ها|opbrengsten|turnover)(?!\w)",
                    " revenue ", folded)
    folded = re.sub(r"(?<!\w)(?:خرج کردیم|خرج|مخارج|هزینه کردیم|spent|uitgaven)(?!\w)", " costs ", folded)
    folded = re.sub(r"(?<!\w)(?:روی هم رفته|در کل|سرجمع|جمعا|جمعاً|درمجموع|grand total|in totaal|bij elkaar)(?!\w)", " total ", folded)
    folded = re.sub(r"(?<!\w)(?:میتونی|ممکنه|میشه لطفا|می شه لطفا|بررسی کنی|بررسی کن|ببین|بگی|به من بگو|شده است|هامون|شده|توی|داشتیم|می شود|میشه|چقدر بوده|لطفا|لطفاً|لطفاً بگو|please check|check whether|across|zouden|willen|nagaan)(?!\w)", " ", folded)
    folded = _fold(folded)
    compare, count = _consume(folded, "تطبیق|مغایرتی|مغایرت|همخوانی|می خونه|میخونه|مقایسه|برابرند|یکی هستن|reconcile|match|agree|compare|kloppen|vergelijk|overeenkomen|aansluiten")
    if count:
        compare, h = _consume(compare, _MEASURES["hours"] + "|ساعت ها|ساعت های")
        compare, _ = _consume(compare, _FILLER + "|با|هم|بین|آیا|بگیر|بده|بدهی|دارن|دارند|داره|هستند|بدهید|بدهی|چک|شده|ریز|خلاصه|جزئیات|سریال|بر اساس|به تفکیک|هر|شماره|گزارشات|اگه|ها|های|هاش|همدیگه|workbooks|summary|details|detail|files|each|by|serial|number|per|totals|against|with|reports|check|whether|and|match|bestanden|per|serienummer|overzicht|met|elkaar|of|en|totaal|total|جمع|مجموع|کل")
        if not h or compare.strip(" ,،") or sheet:
            raise ValueError("work_clarify_reconciliation")
        expected = PersonalIntent(operation="reconcile", measure="hours")
    else:
        net, n = _consume(folded, "درآمد منهای هزینه ها|درآمد منهای هزینه|فروش منهای هزینه ها|revenue minus (?:costs|expenses)|omzet min kosten")
        if n == 1 and not _consume(net, _FILLER + "|چند|total|مجموع|کل|totaal")[0].strip(" ,،"):
            expected = PersonalIntent(operation="net", measure="profit")
        else:
            folded = re.sub(r"(?<!\w)(?:چقدر|چقدره|چقد|how much|hoeveel)(?!\w)", " total ", folded) if re.search(
                r"(?<!\w)(?:revenue|costs|omzet|هزینه|درآمد|فروش|مالیات|tax|kosten)(?!\w)",folded) else folded
            expected = PersonalIntent(**evidence(folded).model_dump())
    if proposal is not None:
        try:
            pairs = json.loads(proposal, object_pairs_hook=list)
            if not proposal.lstrip().startswith("{") or len(pairs) != 2 or PersonalIntent.model_validate(dict(pairs)) != expected:
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError("work_clarify_intent_mismatch") from None
    return expected, sheet


def _fold(value):
    value = unicodedata.normalize("NFKC", value).casefold().translate(str.maketrans("يكى", "یکی"))
    return " ".join(re.sub(r"[_\u200c‐‑-]", " ", value).split())


# Whole headers only. A unit price, statistical improvement and tax rate are
# never interchangeable with realized revenue, profit or a recorded tax amount.
_HEADERS = {
    "hours": {"hours", "worked hours", "hours worked", "hours logged", "total hours", "booked hours",
              "uren", "aantal uren", "totaal uren", "geboekte uren", "gewerkte uren", "ساعت",
              "ساعات", "ساعت ثبت شده", "ساعات کاری", "ساعات کارکرد", "ساعات ثبت شده"},
    "rows": set(),
    "revenue": {"revenue", "sales revenue", "sales amount", "omzet", "verkoopbedrag",
                "درآمد", "مبلغ فروش", "درآمد فروش"},
    "costs": {"cost", "costs", "expenses", "total cost", "kosten", "totale kosten", "هزینه", "هزینه ها", "کل هزینه"},
    "price": {"unit price", "price", "prijs", "eenheidsprijs", "قیمت", "قیمت واحد"},
    "tax": {"tax amount", "vat amount", "btw bedrag", "btwbedrag", "مبلغ مالیات", "مالیات"},
    "amount": {"amount", "bedrag", "مبلغ"},
    "profit": {"profit", "winst", "سود"},
    "period": {"month", "period", "date", "periode", "maand", "datum", "تاریخ", "ماه", "دوره"},
    "currency": {"currency", "currency code", "valuta", "valutacode", "ارز", "نوع ارز"},
    "employee": {"empid", "employee id", "employeeid", "personeelsnummer", "شناسه کارمند"},
    "customer": {"custid", "customerid", "customer id", "klantnummer", "شناسه مشتری"},
}
_MONEY = {"revenue", "costs", "price", "tax", "amount", "profit"}
_CODES = {"eur", "usd", "gbp", "cad", "chf", "aed", "irr", "aud", "jpy", "cny"}

# Evidence in the *question*, separate from the vocabulary of the source.
_MEASURES = {
    "hours": "hours|hour|uren|uur|ساعت|ساعات|کارکرد",
    "rows": "rows|records|rijen|regels|ردیف|سطر|رکورد",
    "revenue": "revenue|sales|omzet|فروش|درآمد",
    "costs": "costs|cost|expenses|kosten|هزینه|مخارج",
    "tax": "tax|vat|btw|مالیات",
    "profit": "profit|winst|سود",
    "price": "price|prices|prijs|prijzen|قیمت",
    "amount": "amount|amounts|bedrag|bedragen|مبلغ|مبالغ",
    "employee": "employees|medewerkers|werknemers|کارمند|کارکنان",
    "customer": "customers|clients|klanten|مشتری|مشتریان",
}
_AGG = {
    "avg": "average|mean|gemiddeld|gemiddelde|میانگین|متوسط",
    "min": "min|minimum|smallest|lowest|laagste|کمترین|حداقل",
    "max": "max|maximum|largest|highest|hoogste|بیشترین|حداکثر",
    "sum": "sum|total|altogether|combined|overall|totaal|totale|som|جمع|مجموع|روی هم|کل",
    "count": "count|how many|aantal|hoeveel|چند|چندتا|تعداد",
    "distinct": "distinct|different|unique|unieke|verschillende|مختلف|متفاوت|یکتا|منحصر به فرد",
    "forecast": "forecast|predict|voorspel|voorspelling|پیش بینی",
}
# Only semantically neutral scaffolding can go unaccounted for. Filters,
# dates, negation, comparisons and other extra tasks must survive or stop.
_FILLER = (
    "please|can|could|would|you|tell|me|give|show|find|calculate|compute|want|i|know|see|let|"
    "the|this|my|a|what|is|was|are|there|were|in|of|on|for|to|do|we|have|did|"
    "file|spreadsheet|sheet|workbook|data|table|all|together|recorded|worked|logged|booked|time|"
    "across|entries|does|contain|contains|has|shown|listed|us|much|been|get|"
    "kun|kunt|je|mij|u|we|hebben|zijn|er|in|de|het|dit|deze|van|op|aan|wat|hoe|hoog|"
    "bestand|werkblad|tabel|staan|staat|geboekt|geboekte|gewerkt|gewerkte|geregistreerd|"
    "alle|samen|laat|zien|bereken|geven|graag|tonen|toon|wil|ik|weten|bepalen|berekenen|"
    "برای|لطفا|لطفاً|می تونی|می شه|میشه بگی|میشه|میتونی|می توانی|بگو|بگی|می خوام|میخوام|بدونم|"
    "بهم|من|برام|این|تو|توی|از|داخل|در|فایل|جدول|گزارش|اکسل|داده|ها|های|هاش|همه|کلش|"
    "را|رو|چقدر|چقدره|است|هست|بود|داریم|دارد|شده|شده اند|شد|کردیم|کاری|کار|ثبت|"
    "حساب|کن|کنی|بده|بگو|نمایش|نشون|نشان|محاسبه|درآوردی|به|صورت|شرکت|ما|واحد|به من|روهم|رفته|کرده|ایم"
)


def _consume(text, alternatives):
    return re.subn(r"(?<!\w)(?:" + alternatives + r")(?!\w)", " ", text)


def evidence(question: str) -> FileIntent:
    """Independent consumption check. No unconstrained text may become an executable column."""
    text = _fold(question.strip().rstrip(".?؟!"))
    if not text or len(text) > 500 or re.search(r"[\d;:/@<>=%$]", text):
        raise ValueError("work_clarify_scope_or_filter")
    text, pnl = _consume(text, "profit and loss|winst en verlies|سود و زیان")
    measures, ops = [], set()
    for key, pattern in _MEASURES.items():
        text, count = _consume(text, pattern)
        if count:
            measures.append(key)
    for key, pattern in _AGG.items():
        text, count = _consume(text, pattern)
        if count:
            ops.add(key)
    rest, _ = _consume(text, _FILLER)
    if rest.strip(" ,،") or len(measures) + pnl != 1:
        raise ValueError("work_clarify_measure_or_filter")
    role = "profit" if pnl else measures[0]
    if pnl and ops == {"forecast"}:
        op = "forecast"
    elif role == "rows" and ops in ({"count"}, {"count","sum"}):
        op = "count_rows"
    elif role in {"customer","employee"} and ops == {"distinct","count"}:
        op = "count_distinct"
    elif role == "hours" and ops in ({"count"}, {"sum","count"}) and not re.search(
            r"(?<!\w)(?:count|aantal|تعداد)(?!\w)", _fold(question)):
        op = "sum"
    elif role not in {"rows","employee","customer"} and len(ops) == 1 and ops <= {"avg","sum","min","max"}:
        op = next(iter(ops))
    else:
        raise ValueError("work_clarify_aggregate_and_measure")
    return FileIntent(operation=op, measure=role)


def _roles(header, sheet):
    roles = {}
    for i, original in enumerate(header):
        key = _fold(original)
        code = None
        match = re.fullmatch(r"(.+?) (?:\(([a-z]{3})\)|([a-z]{3}))", key)
        if match and (match[2] or match[3]) in _CODES:
            key, code = match[1], match[2] or match[3]
        for role, names in _HEADERS.items():
            if key in names and (not code or role in _MONEY):
                roles.setdefault(role, []).append((i, original, code))
        if key in {"totaal", "total", "جمع"} and not code and re.fullmatch(
                r"(?:uren per|hours per|ساعت به ازای) [\w ]+", _fold(sheet or "")):
            roles.setdefault("hours", []).append((i, original, None))
    return roles


def _sheets(raw, fmt, filename):
    from .content_extraction import spreadsheet_rows, legacy_spreadsheet_rows
    from .delimited_data import _table_rows, decode_delimited, MAX_COLUMNS
    from .sql_data import sql_rows, sqlite_rows

    delim = "\t" if filename.lower().endswith(".tsv") else ","
    if fmt == "delimited" and delim == ",":
        try:
            delim = csv.Sniffer().sniff(decode_delimited(raw)[:8192], delimiters=",;\t|").delimiter
        except csv.Error:
            pass
    if fmt in {"xls","xlsx"}:
        reader = spreadsheet_rows if fmt == "xlsx" else legacy_spreadsheet_rows
        options = [v[0] for v in reader(raw, None, list_sheets=True)]
    elif fmt in {"sql","sqlite"}:
        reader = sqlite_rows if fmt == "sqlite" else sql_rows
        options = [v[0] for v in reader(raw, None, list_tables=True)]
    elif fmt in {"json","delimited"}:
        options = [None]
    else:
        raise ValueError("work_question_or_format_unsupported")
    if not 1 <= len(options) <= 32 or len({_fold(s or "") for s in options}) != len(options):
        raise ValueError("work_select_one_sheet")
    for sheet in options:
        rows = (iter(spreadsheet_rows(raw, sheet, header_only=True)) if fmt == "xlsx"
                else _table_rows(raw, delim, fmt, sheet, nullable_columns=None))
        header = [str(name).strip() for name in next(rows, [])]
        if len(header) > MAX_COLUMNS:
            raise ValueError("work_select_one_sheet")
        if header:
            yield sheet, delim, header, _roles(header, sheet)


def forecast_requirements(sheets):
    fields = ("period", "revenue", "costs", "currency")
    missing = [field for field in fields if not any(field in roles for _, _, _, roles in sheets)]
    if missing:
        raise ValueError("work_forecast_map_required_" + "_".join(missing))
    coherent = [r for _, _, _, r in sheets if all(len(r.get(field, [])) == 1 for field in fields)]
    if len(coherent) != 1:
        raise ValueError("work_clarify_one_monthly_ledger")
    raise ValueError("work_forecast_requires_registered_monthly_ledger_and_horizon")


def split_reference(question):
    """Keep sheet names on the host. A quoted reference never becomes a model instruction."""
    m = re.fullmatch(r'(.+?)\s+(?:op blad|in sheet|در برگه)\s+"([^"\r\n]{1,100})"[؟?!.]?',
                     question.strip(), re.I)
    return (m[1], m[2]) if m else (question, None)


def resolve_measure(raw, fmt, filename, intent, sheet_name=None, literal_column=None):
    """Match the exact owned snapshot, retaining original Unicode in the typed file query."""
    from .delimited_data import _table_rows, _scalar_number, MAX_ROWS
    from decimal import Decimal
    sheets = list(_sheets(raw, fmt, filename))
    if sheet_name is not None:
        sheets = [s for s in sheets if s[0] and s[0].casefold() == sheet_name.casefold()]
        if len(sheets) != 1:
            raise ValueError("work_unknown_sheet")
    if intent.operation == "forecast":
        forecast_requirements(sheets)
    if intent.operation == "count_rows":
        if len(sheets) != 1:
            raise ValueError("work_select_one_sheet")
        return dict(operation="dataset.row_count", sheet=sheets[0][0], data_format=fmt, delimiter=sheets[0][1])
    matches = [(sheet, delim, header, roles, entry) for sheet, delim, header, roles in sheets
               for entry in roles.get(intent.measure, ()) if literal_column is None or entry[1] == literal_column]
    if not matches:
        raise ValueError("work_clarify_missing_" + intent.measure)
    if len(matches) != 1:
        raise ValueError("work_select_sheet_and_unique_column")
    sheet, delim, header, roles, (idx, column, code) = matches[0]
    if intent.measure in _MONEY:
        units = roles.get("currency", [])
        if len(units) > 1 or (not code and not units):
            raise ValueError("work_clarify_currency")
        rows = _table_rows(raw, delim, fmt, sheet, nullable_columns=None)
        next(rows)
        count = 0
        for count, cells in enumerate(rows, 1):
            if count > MAX_ROWS or len(cells) != len(header) or not isinstance(cells[idx], str):
                raise ValueError("work_clarify_amount_type")
            try:
                _scalar_number(cells[idx], dict(data_format=fmt, decimal_comma=False), Decimal)
            except (ArithmeticError, ValueError):
                raise ValueError("work_clarify_amount_type") from None
            if units:
                current = _fold(str(cells[units[0][0]]))
                if current not in _CODES or code and current != code:
                    raise ValueError("work_clarify_currency")
                code = current
        if not count:
            raise ValueError("work_clarify_amount_type")
    return dict(operation="dataset.scalar", aggregate=intent.operation, column=column,
                value_type="text" if intent.operation == "count_distinct" else "number",
                data_format=fmt, delimiter=delim, sheet=sheet)


def validate_literal_money(raw, fmt, filename, query):
    if query.get("column") and query.get("aggregate") in {"sum","avg","min","max"}:
        for role in _roles([query["column"]], query.get("sheet")).keys() & _MONEY:
            resolve_measure(raw, fmt, filename, FileIntent(operation=query["aggregate"], measure=role),
                            query.get("sheet"), query["column"])


def bind_proposal(raw, fmt, filename, question, proposal):
    question, sheet = split_reference(question)
    try:
        intent = FileIntent.model_validate_json(proposal)
    except ValueError:
        raise ValueError("work_clarify_intent_mismatch") from None
    if intent != evidence(question):
        raise ValueError("work_clarify_intent_mismatch")
    return resolve_measure(raw, fmt, filename, intent, sheet)


def personal_file_query(raw: bytes, extension: str, question: str, proposal=None) -> dict:
    """Only explicit attachment bytes. Never accept a path, external query or workspace locator."""
    from .delimited_data import MAX_FILE_BYTES, resolve_work_question, validate_scalar_contract

    formats = {"xlsx": "xlsx", "csv": "delimited", "tsv": "delimited", "json": "json"}
    if extension not in formats or not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_FILE_BYTES:
        raise ValueError("work_personal_format_unsupported")
    if not isinstance(question, str) or not 0 < len(question.strip()) <= 500:
        raise ValueError("work_clarify_scope_or_filter")
    fmt, filename = formats[extension], "work." + extension
    if proposal is not None:
        intent, sheet = personal_intent(question, proposal)
        if intent.operation in {"reconcile", "net"}:
            raise ValueError("work_clarify_reconciliation")
        resolved = resolve_measure(raw, fmt, filename, intent, sheet)
    else:
        try:
            resolved = resolve_work_question(raw, fmt, filename, question)
        except ValueError as exc:
            if str(exc) not in {"file question requires clarification", "work_select_sheet_and_unique_column"}:
                raise
            intent, sheet = personal_intent(question)
            if intent.operation in {"reconcile", "net"}:
                raise ValueError("work_clarify_reconciliation")
            resolved = resolve_measure(raw, fmt, filename, intent, sheet)
    query = dict(aggregate=None, column=None, value_type=None, predicates=(), decimal_comma=False)
    if (resolved.get("operation") not in {"dataset.scalar", "dataset.row_count"}
            or resolved.keys() - (query.keys() | {"data_format", "delimiter", "sheet", "operation"})
            or resolved.get("predicates")):
        raise ValueError("work_question_or_format_unsupported")
    query.update(resolved)
    validate_scalar_contract(**query)
    return query


def net_components(raw, extension, question, proposal):
    """An explicit subtraction on the same ledger, never an inferred margin or a forecast."""
    from .delimited_data import _table_rows
    intent, sheet = personal_intent(question, proposal)
    if intent.operation != "net":
        raise ValueError("work_clarify_reconciliation")
    fmt = {"xlsx":"xlsx", "json":"json", "csv":"delimited", "tsv":"delimited"}[extension]
    parts = []
    for role in ("revenue", "costs"):
        q = resolve_measure(raw, fmt, "work."+extension, FileIntent(operation="sum", measure=role), sheet)
        parts.append(dict(q, predicates=(), decimal_comma=False))
    left, right = parts
    if left["sheet"] != right["sheet"]:
        raise ValueError("work_clarify_one_monthly_ledger")
    rows = _table_rows(raw, left["delimiter"], fmt, left["sheet"], nullable_columns=None)
    roles = _roles(next(rows), left["sheet"])
    currencies = {roles[k][0][2] for k in ("revenue", "costs") if roles[k][0][2]}
    if roles.get("currency"):
        currencies.add(_fold(next(rows)[roles["currency"][0][0]]))
    if len(currencies) != 1 or not currencies <= _CODES:
        raise ValueError("work_clarify_currency")
    return dict(operation="dataset.scalar", intent=intent.model_dump(), parts=parts, sheet=left["sheet"],
                column=left["column"]+" − "+right["column"], currency=currencies.pop().upper())


def ledger_difference(raw, query, *, readback):
    from fractions import Fraction
    from .delimited_data import table_scalar, readback_table_scalar
    scan = readback_table_scalar if readback else table_scalar
    left, right = [scan(raw, **part)["rows"][0] for part in query["parts"]]
    if (left["rows_scanned"] != right["rows_scanned"] or
            any(r["non_null_rows"] != r["rows_scanned"] or r["value"] is None for r in (left,right))):
        raise ValueError("work_clarify_amount_type")
    revenue, costs = Fraction(left["value"]), Fraction(right["value"])
    delta = -(costs - revenue) if readback else revenue - costs
    return {"rows":[dict(value=str(delta), rows_scanned=left["rows_scanned"], currency=query["currency"],
                         revenue=str(revenue), costs=str(costs))], "missing_fields":[]}


def linked_hours(files, question, proposal):
    """Infer a unique detail / feature dictionary / summary graph, independent of file order."""
    question = re.sub(r"(?<!\w)(?:این سه فایل|هر سه فایل|سه فایل|these three (?:files|workbooks)|deze drie bestanden)(?!\w)",
                      " ", question, flags=re.I)
    intent, sheet = personal_intent(question, proposal)
    sources = [list(_sheets(raw, "xlsx", "work.xlsx")) for raw in files]
    if intent.operation == "forecast":
        forecast_requirements([s for source in sources for s in source])
    if sheet or intent.measure != "hours" or intent.operation not in {"reconcile", "sum"}:
        raise ValueError("work_clarify_reconciliation")
    keys = {"entity": {"servobjectcode", "service object code", "asset id", "شناسه تجهیز"},
            "serial": {"serienummer", "serial number", "serial", "شماره سریال"},
            "feature": {"featurecode", "feature code", "کد ویژگی"},
            "catalogue": {"kenmerk", "feature id", "شناسه ویژگی"}}
    def unique(*roles):
        found = []
        for i, source in enumerate(sources):
            for name, _, header, measures in source:
                cols = [[j for j, v in enumerate(header) if _fold(v) in keys[role]]
                        if role in keys else [v[0] for v in measures.get(role, ())] for role in roles]
                if all(cols):
                    if any(len(c) != 1 for c in cols):
                        raise ValueError("work_duplicate_column")
                    found.append((i, name, [c[0] for c in cols], [header[c[0]] for c in cols]))
        if len(found) != 1:
            raise ValueError("work_clarify_reconciliation")
        return found[0]
    detail = unique("entity", "hours")
    bridge = unique("entity", "feature")
    # A dictionary has a unique key and supplies the definitions, unlike a report grouping.
    keys["definition"] = {"kenmerkomschrijving", "feature description", "شرح ویژگی"}
    catalogue = unique("catalogue", "definition")
    # Subset and exception reports are not a complete summary. Require a dedicated hours summary.
    candidates = []
    for i, source in enumerate(sources):
        for name, _, header, measures in source:
            serial = [j for j,v in enumerate(header) if _fold(v) in keys["serial"]]
            totals = [m[0] for m in measures.get("hours", []) if _fold(m[1]) in {"total","totaal","جمع","total hours","totaal uren","کل ساعات"}]
            if serial and totals and re.fullmatch(r"(?:uren per|hours per|ساعت به ازای) [\w ]+", _fold(name)):
                if len(serial) != 1 or len(totals) != 1:
                    raise ValueError("work_duplicate_column")
                candidates.append((i, name, serial + totals, [header[serial[0]], header[totals[0]]]))
    if len(candidates) != 1 or bridge[0] != detail[0] or len({detail[0], catalogue[0], candidates[0][0]}) != 3:
        raise ValueError("work_clarify_reconciliation")
    return dict(operation="dataset.scalar", intent=intent.model_dump(), sheet=detail[1], column=detail[3][1],
                detail=detail, summary=candidates[0], bridge=bridge, catalogue=catalogue)


def reconcile_hours(files, query, *, readback):
    from types import SimpleNamespace
    from .content_extraction import spreadsheet_rows
    from .delimited_data import compare_excel_totals
    detail, summary = query["detail"], query["summary"]
    pin = SimpleNamespace(key=detail[3][0], peer_sheet=summary[1], peer_key=summary[3][0], peer_column=summary[3][1])
    result = compare_excel_totals(files[detail[0]], files[summary[0]], {**query, "data_format":"xlsx"}, pin,
                                  readback=readback)
    row = result["rows"][0]
    if not row["matched_keys"]:
        raise ValueError("work_clarify_reconciliation")
    def projected(binding, n, errors=None):
        i, name, indices, names = binding
        header, *rows = spreadsheet_rows(files[i], name, project_keys=tuple(indices[:n]), skipped_errors=errors)
        if [v.strip() for v in header] != names[:n] or not rows or any(not v.strip() for r in rows for v in r):
            raise ValueError("work_clarify_reconciliation")
        return rows
    errors = {}
    catalogue = [v.rstrip(" ") for v, in projected(query["catalogue"], 1)]
    if len(set(catalogue)) != len(catalogue):
        raise ValueError("work_clarify_duplicate_feature")
    specs = projected(query["bridge"], 2, errors)
    entities = {key for key, in projected(detail, 1)}
    if readback:
        by_feature = {}
        for entity, feature in reversed(specs):
            by_feature.setdefault(feature.rstrip(" "), set()).add(entity)
        mapped = sum(key in by_feature for key in catalogue)
        linked = set().union(*(by_feature[key] for key in catalogue if key in by_feature))
        used = len(by_feature)
    else:
        dictionary = set(catalogue)
        features = {feature.rstrip(" ") for _, feature in specs}
        mapped = len(features & dictionary)
        linked = {entity for entity, feature in specs if feature.rstrip(" ") in dictionary}
        used = len(features)
    if not mapped or not linked & entities:
        raise ValueError("work_clarify_reconciliation")
    row.update(features_used=used, features_matched=mapped, catalogue_size=len(catalogue),
               entities_mapped=len(entities & linked), unmapped_entities=len(entities - linked),
               extra_entities=len({entity for entity, _ in specs} - entities),
               specification_rows=len(specs), unused_error_cells=sum(errors.values()))
    return result
