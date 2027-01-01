"""Read-only Work plans. Only Brain binds the user's qualifiers to attachment bytes."""
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, localcontext
from fractions import Fraction
import re

from .delimited_data import _table_rows, MAX_ROWS
from .work_intent import PersonalIntent, _sheets

# The model sees operation names only. Dates, rates and currency come from the original question.
_PATTERNS = (
    (r"(?:predict|forecast) profit and loss next month", "forecast", "profit"),
    (r"/?chart (?:sum of |total )?revenue by team", "chart", "revenue"),
    (r"gross profit by customer in (?P<currency>[a-z]{3}) for (?P<year>[0-9]{4})", "customer_profit", "profit"),
    (r"(?:compute |calculate )?total (?:vat|value added tax) in (?P<currency>[a-z]{3})", "vat", "tax"),
    (r"(?:check for |find )duplicate invoices(?: and suspicious payments)?", "duplicates", "rows"),
    (r"(?:identify |find )overdue unpaid invoices as of (?P<cutoff>[0-9]{4}-[0-9]{2}-[0-9]{2})", "overdue", "rows"),
    (r"reconcile invoice totals with payments by invoice", "invoice_match", "amount"),
    (r"(?:identify |find )orders without shipments", "shipment_gap", "rows"),
    (r"simulate (?P<rate>[0-9]{1,3}(?:\.[0-9]{1,6})?)% cost inflation on profit in (?P<currency>[a-z]{3})", "inflation", "profit"),
    (r"compare team efficiency by revenue per hour", "efficiency", "revenue"),
    (r"(?:predict|forecast) customer churn (?:for the )?next month", "churn", "customer"),
    (r"estimate probability of (?:the )?next purchase by customer", "purchase", "customer"),
    (r"(?:predict|forecast) demand next month by product", "demand", "amount"),
    (r"(?:predict|forecast) order delivery time", "delivery", "hours"),
    (r"rank actions by expected financial impact and confidence", "decisions", "profit"),
)


def resolve(question):
    from .work_snapshot import resolve_snapshot
    normalized = " ".join(question.lower().replace("‌"," ").split())
    snapshot = resolve_snapshot(normalized)
    if snapshot:
        return snapshot
    for pattern, operation, measure in _PATTERNS:
        match = re.fullmatch(pattern + r"[.?]?", " ".join(question.lower().split()))
        if match:
            return PersonalIntent(operation=operation, measure=measure), match.groupdict()
    return None


_FIELDS = {
    "chart": "team revenue currency", "customer_profit": "customer date revenue cost currency",
    "vat": "vat currency", "duplicates": "invoice", "overdue": "invoice status due_date",
    "invoice_match": "invoice revenue currency", "shipment_gap": "order shipment",
    "inflation": "revenue cost currency", "efficiency": "team revenue hours currency",
}


def table(raw, ext, fields):
    fmt = {"csv":"delimited", "tsv":"delimited", "xlsx":"xlsx", "json":"json"}.get(ext)
    if not fmt:
        raise ValueError("work_personal_format_unsupported")
    matches = []
    for sheet, delim, header, _ in _sheets(raw, fmt, "work."+ext):
        names = [name.lower().replace(" ", "_") for name in header]
        if len(set(names)) != len(names):
            raise ValueError("work_duplicate_column")
        if set(fields.split()) <= set(names):
            matches.append((sheet, delim, names))
    if len(matches) != 1:
        raise ValueError("work_select_one_sheet" if matches else "work_clarify_columns")
    sheet, delim, names = matches[0]
    rows = _table_rows(raw, delim, fmt, sheet, nullable_columns=None)
    next(rows)
    result = []
    for row in rows:
        if len(row) != len(names) or len(result) >= MAX_ROWS:
            raise ValueError("work_clarify_columns")
        record = dict(zip(names, row))
        selected = {}
        for key in fields.split():
            value = str(record[key]).strip() if record[key] is not None else ""
            if not re.fullmatch(r"[^\x00-\x1f\u202a-\u202e\u2066-\u2069]{1,96}", value):
                raise ValueError("work_clarify_columns")
            selected[key] = value
        result.append(selected)
    if not result:
        raise ValueError("work_clarify_columns")
    return sheet, result


def analyze(files, extension, plan, *, readback):
    intent, params = plan
    op = intent.operation
    if len(files) != (2 if op == "invoice_match" else 1):
        raise ValueError("work_clarify_sources")
    if "cutoff" in params and "stable" in params:
        from .work_snapshot import run_snapshot
        try:
            return run_snapshot(files[0], extension, plan, readback)
        except (ValueError, KeyError, TypeError, ArithmeticError, RecursionError):
            raise ValueError("work_clarify_analysis_contract") from None
    if op == "forecast":
        raise ValueError("work_clarify_history")
    if op not in _FIELDS:
        raise ValueError("work_clarify_" + op)
    sheet, rows = table(files[0], extension, _FIELDS[op])
    currency = params.get("currency", "").upper()
    if "currency" in rows[0]:
        currency = currency or rows[0]["currency"]
        if not re.fullmatch("[A-Z]{3}", currency) or any(row["currency"] != currency for row in rows):
            raise ValueError("work_clarify_currency")
    query = dict(operation="dataset."+op, sheet=sheet, column=op, currency=currency, **{
        k:v for k,v in params.items() if k != "currency"})
    count = len(rows)
    metrics = []

    # Reverse the scan and recompute with exact rationals. A disagreement blocks the proof.
    def num(value):
        if not re.fullmatch(r"-?[0-9]{1,24}(?:\.[0-9]{1,24})?", value):
            raise ValueError("work_clarify_columns")
        return Fraction(value) if readback else Decimal(value)

    def amounts(records, group, key):
        totals = defaultdict(int)
        for row in reversed(records) if readback else records:
            totals[row[group]] += num(row[key])
        return totals

    def show(value):
        rational = Fraction(value)
        if rational.denominator == 1:
            return str(rational.numerator)
        decimal = Decimal(rational.numerator) / Decimal(rational.denominator)
        return format(decimal, "f") if Fraction(decimal) == rational else str(rational)

    with localcontext() as ctx:
        ctx.prec = 100
        if op in ("vat", "inflation"):
            total = amounts(rows, "currency", "vat" if op=="vat" else "revenue")[currency]
            if op == "inflation":
                costs = amounts(rows, "currency", "cost")[currency]
                total -= costs * (1 + num(params["rate"])/100)
                metrics.append(["Cost inflation", params["rate"]+"%"])
            value = show(total)
        elif op in ("efficiency", "chart", "customer_profit"):
            group = "customer" if op == "customer_profit" else "team"
            if group == "customer":
                rows = [row for row in rows if date.fromisoformat(row["date"]).year == int(params["year"])]
                if not rows:
                    raise ValueError("work_clarify_columns")
            totals = amounts(rows, group, "revenue")
            if op == "customer_profit":
                costs = amounts(rows, group, "cost")
                totals = {k:v-costs[k] for k,v in totals.items()}
            if op == "efficiency":
                hours = amounts(rows, group, "hours")
                if any(h <= 0 for h in hours.values()):
                    raise ValueError("work_clarify_columns")
                totals = {k:Fraction(v)/Fraction(hours[k]) for k,v in totals.items()}
            maximum = max(abs(v) for v in totals.values())
            for key, amount in sorted(totals.items()):
                bar = ""
                if op == "chart" and maximum:
                    bar = "  " + "█"*round(abs(Fraction(amount)/Fraction(maximum))*20)
                metrics.append([key, show(amount)+bar])
            value = show(sum(totals.values())) if op != "efficiency" else str(len(totals))+" teams"
        else:
            if op == "invoice_match":
                query["peer_sheet"], peer = table(files[1], extension, "invoice amount currency")
                if any(row["currency"] != currency for row in peer):
                    raise ValueError("work_clarify_currency")
                count += len(peer)
                left, right = amounts(rows,"invoice","revenue"), amounts(peer,"invoice","amount")
                metrics = [[k, "unmatched · "+show(left.get(k,0)-right.get(k,0))]
                           for k in sorted(left.keys() | right.keys())
                           if k not in left or k not in right or left[k]!=right[k]]
            elif op == "duplicates":
                repeats = Counter(row["invoice"] for row in rows)
                metrics = [[k, str(v)+" rows · review line items"] for k,v in sorted(repeats.items()) if v>1]
            elif op == "overdue":
                cutoff = date.fromisoformat(params["cutoff"])
                if any(row["status"].lower() not in ("paid","unpaid") for row in rows):
                    raise ValueError("work_clarify_columns")
                metrics = [[k,"overdue"] for k in sorted({row["invoice"] for row in rows
                           if row["status"].lower()=="unpaid" and date.fromisoformat(row["due_date"])<cutoff})]
            else:
                if any(row["shipment"].lower() not in ("sent","missing") for row in rows):
                    raise ValueError("work_clarify_columns")
                metrics = [[k,"missing shipment"] for k in sorted({row["order"] for row in rows
                           if row["shipment"].lower()=="missing"})]
            value = str(len(metrics))
            if op == "duplicates":
                metrics.append(["Payment risk","Not assessed. Supply payment records and transaction IDs."])
    if len(metrics)>100:
        raise ValueError("work_clarify_scope_or_filter")
    return query, {"rows":[dict(value=value, rows_scanned=count, metrics=metrics)],"missing_fields":[]}


def contracted(raw, extension, question, *, readback):
    """Reuse the typed file readers without admitting server IDs or model-supplied policy."""
    import json
    from . import reconciliation as finance, prediction, predictive_suite as suite

    def unique(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError("work_clarify_scope_or_filter")
        return dict(pairs)

    # The explicit command is user input only. Never read a query from the attachment.
    payload = json.loads(question.removeprefix("/analysis "), object_pairs_hook=unique)
    if not isinstance(payload, dict) or payload.get("source_mode", "canonical_snapshot") != "canonical_snapshot":
        raise ValueError("work_clarify_scope_or_filter")
    op = payload.get("operation")
    if not isinstance(op, str):
        raise ValueError("work_clarify_scope_or_filter")
    # Only readers whose entire authority is a single submitted byte stream.
    if op in ("finance.forecast", "finance.risk-review"):
        contract, reader = prediction.PredictiveQuery, prediction.analyze
    elif op == "finance.predictive-model":
        contract, reader = suite.LearnedPredictiveQuery, suite.analyze_learned
    elif op == "finance.labelled-classification":
        contract, reader = suite.LabelledClassificationQuery, suite.analyze_labelled_classification
    elif op.startswith("organization."):
        contract, reader = suite.EnterpriseAnalysisQuery, suite.analyze_enterprise
    elif op == "finance.ledger":
        contract, reader = finance.LedgerQuery, finance.analyze_ledger
    elif op == "finance.loan":
        contract, reader = finance.LoanSourceQuery, finance.analyze_loan
    elif op in ("finance.invoice-subtotal","finance.invoice-tax"):
        contract, reader = finance.InvoiceSubtotalQuery, finance.analyze_invoice_subtotal
    elif op == "finance.payables":
        contract, reader = finance.PayablesQuery, finance.analyze_payables
    elif op == "finance.project-budget":
        contract, reader = finance.ProjectBudgetQuery, finance.analyze_project_budget
    elif op == "finance.asset-snapshot":
        contract, reader = finance.AssetSnapshotQuery, finance.analyze_asset_snapshot
    else:
        raise ValueError("work_clarify_scope_or_filter")
    query = contract.model_validate(payload)
    fmt = {"csv":"delimited", "tsv":"delimited", "xlsx":"xlsx", "json":"json"}.get(extension)
    if not fmt or getattr(query,"data_format",None) != fmt:
        raise ValueError("work_personal_format_unsupported")
    data = reader(raw, query, readback=readback)
    if data["missing_fields"] or not 1 <= len(data["rows"]) <= 100:
        raise ValueError("work_clarify_scope_or_filter")
    metrics = [[str(index),json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)]
               for index,row in enumerate(data["rows"],1)]
    if sum(len(text) for _,text in metrics)>32000:
        raise ValueError("work_clarify_scope_or_filter")
    header = dict(operation="dataset.analysis", sheet=getattr(query,"sheet",None),
                  column=op, parameters=query.model_dump(mode="json"))
    return header, {"rows":[dict(value=str(len(metrics))+" result rows",
                                 rows_scanned=data["rows"][0].get("row_count",len(metrics)), metrics=metrics)],"missing_fields":[]}
