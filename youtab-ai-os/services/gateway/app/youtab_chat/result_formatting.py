"""Format verified source data for tables, charts and export responses."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import re
from datetime import date
from decimal import Decimal, localcontext
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .result_writer import Language


_NUMBER = re.compile(r"^-?[0-9]+(?:\.[0-9]+)?$")
_BUSINESS_COPY = {
    "en": ("Verified source report", "The exact registered read was independently reproduced.",
           "Verification covers the source-bound calculation, not future outcomes or confirmed fraud.",
           "Date", "Value", "Field"),
    "fa": ("گزارش منبع تأییدشده", "خواندن دقیق منبع ثبت‌شده به‌طور مستقل بازتولید شد.",
           "تأیید مربوط به محاسبه و منبع است؛ تحقق پیش‌بینی یا وقوع تقلب را اثبات نمی‌کند.",
           "تاریخ", "مقدار", "فیلد"),
    "nl": ("Geverifieerd bronrapport", "De exacte geregistreerde leesopdracht is onafhankelijk gereproduceerd.",
           "Verificatie betreft de brongebonden berekening, niet toekomstige uitkomsten of bewezen fraude.",
           "Datum", "Waarde", "Veld"),
}


def _report_cell(value):
    # Nested values retain their canonical structure as JSON, without rounding.
    return value if value is None or isinstance(value, str) else json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    )


def _csv_cell(value):
    # R4 export_render formula guard, extended to leading whitespace. Plain
    # signed decimal strings remain exact; no formulas/URLs/HTML are executed.
    text = "" if value is None else str(value)
    if not _NUMBER.fullmatch(text) and text.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + text
    if text.startswith(("\t", "\r", "\n")):
        return "'" + text
    return text


def _verified_series_chart(rows,kind):
    """Adapt R4 chart OHLC guards as data only, behind the existing proof gate.

    No donor UI/SVG/executable content. A candle requires explicit source OHLC,
    date, instrument and currency; never manufacture OHLC from one aggregate.
    """
    if kind!="candlestick":return None
    required={"date","open","high","low","close","instrument","currency"}
    def refused(reason):return {"status":"refused","kind":kind,"reason":reason,"points":[]}
    if not rows or len(rows)>100 or any(not required<=set(row) for row in rows):
        return refused("complete_bounded_source_ohlc_date_instrument_currency_required")
    if any(not isinstance(row["instrument"],str) or not isinstance(row["currency"],str) for row in rows):
        return refused("single_explicit_source_instrument_and_currency_required")
    instruments={row["instrument"] for row in rows}
    currencies={row["currency"] for row in rows}
    if len(instruments)!=1 or not next(iter(instruments),"").strip() or len(currencies)!=1 or not re.fullmatch(r"[A-Z]{3}",next(iter(currencies),"")):
        return refused("single_explicit_source_instrument_and_currency_required")
    candles=[];seen=set()
    for row in rows:
        if row["instrument"] not in instruments or row["currency"] not in currencies:return refused("source_series_scope_conflict")
        stamp=row["date"]
        try:
            if not isinstance(stamp,str) or date.fromisoformat(stamp).isoformat()!=stamp or stamp in seen:return refused("distinct_iso_source_dates_required")
        except ValueError:return refused("distinct_iso_source_dates_required")
        seen.add(stamp);values={}
        for field in ("open","high","low","close"):
            text=str(row[field])
            if isinstance(row[field],bool) or len(text)>80 or not _NUMBER.fullmatch(text):return refused("exact_finite_source_ohlc_required")
            values[field]=Decimal(text)
        if not values["low"]<=min(values["open"],values["close"])<=max(values["open"],values["close"])<=values["high"]:
            return refused("source_ohlc_bounds_invalid")
        candles.append({"date":stamp,**{field:str(row[field]) for field in values}})
    return {"status":"ready","kind":kind,"candles":sorted(candles,key=lambda row:row["date"]),
            "instrument":next(iter(instruments)),"currency":next(iter(currencies)),
            "values":"exact_source_strings","geometry":"client_projection_approximate",
            "provenance":"same_verified_response_rows","omitted_rows":0}


def _business_report(content: str, language: Language, *, export_formats=(), exported_at=None, chart_kind="auto") -> dict:
    """Headless data projection only; never writes files or executes a tool.

    CSV/JSON are serialized response data. Native export writes still require
    their own admitted effect/approval contract. The original response remains
    authoritative; bounded views disclose omissions and never invent fields.
    """
    title, _, _, date_label, value_label, field_label = _BUSINESS_COPY[language]
    if len(content) > 262144:
        return {"status": "original_response_only", "reason": "report_size_bound_exceeded"}
    document = json.loads(content)
    rows = document.get("rows") if isinstance(document, dict) else None
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        return {"status": "original_json_only", "json": content, "title": title}
    if len(rows) > 500 or len({key for row in rows for key in row}) > 100:
        return {"status": "original_json_only", "json": content, "title": title,
                "reason": "table_bound_exceeded"}
    columns = sorted({key for row in rows for key in row})
    headers = [{"date": date_label, "value": value_label, "field": field_label}.get(c, c)
               for c in columns]
    table = [[_report_cell(row.get(c)) for c in columns] for row in rows]
    financial_details=None
    if rows and rows[0].get("kind")=="financial_oversight":
        # A readable evidence table from the same verified response. Keep the
        # original JSON export unchanged;do not let prose invent financial facts.
        try:
            details=json.loads(rows[0]["details"])
            display=[]
            for row in rows[1:]:
                item=json.loads(row["item"])
                if not isinstance(item,dict):raise ValueError("financial finding shape")
                source=item.get("source",{})
                citation=json.dumps(source,sort_keys=True,ensure_ascii=False) if isinstance(source,dict) else str(source)
                display.append([str(item.get("category","observation")),str(item.get("component","review")),
                                str(item.get("code","REVIEW_SIGNAL")),citation,
                                _report_cell(item.get("evidence",item.get("review",item))),str(item.get("interpretation",""))])
            if not isinstance(details,dict):raise ValueError("financial scope shape")
        except (ValueError,TypeError,KeyError):
            pass  # Preserve the original table/JSON rather than invent a view.
        else:
            columns=["classification","component","finding","source_reference","source_evidence","limitation"]
            headers={"en":["Classification","Control","Finding","Source","Evidence","Limitation"],
                     "nl":["Classificatie","Controle","Bevinding","Bron","Bewijs","Beperking"],
                     "fa":["نوع یافته","کنترل","یافته","منبع","مدرک","محدودیت"]}[language]
            table=display;financial_details=details
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow([_csv_cell(c) for c in headers])
    writer.writerows([_csv_cell(value) for value in row] for row in table)
    csv_text = "\ufeff" + buffer.getvalue()
    # Chart only a named quantitative field. Never mix quantities or infer a
    # unit from arbitrary numeric IDs. Exact labels are separate from geometry.
    points = []
    field = next((key for key in ("point_minor", "sum", "total", "value", "amount_minor")
                  if any(len(str(row.get(key, ""))) <= 80 and
                         _NUMBER.fullmatch(str(row.get(key, ""))) for row in rows)), None)
    if field:
        for index, row in enumerate(rows):
            value = row.get(field)
            if isinstance(value, bool) or len(str(value)) > 80 or not _NUMBER.fullmatch(str(value)):
                continue
            label = next((row[k] for k in ("date", "group", "name", "unit", "id")
                          if row.get(k) is not None), str(index + 1))
            points.append({"row_index": index, "label": str(label), "value": str(value)})
        with localcontext() as context:
            context.prec = 80
            maximum = max((abs(Decimal(p["value"])) for p in points), default=Decimal(0))
            for point in points:
                point["ratio"] = float(Decimal(point["value"]) / maximum) if maximum else 0.0
    report = {
        "status": "ready", "title": title, "language": language,
        "columns": columns, "headers": headers, "rows": table,
        "row_count": len(table), "missing_fields": document.get("missing_fields", []),
        "chart": {"status": "ready" if points else "not_applicable_no_named_quantity",
                  "field": field, "points": points, "geometry": "relative_magnitude_approximate",
                  "values": "exact_source_strings", "units": "source_field_units_not_converted",
                  "omitted_rows": len(rows) - len(points)},
        "exports": {
            "scope": "verified_response_serialization_no_filesystem_write",
            "json": {"media_type": "application/json", "content": content,
                     "sha256": hashlib.sha256(content.encode()).hexdigest()},
            "csv": {"media_type": "text/csv;charset=utf-8", "content": csv_text,
                    "sha256": hashlib.sha256(csv_text.encode()).hexdigest(),
                    "text_formula_guard": True, "null_cell": "empty; use JSON to distinguish null"},
        },
    }
    if financial_details is not None:
        report.update(financial_review_status=rows[0].get("review_status"),
                      financial_coverage=financial_details.get("financial_coverage",{}),
                      financial_summary=financial_details.get("financial_oversight",{}),
                      source_row_count=len(rows),omitted_financial_findings=rows[0].get("omitted",0),
                      financial_assurance="declared_recorded_sources_only;no_health_certification_or_audit_opinion")
    requested_chart=_verified_series_chart(rows,chart_kind)
    if requested_chart is not None:
        report["chart"]=requested_chart
    elif chart_kind=="line":
        dates=[row.get("date") for row in rows]
        try:
            valid=bool(points) and len(points)==len(rows) and len(set(dates))==len(dates) and all(isinstance(day,str) and date.fromisoformat(day).isoformat()==day for day in dates)
        except (ValueError,TypeError):valid=False
        if not valid:report["chart"]={"status":"refused","kind":"line","reason":"complete_distinct_dated_quantity_required","points":[]}
        else:
            report["chart"]["kind"]="line"
            report["chart"]["points"]=sorted(points,key=lambda point:dates[point["row_index"]])
    else:
        report["chart"]["kind"]="bar"
    if export_formats:
        from app.youtab_chat.export_render import RenderRefused, render_binary

        table = {"headers": headers, "rows": table, "lang": language, "kind": "table",
                 "title": title, "exported_at": exported_at}
        for fmt in dict.fromkeys(export_formats):
            if fmt in {"csv", "json"}:
                entry = report["exports"][fmt]
                entry.update(status="ready", filename=f"simorgh-report.{fmt}", encoding="utf-8",
                             size_bytes=len(entry["content"].encode("utf-8")), storage_status="not_written")
                continue
            try:
                data, layout = render_binary(fmt, table)
            except ImportError:
                report["exports"][fmt] = {"status": "not_available", "reason": "dependency_unavailable"}
            except RenderRefused as exc:
                report["exports"][fmt] = {"status": "refused", "reason": str(exc)}
            else:
                report["exports"][fmt] = {
                    "status": "ready", "filename": f"simorgh-report.{fmt}",
                    "media_type": "application/pdf" if fmt == "pdf" else
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    "encoding": "base64", "content": base64.b64encode(data).decode("ascii"),
                    "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data),
                    "layout": layout, "storage_status": "not_written",
                }
    return report
