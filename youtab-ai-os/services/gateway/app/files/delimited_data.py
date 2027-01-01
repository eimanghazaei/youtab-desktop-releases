"""Bounded delimited-file primitives adapted from R4 datasets/ingest.py."""

from __future__ import annotations

import csv
import io
import json
import operator
import re
from fractions import Fraction
from math import isqrt
from decimal import Decimal, localcontext
from datetime import date

from app.files.jalali import calendar_date

MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_ROWS = 50_000
MAX_COLUMNS = 100
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫", "01234567890123456789.")
_NUMBER = re.compile(r"[+-]?[0-9]{1,16}(?:\.[0-9]{1,16})?")


def compile_row_expression(expression, allowed_columns=None):
    """Adapt R4 expr AST to a bounded, data-only postfix row program.

    The existing query owns aggregation. No nested aggregates, executable
    Python/SQL, metric registry, side effects or independently executing plan.
    """
    pending=[(expression,0,False)];program=[];columns=set();nodes=0
    while pending:
        node,depth,visited=pending.pop()
        if not isinstance(node,dict):raise ValueError("row expression must contain typed objects")
        kind=node.get("t")
        if visited:
            program.append(("neg" if kind=="neg" else node["op"],None));continue
        nodes+=1
        if nodes>24 or depth>8:raise ValueError("row expression exceeds node/depth budget")
        if kind=="num" and set(node)=={"t","v"}:
            value=node["v"]
            if not isinstance(value,str) or not _NUMBER.fullmatch(value) or abs(Decimal(value))>Decimal("1e12"):
                raise ValueError("bounded exact expression literal required")
            program.append(("num",value))
        elif kind=="col" and set(node)=={"t","name"}:
            name=node["name"]
            if (not isinstance(name,str) or not name.strip() or len(name)>100 or name==_ROW_WEIGHT
                    or allowed_columns is not None and name not in allowed_columns):raise ValueError("unknown/reserved expression column")
            columns.add(name);program.append(("col",name))
        elif kind=="neg" and set(node)=={"t","a"}:
            pending.extend(((node,depth,True),(node["a"],depth+1,False)))
        elif kind=="bin" and set(node)=={"t","op","l","r"} and isinstance(node["op"],str) and node["op"] in {"add","sub","mul","div"}:
            pending.extend(((node,depth,True),(node["r"],depth+1,False),(node["l"],depth+1,False)))
        else:raise ValueError("unknown/extra row expression fields or operation")
    if not columns:raise ValueError("row expression must reference an actual source column")
    return program,columns


def compile_aggregate_expression(expression, allowed_columns=None):
    """Compile donor scalar/row AST levels under one global budget.

    Every aggregate consumes a numeric source row expression. Scalar columns,
    nested aggregates, implicit sums and approximate statistics are refused.
    """
    pending=[(expression,0,False)];nodes=0;columns=set()
    while pending:
        node,depth,inside=pending.pop()
        if not isinstance(node,dict):raise ValueError("aggregate expression requires typed objects")
        nodes+=1
        if nodes>24 or depth>8:raise ValueError("aggregate expression exceeds global node/depth budget")
        kind=node.get("t")
        if kind=="agg" and set(node)=={"t","f","a"}:
            if inside or not isinstance(node["f"],str) or node["f"] not in {"sum","avg","min","max","count"}:
                raise ValueError("unsupported or nested aggregate")
            pending.append((node["a"],depth+1,True))
        elif kind=="num" and set(node)=={"t","v"}:
            value=node["v"]
            if not isinstance(value,str) or not _NUMBER.fullmatch(value) or abs(Decimal(value))>Decimal("1e12"):
                raise ValueError("bounded exact expression literal required")
        elif kind=="col" and set(node)=={"t","name"}:
            name=node["name"]
            if (not inside or not isinstance(name,str) or not name.strip() or len(name)>100 or name==_ROW_WEIGHT
                    or allowed_columns is not None and name not in allowed_columns):
                raise ValueError("unknown/reserved or unaggregated expression column")
            columns.add(name)
        elif kind=="neg" and set(node)=={"t","a"}:
            pending.append((node["a"],depth+1,inside))
        elif kind=="bin" and set(node)=={"t","op","l","r"} and isinstance(node["op"],str) and node["op"] in {"add","sub","mul","div"}:
            pending.extend(((node["r"],depth+1,inside),(node["l"],depth+1,inside)))
        else:raise ValueError("unknown/extra aggregate expression fields or operation")
    leaves=[];program=[];pending=[(expression,False)]
    while pending:
        node,visited=pending.pop();kind=node["t"]
        if visited:program.append(("neg" if kind=="neg" else node["op"],None))
        elif kind=="agg":
            row_program,_=compile_row_expression(node["a"],allowed_columns)
            program.append(("agg",len(leaves)));leaves.append((node["f"],row_program))
            if len(leaves)>8:raise ValueError("aggregate expression leaf budget exceeded")
        elif kind=="num":program.append(("num",node["v"]))
        elif kind=="neg":pending.extend(((node,True),(node["a"],False)))
        else:pending.extend(((node,True),(node["r"],False),(node["l"],False)))
    if not leaves:raise ValueError("aggregate expression must aggregate source columns")
    return program,leaves,columns


def _readback_pair(operation,left,right):
    """Independent reduced integer arithmetic for row and grouped readback."""
    from math import gcd
    ln,ld=left;rn,rd=right
    if operation=="add":numerator,denominator=ln*rd+rn*ld,ld*rd
    elif operation=="sub":numerator,denominator=ln*rd-rn*ld,ld*rd
    elif operation=="mul":numerator,denominator=ln*rn,ld*rd
    elif operation=="div":
        if rn==0:raise ValueError("expression division by zero")
        numerator,denominator=ln*rd,ld*rn
    else:raise ValueError("uncompiled readback expression operation")
    divisor=gcd(numerator,denominator)
    if denominator<0:divisor=-divisor
    numerator,denominator=numerator//divisor,denominator//divisor
    if numerator.bit_length()>1024 or denominator.bit_length()>1024:raise ValueError("readback expression rational budget exceeded")
    return numerator,denominator


def _expression_number(value,decimal_comma):
    if not isinstance(value,str):raise ValueError("numeric expression source cell required")
    if value is None:
        raise ValueError("expression operand cannot be null")
    value=value.strip().translate(_DIGITS)
    if decimal_comma:value=value.replace(",",".")
    if not _NUMBER.fullmatch(value):raise ValueError("non-numeric expression source cell;no implicit null/zero")
    return value


def _bounded_expression_fraction(value):
    if value.numerator.bit_length()>1024 or value.denominator.bit_length()>1024:
        raise ValueError("expression rational budget exceeded")
    return value


def evaluate_row_expression(program,row,*,decimal_comma=False,aggregates=None):
    stack=[]
    for operation,argument in program:
        if operation=="num":stack.append(Fraction(argument))
        elif operation=="agg":stack.append(aggregates[argument])
        elif operation=="col":stack.append(Fraction(_expression_number(row[argument],decimal_comma)))
        elif operation=="neg":stack[-1]=-stack[-1]
        else:
            right,left=stack.pop(),stack.pop()
            if operation=="add":value=left+right
            elif operation=="sub":value=left-right
            elif operation=="mul":value=left*right
            elif operation=="div":
                if not right:raise ValueError("expression division by zero")
                value=left/right
            else:raise ValueError("uncompiled expression operation")
            stack.append(_bounded_expression_fraction(value))
    if len(stack)!=1:raise ValueError("invalid expression stack")
    return _bounded_expression_fraction(stack[0])


def readback_row_expression(program,row,*,decimal_comma=False,aggregates=None):
    """Separate integer-pair arithmetic, sourced via exact Decimal conversion."""
    stack=[]
    for operation,argument in program:
        if operation in {"num","col"}:
            literal=argument if operation=="num" else _expression_number(row[argument],decimal_comma)
            stack.append(Decimal(literal).as_integer_ratio())
        elif operation=="agg":stack.append(aggregates[argument])
        elif operation=="neg":
            numerator,denominator=stack.pop();stack.append((-numerator,denominator))
        else:
            right,left=stack.pop(),stack.pop()
            stack.append(_readback_pair(operation,left,right))
    if len(stack)!=1:raise ValueError("invalid readback expression stack")
    return _bounded_expression_fraction(Fraction(*stack[0]))


def parse_row_expression_text(text, *, aggregate=False):
    """Closed R4 arithmetic precedence with exact source column spellings."""
    if not isinstance(text,str) or len(text)>250:raise ValueError("expression text budget exceeded")
    token=re.compile(r'\s*("[^"\r\n]{1,100}"|[0-9۰-۹٠-٩]+(?:[.٫][0-9۰-۹٠-٩]+)?|[^\W\d][\w\u200c]*|[()+*/-])')
    tokens=[];offset=0
    while offset<len(text):
        if not text[offset:].strip():break
        match=token.match(text,offset)
        if match is None or len(tokens)>=48:raise ValueError("unknown expression text or token budget exceeded")
        tokens.append(match[1]);offset=match.end()
    position=0;precedence={"+":1,"-":1,"*":2,"/":2};operators={"+":"add","-":"sub","*":"mul","/":"div"}
    def parse(minimum=0,depth=0):
        nonlocal position
        if depth>8 or position>=len(tokens):raise ValueError("incomplete/deep row expression")
        current=tokens[position];position+=1
        if current in {"+","-"}:
            operand=parse(3,depth+1);left=operand if current=="+" else {"t":"neg","a":operand}
        elif current=="(":
            left=parse(0,depth+1)
            if position>=len(tokens) or tokens[position]!=")":raise ValueError("unclosed expression parentheses")
            position+=1
        elif current.startswith('"'):
            left={"t":"col","name":json.loads(current)}
        elif _NUMBER.fullmatch(current.translate(_DIGITS)):
            left={"t":"num","v":current.translate(_DIGITS)}
        elif aggregate and position<len(tokens) and tokens[position]=="(" and current.lower() in {
                "sum","total","som","totaal","مجموع","avg","average","mean","gemiddelde","میانگین",
                "min","minimum","کمینه","max","maximum","بیشینه","count","aantal","تعداد"}:
            functions={**dict.fromkeys(("sum","total","som","totaal","مجموع"),"sum"),
                **dict.fromkeys(("avg","average","mean","gemiddelde","میانگین"),"avg"),
                **dict.fromkeys(("min","minimum","کمینه"),"min"),
                **dict.fromkeys(("max","maximum","بیشینه"),"max"),
                **dict.fromkeys(("count","aantal","تعداد"),"count")}
            position+=1;argument=parse(0,depth+1)
            if position>=len(tokens) or tokens[position]!=")":raise ValueError("unclosed aggregate parentheses")
            position+=1;left={"t":"agg","f":functions[current.lower()],"a":argument}
        elif re.fullmatch(r"[^\W\d][\w\u200c]*",current):left={"t":"col","name":current}
        else:raise ValueError("invalid expression operand")
        while position<len(tokens) and tokens[position] in precedence and precedence[tokens[position]]>=minimum:
            operator=tokens[position];position+=1
            right=parse(precedence[operator]+1,depth+1)
            left={"t":"bin","op":operators[operator],"l":left,"r":right}
        return left
    result=parse()
    if position!=len(tokens):raise ValueError("unconsumed row expression text")
    (compile_aggregate_expression if aggregate else compile_row_expression)(result)
    return result


def parse_aggregate_expression_text(text):
    """Explicit aggregate calls; no implicit scalarization or ignored words."""
    return parse_row_expression_text(text,aggregate=True)


_SCALAR_TYPE_WORDS = {
    "number": "number", "numeriek": "number", "عددی": "number",
    "text": "text", "tekst": "text", "متنی": "text",
}
_SCALAR_WORDS = (
    ("count rows", "in", r"number|text", {
        "sum of": "sum", "average of": "avg", "mean of": "avg", "minimum of": "min",
        "maximum of": "max", "count distinct of": "count_distinct",
        "sample standard deviation of": "stddev",
    }),
    ("tel rijen", "in", r"numeriek|tekst", {
        "som van": "sum", "gemiddelde van": "avg", "minimum van": "min", "maximum van": "max",
        "aantal unieke waarden in": "count_distinct", "steekproefstandaardafwijking van": "stddev",
    }),
    ("تعداد سطرها", "در", r"عددی|متنی", {
        "مجموع": "sum", "میانگین": "avg", "کمینه": "min", "بیشینه": "max", "تعداد یکتا": "count_distinct",
        "انحراف معیار نمونه": "stddev",
    }),
)


def _parse_scalar_query_text(text: str, field: str) -> dict | None:
    """Map a complete file-assignment sentence to the existing scalar query."""
    for row_count, locative, type_words, aggregates in _SCALAR_WORDS:
        file_format = rf"(?: {locative} (?P<file_format>CSV|JSON))?"
        match = re.fullmatch(re.escape(row_count) + file_format, text, re.IGNORECASE)
        if match:
            return {
                "operation": "dataset.row_count",
                "data_format": "json" if (match["file_format"] or "").lower() == "json" else "delimited",
            }
        for phrase, aggregate in aggregates.items():
            value_type = "" if aggregate in {"sum", "avg", "stddev"} else rf" (?P<value_type>{type_words})"
            match = re.fullmatch(
                re.escape(phrase) + value_type + rf" (?P<column>{field})" + file_format,
                text,
                re.IGNORECASE,
            )
            if not match:
                continue
            kind = match.groupdict().get("value_type")
            normalized_kind = "number" if kind is None else _SCALAR_TYPE_WORDS.get(kind.lower())
            if normalized_kind is None:
                raise ValueError("unrecognized scalar type")
            name = match["column"]
            return {
                "operation": "dataset.scalar",
                "aggregate": aggregate,
                "column": json.loads(name) if name.startswith('"') else name,
                "value_type": normalized_kind,
                "data_format": "json" if (match["file_format"] or "").lower() == "json" else "delimited",
            }
    return None


def parse_file_query_text(text: str) -> dict:
    """Whole-question file grammar, following R4's consumed-input rule."""
    if not text or len(text) > 500:
        raise ValueError("file question exceeds limits")
    # Column names are data: retain exact Unicode spelling and quoted spaces.
    # Never translate, case-fold or resolve a column by substring.
    field = r'(?:"[^"\r\n]{1,100}"|[^\W\d][\w\u200c]{0,99})'
    scalar = _parse_scalar_query_text(text, field)
    if scalar is not None:
        return scalar
    count = r"(?P<top_n>[0-9۰-۹٠-٩]{1,3})"
    measure = rf"(?:(?:expression|uitdrukking|عبارت) (?P<row_expression>\([^;\r\n]{{1,248}}\))|(?P<column>{field}))"
    group = rf"(?P<group_by>{field})"
    condition = rf"(?P<filter_column>{field})"
    value = r'(?P<filter_value>"[^"\r\n]{1,100}"|[+-]?[0-9۰-۹٠-٩]{1,16}(?:[.٫][0-9۰-۹٠-٩]{1,16})?|[^\s.;"]{1,100})'
    day = r"(?:[0-9۰-۹٠-٩]{4}[-/][0-9۰-۹٠-٩]{1,2}[-/][0-9۰-۹٠-٩]{1,2}|[0-9۰-۹٠-٩]{1,2} [^0-9۰-۹٠-٩/\r\n]{2,20} [0-9۰-۹٠-٩]{4})"
    date_field = rf"(?P<date_column>{field})"
    start, end = rf"(?P<date_start>{day})", rf"(?P<date_end>{day})"
    calendars = r"(?P<calendar>Jalali|Gregorian|Gregoriaans|جلالی|میلادی)"
    patterns = (
        rf"(?:show )?top {count} (?P<aggregate>expression) (?P<aggregate_expression>\([^;\r\n]{{1,248}}\)) by {group}(?: per (?P<grain>month|year))?(?: where {condition} (?P<filter_op>contains|is not|!=|>=|<=|>|<|is|=) {value})?(?: during {date_field} from {calendars} {start} through {end})?",
        rf"(?:toon )?top {count} (?P<aggregate>uitdrukking) (?P<aggregate_expression>\([^;\r\n]{{1,248}}\)) per {group}(?: per (?P<grain>maand|jaar))?(?: waar {condition} (?P<filter_op>bevat|niet gelijk aan|groter dan of gelijk aan|kleiner dan of gelijk aan|groter dan|kleiner dan|is|gelijk aan) {value})?(?: in {date_field} van {calendars} {start} tot en met {end})?",
        rf"(?:نمایش )?{count} گروه برتر (?P<aggregate>عبارت) (?P<aggregate_expression>\([^;\r\n]{{1,248}}\)) بر اساس {group}(?: به تفکیک (?P<grain>ماه|سال))?(?: که {condition} (?P<filter_op>شامل|نابرابر|بزرگتر یا مساوی|کوچکتر یا مساوی|بزرگتر|کوچکتر|برابر) {value} است)?(?: در بازه {date_field} از {calendars} {start} تا {end})?",
        rf"(?:show )?top {count} (?P<aggregate>sum|total|average|mean|avg|minimum|min|maximum|max|count distinct|count) of {measure} by {group}(?: per (?P<grain>month|year))?(?: where {condition} (?P<filter_op>contains|is not|!=|>=|<=|>|<|is|=) {value})?(?: during {date_field} from {calendars} {start} through {end})?",
        rf"(?:toon )?top {count} (?P<aggregate>som|totaal|gemiddelde|minimum|maximum|aantal uniek|aantal) van {measure} per {group}(?: per (?P<grain>maand|jaar))?(?: waar {condition} (?P<filter_op>bevat|niet gelijk aan|groter dan of gelijk aan|kleiner dan of gelijk aan|groter dan|kleiner dan|is|gelijk aan) {value})?(?: in {date_field} van {calendars} {start} tot en met {end})?",
        rf"(?:نمایش )?{count} گروه برتر (?P<aggregate>مجموع|میانگین|کمینه|بیشینه|تعداد یکتا|تعداد) {measure} بر اساس {group}(?: به تفکیک (?P<grain>ماه|سال))?(?: که {condition} (?P<filter_op>شامل|نابرابر|بزرگتر یا مساوی|کوچکتر یا مساوی|بزرگتر|کوچکتر|برابر) {value} است)?(?: در بازه {date_field} از {calendars} {start} تا {end})?",
    )
    for pattern in patterns:
        match = re.fullmatch(pattern, text, re.IGNORECASE)
        if match is None:
            continue
        parts = match.groupdict()
        for key in ("column", "group_by", "filter_column", "date_column"):
            if parts.get(key) and parts[key].startswith('"'):
                parts[key] = json.loads(parts[key])
        top_n = int(parts["top_n"])
        if not 1 <= top_n <= 100:
            raise ValueError("file question top_n exceeds limits")
        literal = parts["filter_value"]
        if literal and literal.startswith('"'):
            literal = json.loads(literal)
        filter_op = (parts["filter_op"] or "").lower()
        contains = filter_op in {"contains", "bevat", "شامل"}
        return {
            "column": parts.get("column"), "group_by": parts["group_by"], "top_n": top_n,
            **({"row_expression":parse_row_expression_text(parts["row_expression"])} if parts.get("row_expression") else {}),
            **({"aggregate_expression":parse_aggregate_expression_text(parts["aggregate_expression"])} if parts.get("aggregate_expression") else {}),
            **({"distinct_type":"number"} if parts.get("row_expression") and parts["aggregate"].lower() in {"count distinct","aantal uniek","تعداد یکتا"} else {}),
            "aggregate": {
                **dict.fromkeys(("expression","uitdrukking","عبارت"),"expression"),
                **dict.fromkeys(("sum", "total", "som", "totaal", "مجموع"), "sum"),
                **dict.fromkeys(("average", "mean", "avg", "gemiddelde", "میانگین"), "avg"),
                **dict.fromkeys(("minimum", "min", "کمینه"), "min"),
                **dict.fromkeys(("maximum", "max", "بیشینه"), "max"),
                **dict.fromkeys(("count", "aantal", "تعداد"), "count"),
                **dict.fromkeys(("count distinct", "aantal uniek", "تعداد یکتا"), "count_distinct"),
            }[parts["aggregate"].lower()],
            **({"grain":{"month":"month","maand":"month","ماه":"month","year":"year","jaar":"year","سال":"year"}[parts["grain"].lower()]} if parts.get("grain") else {}),
            "delimiter": ",",
            **({"where_op": {"is not":"ne","!=":"ne","niet gelijk aan":"ne","نابرابر":"ne",
                ">":"gt","groter dan":"gt","بزرگتر":"gt",">=":"gte","groter dan of gelijk aan":"gte","بزرگتر یا مساوی":"gte",
                "<":"lt","kleiner dan":"lt","کوچکتر":"lt","<=":"lte","kleiner dan of gelijk aan":"lte","کوچکتر یا مساوی":"lte"}[parts["filter_op"].lower()]}
                if filter_op and not contains and filter_op not in {"is","=","gelijk aan","برابر"} else {}),
            "where": (parts["filter_column"], literal) if literal is not None and not contains else None,
            **({"predicates": [{"column": parts["filter_column"], "op": "contains",
                               "value_type": "text", "values": [literal]}]} if contains else {}),
            "date_range": (parts["date_column"], calendar_date(parts["date_start"], parts["calendar"]),
                           calendar_date(parts["date_end"], parts["calendar"])) if parts["date_column"] else None,
        }
    raise ValueError("file question requires clarification")


def resolve_work_question(raw, fmt, filename, question):
    """Lower a whole question against the owned snapshot. Never choose the first of several matches."""
    from app.files.content_extraction import spreadsheet_rows, legacy_spreadsheet_rows
    from app.files.sql_data import sqlite_rows, sql_rows
    text = question.strip().rstrip("?؟").strip()
    text = re.sub(r"^(?:please |لطفاً |لطفا |kun je |kunt u |can you |could you )", "", text, flags=re.I)
    if re.fullmatch(r"تطبیق دو فایل|reconcile (?:these|the) files|vergelijk deze bestanden", text, re.I):
        raise ValueError("work_reconciliation_requires_two_files_sheets_amount_columns_and_keys")
    if fmt == "xlsx" and re.fullmatch(
        r"پیش[ ‌]?بینی سود و زیان(?: را انجام بده| انجام بده| کن)?"
        r"|سود و زیان(?: این (?:فایل|فایل‌ها|شرکت))? (?:را |رو )?پیش[ ‌]?بینی کن"
        r"|(?:pishbini(?:e)? so[ou]d (?:va|o) zian anjam bede|so[ou]d (?:va|o) zian ro pishbini kon)"
        r"|forecast profit and loss|voorspel winst en verlies", text, re.I
    ):
        from .work_intent import FileIntent, resolve_measure
        return resolve_measure(raw, fmt, filename, FileIntent(operation="forecast", measure="profit"))
    if fmt in {"docx", "image", "text", "pdf"}:
        if re.fullmatch(r"how many lines (?:are there )?in (?:this|the) (?:file|document)|hoeveel regels (?:heeft dit bestand|staan er in dit bestand)|این (?:فایل|سند|تصویر) چند خط دارد", text, re.I):
            text = "count lines"
        match = re.fullmatch(r'(?:how many lines contain|hoeveel regels bevatten|چند خط شامل) "([^"\n]{1,100})"(?: است| هستند)?', text, re.I)
        if match:
            text = f'find "{match[1]}"'
    if fmt in {"docx", "image", "text", "pdf"} and re.fullmatch(
            r"count (?:nonempty )?lines|how many lines|tel regels|hoeveel regels|تعداد خطوط|چند خط دارد", text, re.I):
        return dict(operation="dataset.row_count", data_format=fmt, sheet="document_text")
    if fmt in {"docx", "image", "text", "pdf"}:
        search = re.fullmatch(r'(?:find|search for|zoek|پیدا کن|جستجو کن) "([^"\n]{1,100})"', text, re.I)
        if search:
            return dict(operation="dataset.row_count", data_format=fmt, sheet="document_text",
                        predicates=[dict(column="text", op="contains", value_type="text", values=[search[1]])])
        if fmt != "pdf":
            raise ValueError("work_ask_count_lines_or_find_quoted_text")
    text = re.sub(r" (?:را حساب کن|را محاسبه کن|چقدر است|چقدر بود)$", "", text)
    persian_count = re.fullmatch(r'(?:برگه|شیت) "([^"]{1,100})" چند (?:سطر|ردیف) دارد', text)
    if persian_count:
        text = f'count rows در برگه "{persian_count[1]}"'
    selected = re.fullmatch(r'(.+?) (?:in (?:the )?(?:sheet|table)|op (?:het )?blad|in tabel|در (?:برگه|شیت|جدول)) "([^"]{1,100})"', text, re.I)
    if selected:
        text, sheet = selected.groups()
    else:
        sheet = None
    text = re.sub(r"^(?:what is the |what's the |wat is de |wat is het |calculate (?:the )?|bereken (?:de |het )?)", "", text, flags=re.I)
    dutch = re.fullmatch(r"(?:de |het )?((?:som|gemiddelde) van .+) berekenen", text, re.I)
    if dutch:
        text = dutch[1]
    hours_total = bool(re.fullmatch(
        r"(?:جمع|مجموع) (?:کل )?(?:ساعات|ساعت(?:‌ها| ها)?ی?)(?: ثبت[ ‌]?شده)?"
        r"|(?:در مجموع |کلاً )?چند ساعت (?:کار )?ثبت شده(?: است)?", text))
    text = re.sub(r"^(?:total (?:of |for )?|sum (?:of )?|totaal van |som van |جمع (?:ستون )?|مجموع (?:ستون )?)(?:(?:the )?column |kolom )?", "sum of ", text, flags=re.I)
    text = re.sub(r"^(?:average (?:of |for )?|gemiddelde van |میانگین (?:ستون )?)(?:(?:the )?column |kolom )?", "average of ", text, flags=re.I)
    if re.fullmatch(r"how many rows (?:are there|are in this file|does this file have)|hoeveel rijen (?:heeft dit bestand|staan er in dit bestand)|این (?:فایل|جدول) چند (?:سطر|ردیف) دارد", text, re.I):
        text = "count rows"
    text = re.sub(r" (?:را حساب کن|را محاسبه کن|چقدر است|چقدر بود)$", "", text)
    text = re.sub(r"^(?:جمع|مجموع ستون) ", "مجموع ", text)
    text = re.sub(r"^(?:how many rows|hoeveel rijen|تعداد ردیف‌ها|تعداد ردیف ها|چند ردیف دارد)$", "count rows", text, flags=re.I)
    text = re.sub(r"^(?:count distinct |aantal unieke |تعداد یکتای )(?!of |waarden in )", "count distinct of text ", text, flags=re.I)
    # Resolve a semantic measure only when the entire request is an unqualified
    # hours total. Keep explicit column names and all other constraints literal.
    typed = parse_file_query_text("sum of hours" if hours_total else text)
    if typed.get("data_format") == "json" and fmt != "json" or text.lower().endswith(" csv") and fmt != "delimited":
        raise ValueError("work_format_mismatch")
    delim = "\t" if filename.lower().endswith(".tsv") else ","
    if fmt == "delimited" and delim == ",":
        try:
            delim = csv.Sniffer().sniff(decode_delimited(raw)[:8192], delimiters=",;\t|").delimiter
        except csv.Error:
            pass
    if fmt in {"xls","xlsx"}:
        reader = spreadsheet_rows if fmt == "xlsx" else legacy_spreadsheet_rows
        options = [v[0] for v in reader(raw, None, list_sheets=True)]
    elif fmt in {"sqlite","sql"}:
        reader = sqlite_rows if fmt == "sqlite" else sql_rows
        options = [v[0] for v in reader(raw, None, list_tables=True)]
    else:
        options = [None]
    if sheet is not None:
        matches = [name for name in options if name and name.casefold() == sheet.casefold()]
        if len(matches) != 1:
            raise ValueError("work_unknown_sheet")
        options = matches
    if not 1 <= len(options) <= 32:
        raise ValueError("work_select_one_sheet")
    candidates = []
    observed_error = None
    for name in options:
        try:
            rows = iter(spreadsheet_rows(raw, name, header_only=True)) if fmt == "xlsx" else _table_rows(raw, delim, fmt, name, nullable_columns=None)
            header = [v.strip() for v in next(rows, [])]
        except ValueError as exc:
            observed_error = exc
            if len(options) == 1:
                raise
            continue
        if not header:
            continue
        candidate = dict(typed, data_format=fmt, delimiter=delim, sheet=name)
        for key in ("column","group_by"):
            if not candidate.get(key):
                continue
            names = ({"uren", "hours", "geboekte uren", "ساعت", "ساعات", "ساعت ثبت‌شده"}
                     if hours_total and key == "column" else {candidate[key].casefold()})
            matches = [v for v in header if v.casefold() in names]
            if len(matches) > 1:
                raise ValueError("work_duplicate_column")
            if not matches:
                break
            candidate[key] = matches[0]
        else:
            candidates.append(candidate)
    if len(candidates) != 1 or observed_error and len(options) > 1:
        raise ValueError("work_select_sheet_and_unique_column")
    if hours_total and sheet is None:
        from .work_intent import FileIntent, resolve_measure
        return resolve_measure(raw, fmt, filename, FileIntent(operation="sum", measure="hours"))
    from .work_intent import validate_literal_money
    validate_literal_money(raw, fmt, filename, candidates[0])
    return candidates[0]


def decode_delimited(raw: bytes) -> str:
    if len(raw) > MAX_FILE_BYTES or b"\0" in raw:
        raise ValueError("invalid delimited input")
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("unreadable delimited input")


def _table_rows(raw, delimiter, data_format, sheet=None, *, nullable_columns=(), exact_numeric_columns=()):
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("table input exceeds limit")
    if data_format == "xls":
        from app.files.content_extraction import legacy_spreadsheet_rows
        try:
            return iter(legacy_spreadsheet_rows(raw, sheet))
        except Exception as error:
            raise ValueError("unreadable legacy spreadsheet") from error
    if data_format in {"sqlite", "sql"}:
        from app.files.sql_data import sqlite_rows, sql_rows
        try:
            if data_format == "sqlite":
                return iter(sqlite_rows(raw, sheet, nullable_columns=nullable_columns,
                                        exact_numeric_columns=exact_numeric_columns))
            return iter(sql_rows(raw, sheet, nullable_columns=nullable_columns))
        except Exception as error:
            raise ValueError("invalid SQL table") from error
    if data_format in {"docx", "text", "image"} or data_format == "pdf" and sheet == "document_text":
        from app.files.content_extraction import local_work_text
        lines = local_work_text(raw, data_format).splitlines()
        return iter([["text"], *[[line] for line in lines if line.strip()]])
    if data_format == "pdf":
        from app.files.content_extraction import invoice_pdf_rows
        try:
            return iter(invoice_pdf_rows(raw, sheet))
        except Exception as error:
            raise ValueError("unreadable invoice PDF") from error
    if data_format == "xlsx":
        from app.files.content_extraction import spreadsheet_rows
        try:
            return iter(spreadsheet_rows(raw, sheet))
        except Exception as error:
            if re.fullmatch(r"xlsx_(?:name|cell)_errors_[0-9]+", str(error)):
                raise
            raise ValueError("invalid spreadsheet table") from error
    text = decode_delimited(raw)
    if data_format == "delimited":
        return csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    if data_format != "json":
        raise ValueError("unsupported data format")
    def unique_fields(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON field")
            result[key] = value
        return result
    def reject_constant(value):
        raise ValueError(f"unsupported JSON constant: {value}")

    data = json.loads(text, parse_float=str, parse_int=str, object_pairs_hook=unique_fields,
                      parse_constant=reject_constant)
    if not isinstance(data, list) or not data or len(data) > MAX_ROWS:
        raise ValueError("expected bounded JSON object array")
    if not isinstance(data[0], dict):
        raise ValueError("expected JSON objects")
    names = list(data[0])
    rows = [names]
    for row in data:
        if not isinstance(row, dict) or set(row) != set(names):
            raise ValueError("inconsistent JSON fields")
        if any(
            not isinstance(value, str) and not (value is None and (nullable_columns is None or name in nullable_columns))
            for name, value in row.items()
        ):
            raise ValueError("unsupported JSON cell")
        rows.append([row[name] for name in names])
    return iter(rows)


def validate_date_range(value):
    if value is None:
        return
    column, start, end = value
    if not column or len(column) > 100 or any(date.fromisoformat(s).isoformat() != s for s in (start, end)) or start > end:
        raise ValueError("invalid date range")


_ROW_WEIGHT="__simorgh_join_weight__"


def _join_measure_contract(join, joins, aggregate, aggregate_expression=None):
    if join is not None and joins:raise ValueError("choose join or joins")
    pins=list(joins or ()) if join is None else list(join) if isinstance(join,(list,tuple)) else [join]
    if any(not isinstance(pin,dict) for pin in pins):raise ValueError("invalid join specification")
    policies={pin.get("measure_policy") for pin in pins if isinstance(pin,dict) and pin.get("cardinality","many_to_one")=="many_to_many"}
    if None in policies or not policies.issubset({"repeat","allocate_equal","allocate_weighted"}):
        raise ValueError("explicit fanout measure policy required")
    allocated=bool(policies & {"allocate_equal","allocate_weighted"})
    expression_sums=aggregate=="expression" and all(function=="sum" for function,_ in compile_aggregate_expression(aggregate_expression)[1])
    if allocated and (aggregate!="sum" and not expression_sums or "repeat" in policies):
        raise ValueError("allocation requires sum and cannot mix repeated-pair measures")
    return allocated


def _expanded_join_rows(names,left,rn,right,li,ri,gi,join,group_by,readback,receipts,stage):
    """Explicit bounded pair semantics; never guess a financial allocation."""
    policy=join.get("measure_policy");cap=join.get("max_output_rows");fanout=join.get("max_matches_per_row")
    if (policy not in {"repeat","allocate_equal","allocate_weighted"} or type(cap) is not int
            or not 1<=cap<=MAX_ROWS or type(fanout) is not int or not 1<=fanout<=32):
        raise ValueError("explicit bounded fanout contract required")
    row_id=join.get("right_row_id");weight_column=join.get("weight_column")
    if not isinstance(row_id,str) or row_id not in rn:raise ValueError("reference relationship row ID required")
    rid=rn.index(row_id)
    if any(not row[rid].strip() for row in right):raise ValueError("empty relationship row ID")
    if (policy=="allocate_weighted" and (not isinstance(weight_column,str) or weight_column not in rn)
            or policy!="allocate_weighted" and weight_column is not None):
        raise ValueError("explicit weight column only for weighted allocation")
    allocated=policy!="repeat";wi=names.index(_ROW_WEIGHT) if _ROW_WEIGHT in names else None
    if not allocated and wi is not None:raise ValueError("cannot repeat allocated measures")
    if len(names)+1+int(allocated and wi is None)>MAX_COLUMNS:raise ValueError("join width exceeds limit")
    fractions=[];sums={}
    with localcontext() as context:
        context.prec=80
        for row in right:
            if policy=="allocate_weighted":
                text=row[rn.index(weight_column)].strip().translate(_DIGITS)
                if not _NUMBER.fullmatch(text):raise ValueError("invalid allocation weight")
                amount=Decimal(text) if readback else Fraction(text)
                if not 0<=amount<=1:raise ValueError("allocation weight outside0to1")
                key=json.dumps([row[j] for j in ri],ensure_ascii=False) if readback else tuple(row[j] for j in ri)
                sums[key]=sums.get(key,Decimal(0) if readback else Fraction())+amount
                fractions.append(Fraction(amount))
            else:fractions.append(None)
    if any(total!=1 for total in sums.values()):raise ValueError("allocation weights must sum exactly1 for every key")
    mode=join["kind"];label=join.get("unmatched_label")
    def admit(counts):
        total=sum(n if n else int(mode=="left") for n in counts.values())
        if max(counts.values(),default=0)>fanout or total>cap:
            raise ValueError("join expansion exceeds declared row budget")
        return total
    if not readback:
        mapping={};identities=set()
        for j,row in enumerate(right):
            if row[rid] in identities:raise ValueError("duplicate relationship row ID")
            identities.add(row[rid]);mapping.setdefault(tuple(row[k] for k in ri),[]).append(j)
        counts={i:len(mapping.get(tuple(row[k] for k in li),())) for i,row in enumerate(left)}
        expected=admit(counts)
        pairs=[]
        for i,row in enumerate(left):
            matches=mapping.get(tuple(row[k] for k in li),())
            if matches:pairs.extend((i,j,right[j][gi]) for j in matches)
            elif mode=="left":pairs.append((i,None,label))
    else:
        import sqlite3
        with sqlite3.connect(":memory:") as con:
            con.execute("CREATE TABLE lhs(i INTEGER PRIMARY KEY,k TEXT NOT NULL)")
            con.execute("CREATE TABLE rhs(j INTEGER PRIMARY KEY,rid TEXT UNIQUE NOT NULL,k TEXT NOT NULL,g TEXT NOT NULL)")
            con.executemany("INSERT INTO lhs VALUES (?,?)",[(i,json.dumps([row[k] for k in li],ensure_ascii=False)) for i,row in enumerate(left)])
            try:con.executemany("INSERT INTO rhs VALUES (?,?,?,?)",[(j,row[rid],json.dumps([row[k] for k in ri],ensure_ascii=False),row[gi]) for j,row in enumerate(right)])
            except sqlite3.IntegrityError as error:raise ValueError("duplicate relationship row ID") from error
            con.execute("PRAGMA query_only=ON")
            # Aggregate the reference FIRST: never enumerate a giant Cartesian
            # match just to count it. No user identifier/SQL is interpolated.
            counts=dict(con.execute("SELECT lhs.i,COALESCE(c.n,0) FROM lhs LEFT JOIN (SELECT k,COUNT(*) AS n FROM rhs GROUP BY k) c ON lhs.k=c.k ORDER BY lhs.i"))
            expected=admit(counts)
            sql=("SELECT lhs.i,rhs.j,rhs.g FROM lhs LEFT JOIN rhs ON lhs.k=rhs.k ORDER BY lhs.i,rhs.j LIMIT ?"
                if mode=="left" else "SELECT lhs.i,rhs.j,rhs.g FROM lhs INNER JOIN rhs ON lhs.k=rhs.k ORDER BY lhs.i,rhs.j LIMIT ?")
            pairs=[(i,j,group if j is not None else label) for i,j,group in con.execute(sql,(cap+1,))]
    if len(pairs)!=expected or len(pairs)>cap:raise ValueError("join expansion count mismatch")
    def parent_weight(row):
        if wi is None:return Fraction(1)
        text=row[wi]
        if not re.fullmatch(r"[0-9]{1,128}(?:/[0-9]{1,128})?",text):raise ValueError("invalid derived row weight")
        if not readback:return Fraction(text)
        a,_,b=text.partition("/")
        return Fraction(Decimal(a))/Fraction(Decimal(b or "1"))
    output=[];weights={};parents={}
    for i,j,group in pairs:
        row=list(left[i])
        if allocated:
            base=parent_weight(row);parents[i]=base
            factor=Fraction(1) if j is None else Fraction(1,counts[i]) if policy=="allocate_equal" else fractions[j]
            weight=base*factor;weights[i]=weights.get(i,Fraction())+weight
            if wi is None:row.extend((group,str(weight)))
            else:row[wi]=str(weight);row.append(group)
        else:row.append(group)
        output.append(row)
    if allocated and any(weights[i]!=parent for i,parent in parents.items()):
        raise ValueError("matched source weight conservation failed")
    receipt={"stage":stage,"cardinality":"many_to_many","measure_policy":policy,
        "measurement_stage":"joined_view_before_filter_and_group",
        "measure_basis":"allocated_source_amount" if allocated else "expanded_pairs_not_base_total",
        "input_rows":len(left),"output_rows":len(output),"matched_input_rows":sum(n>0 for n in counts.values()),
        "max_observed_matches":max(counts.values(),default=0),"max_matches_per_row":fanout,"max_output_rows":cap}
    if allocated:
        receipt.update(conservation_scope="all_inputs" if len(parents)==len(left) else "matched_inputs_only",
            input_weight=str(sum(parents.values(),Fraction())),output_weight=str(sum(weights.values(),Fraction())),conservation_verified=True)
    if receipts is not None:receipts.append(receipt)
    return iter([names+[group_by]+([_ROW_WEIGHT] if allocated and wi is None else []),*output])


def _join_table_rows(raw, peer_raw, join, *, group_by, delimiter, data_format, sheet, readback=False, left_rows=None, receipts=None, stage=1):
    """One many-to-one source join; oracle uses a separate fixed SQLite relation.

    SQL identifiers are fixed internal names. All source keys/values are bound
    parameters; no user SQL/expression/identifier enters executable SQL.
    """
    if isinstance(join,(list,tuple)):
        if (not 1<=len(join)<=4 or not isinstance(peer_raw,(list,tuple)) or len(peer_raw)!=len(join)
                or any(not isinstance(spec,dict) for spec in join)):
            raise ValueError("bounded ordered join sources required")
        aliases=[spec.get("output_column") for spec in join]
        if (any(not isinstance(alias,str) or not alias.strip() or len(alias)>100 for alias in aliases)
                or len(set(aliases))!=len(aliases)):
            raise ValueError("explicit unique joined output columns required")
        rows=None
        for position,(spec,source,alias) in enumerate(zip(join,peer_raw,aliases,strict=True),1):
            rows=_join_table_rows(raw,source,spec,group_by=alias,delimiter=delimiter,
                data_format=data_format,sheet=sheet,readback=readback,left_rows=rows,receipts=receipts,stage=position)
        return rows
    if not isinstance(join,dict) or peer_raw is None:
        raise ValueError("pinned join source required")
    mode=join.get("kind")
    cardinality=join.get("cardinality","many_to_one")
    if cardinality not in {"many_to_one","many_to_many"}:raise ValueError("unsupported join cardinality")
    if cardinality=="many_to_one" and any(join.get(k) is not None for k in ("measure_policy","right_row_id","weight_column","max_matches_per_row","max_output_rows")):
        raise ValueError("fanout fields require explicit many_to_many")
    def key_columns(selector):
        keys=(selector,) if isinstance(selector,str) else selector
        if (not isinstance(keys,(list,tuple)) or not 1<=len(keys)<=3
                or any(not isinstance(k,str) or not k.strip() or len(k)>100 for k in keys)
                or len(set(keys))!=len(keys)):
            raise ValueError("invalid composite join key")
        return tuple(keys)
    left_keys,right_keys=key_columns(join.get("left_on")),key_columns(join.get("right_on"))
    right_group=join.get("right_group")
    if (mode not in {"inner","left"} or len(left_keys)!=len(right_keys)
            or not isinstance(right_group,str) or not right_group.strip() or len(right_group)>100):
        raise ValueError("invalid join contract")
    if join.get("data_format","delimited") not in {"delimited","json","xls","xlsx","sqlite","sql"}:
        raise ValueError("unsupported join reference format")
    def bounded(data,fmt,sep,selected,provided=None):
        rows=provided if provided is not None else _table_rows(data,sep,fmt,selected)
        names=[v.strip() for v in next(rows,[])]
        if not names or len(names)>MAX_COLUMNS or len(set(names))!=len(names) or any(not v for v in names):
            raise ValueError("ambiguous join header")
        cells=[]
        for row in rows:
            if len(cells)>=MAX_ROWS or len(row)!=len(names) or any(not isinstance(v,str) for v in row):
                raise ValueError("invalid join table shape")
            cells.append(row)
        return names,cells
    names,left=bounded(raw,data_format,delimiter,sheet,left_rows)
    rn,right=bounded(peer_raw,join.get("data_format","delimited"),join.get("delimiter",","),join.get("sheet"))
    if (_ROW_WEIGHT in rn or left_rows is None and _ROW_WEIGHT in names or group_by==_ROW_WEIGHT):
        raise ValueError("reserved derived weight column")
    if (not set(left_keys).issubset(names) or not set(right_keys).issubset(rn) or right_group not in rn
            or group_by in names or len(names)>=MAX_COLUMNS):
        raise ValueError("unknown or ambiguous joined column")
    li,ri,gi=[names.index(k) for k in left_keys],[rn.index(k) for k in right_keys],rn.index(right_group)
    if any(any(not row[i].strip() for i in li) for row in left) or any(any(not row[i].strip() for i in ri) or not row[gi].strip() for row in right):
        raise ValueError("missing join key or group")
    label=join.get("unmatched_label")
    if mode=="left" and (not isinstance(label,str) or not label.strip() or len(label)>100
            or any(row[gi]==label for row in right)):
        raise ValueError("explicit noncolliding unmatched label required")
    if mode=="inner" and label is not None:raise ValueError("inner join has no unmatched label")
    if cardinality=="many_to_many":
        return _expanded_join_rows(names,left,rn,right,li,ri,gi,join,group_by,readback,receipts,stage)
    if not readback:
        mapping={}
        for row in right:
            key=tuple(row[i] for i in ri)
            if key in mapping:raise ValueError("duplicate reference key would multiply rows")
            mapping[key]=row[gi]
        output=[row+[mapping.get(tuple(row[i] for i in li),label)] for row in left
            if mode=="left" or tuple(row[i] for i in li) in mapping]
    else:
        import sqlite3
        with sqlite3.connect(":memory:") as con:
            con.execute("CREATE TABLE lhs(i INTEGER PRIMARY KEY,k TEXT NOT NULL)")
            con.execute("CREATE TABLE rhs(k TEXT PRIMARY KEY,g TEXT NOT NULL)")
            con.executemany("INSERT INTO lhs VALUES (?,?)",[(i,json.dumps([row[j] for j in li],ensure_ascii=False)) for i,row in enumerate(left)])
            try:con.executemany("INSERT INTO rhs VALUES (?,?)",[(json.dumps([row[j] for j in ri],ensure_ascii=False),row[gi]) for row in right])
            except sqlite3.IntegrityError as error:raise ValueError("duplicate reference key would multiply rows") from error
            con.execute("PRAGMA query_only=ON")
            sql=("SELECT lhs.i,rhs.g FROM lhs LEFT JOIN rhs ON lhs.k=rhs.k ORDER BY lhs.i"
                if mode=="left" else "SELECT lhs.i,rhs.g FROM lhs INNER JOIN rhs ON lhs.k=rhs.k ORDER BY lhs.i")
            output=[left[i]+[group if group is not None else label] for i,group in con.execute(sql)]
    return iter([names+[group_by],*output])


_MEMBERSHIP_OPS = {"in", "not_in"}
_COMPARISON_OPS = {"eq", "ne", "gt", "gte", "lt", "lte"}
_ORDERED_OPS = {"gt", "gte", "lt", "lte"}


def validate_predicates(predicates, *, where, data_format, join):
    """Admit a bounded conjunction with explicit comparison types."""
    if not isinstance(predicates, (tuple, list)) or len(predicates) > 8:
        raise ValueError("at most eight predicates are allowed")
    if predicates and where is not None:
        raise ValueError("choose legacy where or predicates")
    nullable_columns = set()
    for item in predicates:
        if not isinstance(item, dict) or set(item) != {"column", "op", "value_type", "values"}:
            raise ValueError("invalid predicate shape")
        column, op, kind, values = (item[key] for key in ("column", "op", "value_type", "values"))
        if not isinstance(column, str) or not column.strip() or len(column) > 100 or column == _ROW_WEIGHT:
            raise ValueError("invalid predicate column")
        if not isinstance(op, str) or (kind is not None and not isinstance(kind, str)):
            raise ValueError("invalid predicate operator or type")
        if not isinstance(values, (tuple, list)) or any(
            not isinstance(value, str) or len(value) > 100 for value in values
        ):
            raise ValueError("invalid predicate values")
        if op == "is_null":
            if kind is not None or values or data_format not in {"json", "sqlite", "sql"} or join:
                raise ValueError("is_null requires explicit source nulls without joins or operands")
            nullable_columns.add(column)
        elif op in _MEMBERSHIP_OPS:
            if kind not in {"text", "number"} or not 1 <= len(values) <= 16:
                raise ValueError("membership requires one to sixteen typed values")
        elif op in _COMPARISON_OPS or op == "contains":
            if (len(values) != 1 or kind not in {"text", "number"}
                    or op in _ORDERED_OPS and kind != "number"
                    or op == "contains" and (kind != "text" or not values[0])):
                raise ValueError("invalid comparison operands")
        else:
            raise ValueError("unsupported predicate")
    return nullable_columns


def _predicate_number(value, decimal_comma, number_type):
    literal = value.strip().translate(_DIGITS)
    if decimal_comma:
        literal = literal.replace(",", ".")
    if not _NUMBER.fullmatch(literal):
        raise ValueError("non-numeric predicate operand")
    return number_type(literal)


def _compile_predicates(predicates, columns, decimal_comma, number_type):
    result = []
    for item in predicates:
        column, op, kind, values = (item[key] for key in ("column", "op", "value_type", "values"))
        if column not in columns:
            raise ValueError("unknown predicate column")
        targets = tuple(_predicate_number(v, decimal_comma, number_type) for v in values) if kind == "number" else tuple(values)
        result.append((column, op, kind, targets))
    return result


def _predicate_matches(cell, op, kind, targets, decimal_comma, number_type):
    if op == "is_null":
        return cell is None
    if cell is None:
        return False
    if kind == "number":
        cell = _predicate_number(cell, decimal_comma, number_type)
    if op == "in":
        return cell in targets
    if op == "not_in":
        return cell not in targets
    target = targets[0]
    if op == "contains":
        return target in cell
    if op == "eq":
        return cell == target
    if op == "ne":
        return cell != target
    if op == "gt":
        return cell > target
    if op == "gte":
        return cell >= target
    if op == "lt":
        return cell < target
    return cell <= target


_READBACK_COMPARISONS = {
    "eq": operator.eq, "ne": operator.ne, "gt": operator.gt,
    "gte": operator.ge, "lt": operator.lt, "lte": operator.le,
}


def _readback_predicate_matches(cell, op, kind, targets, decimal_comma):
    if cell is None or op == "is_null":
        return cell is None and op == "is_null"
    if kind == "number":
        cell = _predicate_number(cell, decimal_comma, Decimal)
    if op == "contains":
        return cell.find(targets[0]) >= 0
    if op in _MEMBERSHIP_OPS:
        matched = any(operator.eq(target, cell) for target in targets)
        return matched == (op == "in")
    return _READBACK_COMPARISONS[op](cell, targets[0])


def validate_scalar_contract(*, operation, aggregate, column, value_type, delimiter,
                             decimal_comma, data_format, sheet, predicates):
    if data_format in {"sqlite", "sql", "xlsx", "xls"}:
        if not isinstance(sheet, str) or not sheet or len(sheet) > 100 or sheet != sheet.strip():
            raise ValueError("scalar SQL reads require an explicit table name")
    elif data_format in {"pdf","docx","image","text"} and sheet == "document_text":
        if operation != "dataset.row_count":
            raise ValueError("require explicit document line count")
    elif data_format not in {"delimited", "json", "pdf"} or sheet is not None:
        raise ValueError("scalar reads require rectangular CSV, JSON, or one explicit SQL table")
    if delimiter not in (",", ";", "\t", "|") or decimal_comma and delimiter == ",":
        raise ValueError("invalid scalar delimiter")
    if operation == "dataset.row_count":
        if any(value is not None for value in (aggregate, column, value_type)):
            raise ValueError("row_count counts rows without an aggregate or measure")
    elif operation == "dataset.scalar":
        if aggregate not in {"sum", "avg", "min", "max", "count_distinct", "stddev"}:
            raise ValueError("unsupported scalar aggregate")
        if (not isinstance(column, str) or not column.strip() or len(column) > 100
                or column == _ROW_WEIGHT or value_type not in {"text", "number"}
                or aggregate in {"sum", "avg", "stddev"} and value_type != "number"):
            raise ValueError("scalar aggregate requires an explicit compatible measure")
    else:
        raise ValueError("unsupported scalar operation")
    validate_predicates(predicates, where=None, data_format=data_format, join=None)


def _scalar_table(raw, *, delimiter, data_format, sheet, column, value_type, predicates):
    # Carry explicit source NULL through this measure. Keep empty strings as
    # text and preserve rectangular schema checks.
    exact_numeric_columns = {item["column"] for item in predicates if item["value_type"] == "number"}
    if value_type == "number":
        exact_numeric_columns.add(column)
    rows = _table_rows(raw, delimiter, data_format, sheet, nullable_columns=None,
                       exact_numeric_columns=exact_numeric_columns)
    names = [name.strip() for name in next(rows, [])]
    if data_format in {"xlsx", "xls"}:
        used = {item["column"] for item in predicates} | {column}
        duplicates = {name for name in names if names.count(name) > 1}
        if used & duplicates:
            raise ValueError("xlsx_ambiguous_column")
        # Unused duplicate headings cannot be selected by a measure or filter.
        names = [object() if name and name in duplicates and name != _ROW_WEIGHT else name for name in names]
    if (not names or not all(names) or len(names) != len(set(names)) or len(names) > MAX_COLUMNS
            or column is not None and column not in names or _ROW_WEIGHT in names):
        raise ValueError("unknown or ambiguous scalar column")
    return names, rows


def _render_sample_stddev(variance: Fraction) -> tuple[str, str]:
    numerator_root = isqrt(variance.numerator)
    denominator_root = isqrt(variance.denominator)
    if (numerator_root**2 == variance.numerator and denominator_root**2 == variance.denominator):
        return str(Fraction(numerator_root, denominator_root)), "exact"
    # Round sqrt(variance) to 16 fractional decimal places. Compare squares
    # using integers to avoid Decimal context or double rounding near a tie.
    scale = 10**16
    scaled_numerator = variance.numerator * scale**2
    floor = isqrt(scaled_numerator // variance.denominator)
    if 4 * scaled_numerator >= (2 * floor + 1)**2 * variance.denominator:
        floor += 1
    whole, fraction = divmod(floor, scale)
    return f"{whole}.{fraction:016d}", "approximate_16dp_half_up"


def _scalar_observation(operation, aggregate, column, value_type, scanned, present, value):
    row = {
        "operation": operation,
        "aggregate": "row_count" if aggregate is None else aggregate,
        "rows_scanned": scanned,
        "non_null_rows": present,
        "value": str(value) if isinstance(value, Fraction) else value,
    }
    if column is not None:
        row.update(column=column, value_type=value_type)
    if aggregate == "stddev":
        row["statistic"] = "sample_standard_deviation_n_minus_1"
        if value is None:
            row["value_basis"] = "insufficient_non_null_rows"
        else:
            row["value"], row["value_basis"] = _render_sample_stddev(value)
            row["sample_variance_exact"] = str(value)
    return {"rows": [row], "missing_fields": ["value"] if value is None else []}


def _scalar_number(cell, query, number_type):
    if query["data_format"] not in {"xlsx","xls"}:
        return _predicate_number(cell, query["decimal_comma"], number_type)
    if not re.fullmatch(r"[+-]?[0-9]{1,16}(?:\.[0-9]{1,30})?(?:[eE][+-]?[0-9]{1,2})?", cell):
        raise ValueError("xlsx_invalid_number")
    parsed = Decimal(cell)
    if parsed.adjusted() >= 16 or parsed.as_tuple().exponent < -30:
        raise ValueError("xlsx_precision_limit")
    return number_type(cell)


def compare_excel_totals(raw, other, params, pin, *, readback):
    """Many detail lines per key against one summary row. No tolerance or rounding."""
    def totals(data, sheet, key, column, unique):
        names, rows = _scalar_table(data, delimiter=",", data_format="xlsx", sheet=sheet,
                                    column=column, value_type="number", predicates=())
        if names.count(key) != 1:
            raise ValueError("xlsx_ambiguous_column")
        ki, vi = names.index(key), names.index(column)
        amounts = {}
        count = 0
        for count, cells in enumerate(rows, 1):
            if count > MAX_ROWS or len(cells) != len(names):
                raise ValueError("invalid scalar table shape")
            k = cells[ki]
            if not k or k != k.strip() or unique and k in amounts:
                raise ValueError("ambiguous reconciliation key")
            if readback:
                amounts.setdefault(k, []).append(_scalar_number(cells[vi], params, Decimal))
            else:
                amounts[k] = amounts.get(k, Fraction()) + _scalar_number(cells[vi], params, Fraction)
        if not count:
            raise ValueError("empty reconciliation input")
        if readback:
            amounts = {k: Fraction(sum(reversed(values), Decimal(0))) for k, values in amounts.items()}
        return amounts, count

    with localcontext() as ctx:
        ctx.prec = 120
        left, scanned = totals(raw, params["sheet"], pin.key, params["column"], False)
        right, _ = totals(other, pin.peer_sheet, pin.peer_key, pin.peer_column, True)
    total, peer_total = sum(left.values()), sum(right.values())
    common = left.keys() & right.keys()
    differences = [abs(left[k] - right[k]) for k in common]
    result = _scalar_observation("dataset.scalar", "sum", params["column"], "number", scanned, scanned, total)
    result["rows"][0].update(peer_total=str(peer_total), difference=str(total - peer_total),
        matched_keys=len(common), left_only=len(left.keys() - common), right_only=len(right.keys() - common),
        unequal_keys=sum(bool(d) for d in differences), max_abs_delta=str(max(differences)) if differences else None)
    return result


def table_scalar(raw, **query):
    """Primary scan with exact rational arithmetic for numeric measures."""
    validate_scalar_contract(**query)
    operation, aggregate, column, kind, decimal_comma, predicates = (
        query[key] for key in ("operation", "aggregate", "column", "value_type", "decimal_comma", "predicates")
    )
    names, rows = _scalar_table(
        raw, delimiter=query["delimiter"], data_format=query["data_format"],
        sheet=query["sheet"], column=column, value_type=kind, predicates=predicates,
    )
    compiled = [
        (names.index(name), op, typ, values) for name, op, typ, values in
        _compile_predicates(predicates, names, decimal_comma, Fraction)
    ]
    scanned = present = 0
    values = []
    index = names.index(column) if column is not None else None
    for physical_row, cells in enumerate(rows, 1):
        if physical_row > MAX_ROWS or len(cells) != len(names):
            raise ValueError("invalid scalar table shape")
        if not all(
            _predicate_matches(cells[idx], op, typ, targets, decimal_comma, Fraction)
            for idx, op, typ, targets in compiled
        ):
            continue
        scanned += 1
        if index is None:
            continue
        cell = cells[index]
        if cell is not None:
            present += 1
            values.append(_scalar_number(cell, query, Fraction) if kind == "number" else cell)
    if aggregate is None:
        result = present = scanned
    elif aggregate == "count_distinct":
        result = len(set(values))
    elif aggregate == "stddev":
        if present < 2:
            result = None
        else:
            total = sum(values, Fraction())
            total_squares = sum((value**2 for value in values), Fraction())
            result = (present * total_squares - total**2) / (present * (present - 1))
    elif not values:
        result = None
    elif aggregate == "sum":
        result = sum(values, Fraction())
    elif aggregate == "avg":
        result = sum(values, Fraction()) / present
    else:
        result = (min if aggregate == "min" else max)(values)
    return _scalar_observation(operation, aggregate, column, kind, scanned, present, result)


def readback_table_scalar(raw, **query):
    """Separate scan with Decimal comparisons and exact Decimal sum readback."""
    validate_scalar_contract(**query)
    operation, aggregate, column, kind, decimal_comma, predicates = (
        query[key] for key in ("operation", "aggregate", "column", "value_type", "decimal_comma", "predicates")
    )
    names, rows = _scalar_table(
        raw, delimiter=query["delimiter"], data_format=query["data_format"],
        sheet=query["sheet"], column=column, value_type=kind, predicates=predicates,
    )
    compiled = _compile_predicates(predicates, names, decimal_comma, Decimal)
    scanned = present = 0
    total = Decimal(0)
    origin = None
    shifted_total = shifted_squares = Decimal(0)
    distinct = set()
    extreme = None
    with localcontext() as context:
        # At most 50,000 rows, 16 integral digits and 16 fractional digits.
        # A sum needs at most 37 digits at this common scale. Never divide in
        # Decimal: e.g. one third is represented as a rational in the result.
        # For variance, centered differences fit 33 digits, squared sums
        # fit 71 and the difference of the two cross products fits 76.
        # XLSX permits 30 fractional places. Allow for both variance products.
        context.prec = 120 if query["data_format"] in {"xlsx","xls"} else 80
        for physical_row, cells in enumerate(rows, 1):
            if physical_row > MAX_ROWS or len(cells) != len(names):
                raise ValueError("invalid scalar table shape")
            row = dict(zip(names, cells, strict=True))
            if any(
                not _readback_predicate_matches(row[name], op, typ, targets, decimal_comma)
                for name, op, typ, targets in compiled
            ):
                continue
            scanned += 1
            if column is None or row[column] is None:
                continue
            cell = row[column]
            value = _scalar_number(cell, query, Decimal) if kind == "number" else cell
            present += 1
            if aggregate in {"sum", "avg"}:
                total += value
            elif aggregate == "stddev":
                if origin is None:
                    origin = value
                shifted = value - origin
                shifted_total += shifted
                shifted_squares += shifted * shifted
            elif aggregate == "count_distinct":
                distinct.add(value)
            elif extreme is None or (value < extreme if aggregate == "min" else value > extreme):
                extreme = value
    if aggregate is None:
        result = present = scanned
    elif aggregate == "count_distinct":
        result = len(distinct)
    elif aggregate == "sum":
        result = Fraction(*total.as_integer_ratio()) if present else None
    elif aggregate == "avg":
        numer, denom = total.as_integer_ratio()
        result = Fraction(numer, denom * present) if present else None
    elif aggregate == "stddev":
        if present < 2:
            result = None
        else:
            with localcontext() as context:
                context.prec = 120 if query["data_format"] in {"xlsx","xls"} else 80
                variance_numerator = shifted_squares * present - shifted_total**2
            numerator, denominator = variance_numerator.as_integer_ratio()
            result = Fraction(numerator, denominator * present * (present - 1))
    elif kind == "number" and extreme is not None:
        result = Fraction(*extreme.as_integer_ratio())
    else:
        result = extreme
    return _scalar_observation(operation, aggregate, column, kind, scanned, present, result)


def _numeric_rows(raw, column, *, delimiter, decimal_comma, group_by=None, where=None, data_format="delimited", sheet=None, date_range=None, where_op="eq", grain=None, distinct_type=None, join=None, peer_raw=None, joins=(), peer_raws=None, join_receipts=None, row_expression=None, aggregate_expression=None, predicates=()):
    if joins:
        if join is not None or peer_raw is not None:raise ValueError("ambiguous join contracts")
        join,peer_raw=joins,peer_raws
    elif peer_raws is not None:raise ValueError("unexpected join sources")
    validate_date_range(date_range)
    if grain not in {None,"month","year"} or distinct_type not in {None,"text","number"}:
        raise ValueError("unsupported grain or distinct type")
    if join is None and peer_raw is not None:raise ValueError("unexpected join source")
    if where_op not in {"eq","ne","gt","gte","lt","lte"} or where is None and where_op!="eq":
        raise ValueError("unsupported or missing predicate")
    threshold=None
    if where is not None and where_op not in {"eq","ne"}:
        text=where[1].strip().translate(_DIGITS)
        if decimal_comma:text=text.replace(",",".")
        if not _NUMBER.fullmatch(text):raise ValueError("non-numeric filter threshold")
        threshold=Fraction(text)
    if delimiter not in (",", ";", "\t", "|"):
        raise ValueError("unsupported delimiter")
    if decimal_comma and delimiter == ",":
        raise ValueError("decimal comma requires a distinct field delimiter")
    nullable = validate_predicates(predicates, where=where, data_format=data_format, join=join)
    rows = (_join_table_rows(raw,peer_raw,join,group_by=group_by,delimiter=delimiter,data_format=data_format,sheet=sheet,receipts=join_receipts)
        if join is not None else _table_rows(raw, delimiter, data_format, sheet, nullable_columns=nullable))
    header = [cell.strip() for cell in next(rows, [])]
    if not header or len(header) > MAX_COLUMNS or len(set(header)) != len(header) or row_expression is None and aggregate_expression is None and column not in header:
        raise ValueError("unknown or ambiguous column")
    program=None;leaves=None
    if row_expression is not None or aggregate_expression is not None:
        if column is not None or distinct_type=="text":raise ValueError("choose numeric row expression or source column")
        allowed=set(header)
        if _ROW_WEIGHT in header:
            base=_table_rows(raw,delimiter,data_format,sheet)
            allowed={value.strip() for value in next(base,[])}
        if aggregate_expression is not None:_,leaves,_=compile_aggregate_expression(aggregate_expression,allowed)
        else:program,_=compile_row_expression(row_expression,allowed)
    if (group_by is not None and group_by not in header or where is not None and where[0] not in header
            or date_range is not None and date_range[0] not in header):
        raise ValueError("unknown query column")
    predicate_indices = [
        (header.index(name), op, kind, targets) for name, op, kind, targets in
        _compile_predicates(predicates, header, decimal_comma, Fraction)
    ]
    weight_index=header.index(_ROW_WEIGHT) if join is not None and _ROW_WEIGHT in header else None
    index = header.index(column) if column is not None else None
    group_index = header.index(group_by) if group_by is not None else None
    filter_index = header.index(where[0]) if where is not None else None
    date_index = header.index(date_range[0]) if date_range else None
    for count, row in enumerate(rows, start=1):
        if count > MAX_ROWS or len(row) != len(header):
            raise ValueError("invalid table shape")
        if not all(
            _predicate_matches(row[index], op, kind, targets, decimal_comma, Fraction)
            for index, op, kind, targets in predicate_indices
        ):
            continue
        if date_range:
            day = row[date_index]
            if day is None:
                raise ValueError("grouped date cannot be null")
            if date.fromisoformat(day).isoformat() != day:
                raise ValueError("date cell requires ISO calendar date")
            if not date_range[1] <= day <= date_range[2]:
                continue
        if filter_index is not None:
            if where_op in {"eq","ne"}:
                match=row[filter_index]==where[1]
                if (not match if where_op=="eq" else match):continue
            else:
                literal=row[filter_index].strip().translate(_DIGITS)
                if decimal_comma:literal=literal.replace(",",".")
                if not _NUMBER.fullmatch(literal):raise ValueError("non-numeric filter cell")
                candidate=Fraction(literal)
                if not {"gt":candidate>threshold,"gte":candidate>=threshold,
                        "lt":candidate<threshold,"lte":candidate<=threshold}[where_op]:continue
        group=row[group_index] if group_index is not None else None
        if group_index is not None and group is None:
            raise ValueError("group key cannot be null")
        if grain:
            day=date.fromisoformat(group)
            if day.isoformat()!=group:raise ValueError("group date requires ISO calendar date")
            group=f"{day.year:04d}-{day.month:02d}" if grain=="month" else f"{day.year:04d}"
        if leaves is not None:
            source_row=dict(zip(header,row,strict=True))
            weight=Fraction(row[weight_index]) if weight_index is not None else Fraction(1)
            yield group,tuple(_bounded_expression_fraction(evaluate_row_expression(leaf,source_row,decimal_comma=decimal_comma)*weight) for _,leaf in leaves)
        elif program is not None:
            measured=evaluate_row_expression(program,dict(zip(header,row,strict=True)),decimal_comma=decimal_comma)
            weight=Fraction(row[weight_index]) if weight_index is not None else Fraction(1)
            yield group,_bounded_expression_fraction(measured*weight)
        elif row[index] is None:
            raise ValueError("grouped measure cannot be null")
        elif distinct_type=="text":
            if not row[index].strip():raise ValueError("empty distinct cell requires explicit null policy")
            yield group,row[index]
        else:
            value = row[index].strip().translate(_DIGITS)
            if decimal_comma:value = value.replace(",", ".")
            if not _NUMBER.fullmatch(value):raise ValueError("non-numeric cell")
            weight=Fraction(row[weight_index]) if weight_index is not None else Fraction(1)
            yield group,Fraction(value)*weight


def sum_numeric_column(raw: bytes, column: str, *, delimiter: str, decimal_comma: bool = False) -> Fraction:
    """Sum a named column exactly; refuse partial or ambiguous tables."""
    return sum((value for _, value in _numeric_rows(
        raw, column, delimiter=delimiter, decimal_comma=decimal_comma,
    )), Fraction())


def top_numeric_groups(
    raw: bytes, column: str | None, *, group_by: str, top_n: int,
    delimiter: str, decimal_comma: bool = False, where: tuple[str, str] | None = None,
    data_format: str = "delimited",
    sheet: str | None = None,
    date_range: tuple[str, str, str] | None = None,
    aggregate: str = "sum",
    where_op: str = "eq",
    grain: str | None = None, distinct_type: str = "text", join: dict | None = None, peer_raw: bytes | None = None,
    joins: tuple | list = (), peer_raws: list[bytes] | None = None,
    join_receipts: list[dict] | None = None,
    row_expression: dict | None = None,
    aggregate_expression: dict | None = None,
    predicates: tuple | list = (),
) -> list[tuple[str, Fraction]]:
    """R4 grouped aggregates, exact values and descending rank with stable ties."""
    if (column==_ROW_WEIGHT or group_by==_ROW_WEIGHT or where is not None and where[0]==_ROW_WEIGHT
            or date_range is not None and date_range[0]==_ROW_WEIGHT):
        raise ValueError("reserved derived weight column")
    _join_measure_contract(join,joins,aggregate,aggregate_expression)
    if type(top_n) is not int or not 1 <= top_n <= 100:
        raise ValueError("invalid top_n")
    if aggregate not in {"sum", "avg", "min", "max", "count", "count_distinct", "expression"}:
        raise ValueError("unsupported aggregate")
    if distinct_type not in {"text","number"}:raise ValueError("unsupported distinct type")
    if (aggregate=="expression")!=(aggregate_expression is not None):raise ValueError("aggregate expression mode required")
    scalar_program=leaves=None
    if aggregate_expression is not None:
        if column is not None or row_expression is not None:raise ValueError("choose exactly one source measure")
        scalar_program,leaves,_=compile_aggregate_expression(aggregate_expression)
    if row_expression is not None and (column is not None or aggregate=="count_distinct" and distinct_type!="number"):
        raise ValueError("numeric expression requires no column and numeric distinct semantics")
    distinct_values={}
    totals: dict[str, Fraction] = {}
    counts: dict[str, int] = {}
    for group, value in _numeric_rows(
        raw, column, delimiter=delimiter, decimal_comma=decimal_comma,
        group_by=group_by, where=where,
        data_format=data_format,
        sheet=sheet, date_range=date_range, where_op=where_op,grain=grain,
        distinct_type=distinct_type if aggregate=="count_distinct" else None,join=join,peer_raw=peer_raw,joins=joins,peer_raws=peer_raws,join_receipts=join_receipts,row_expression=row_expression,aggregate_expression=aggregate_expression,predicates=predicates,
    ):
        counts[group] = counts.get(group, 0) + 1
        if leaves is not None:
            previous=totals.setdefault(group,[None]*len(leaves))
            for index,((function,_),measured) in enumerate(zip(leaves,value,strict=True)):
                if function=="count":result=Fraction(counts[group])
                elif function=="min":result=measured if previous[index] is None else min(previous[index],measured)
                elif function=="max":result=measured if previous[index] is None else max(previous[index],measured)
                else:result=(previous[index] or Fraction())+measured
                previous[index]=_bounded_expression_fraction(result)
            continue
        if aggregate=="count_distinct":
            distinct_values.setdefault(group,set()).add(value)
            totals[group]=Fraction(len(distinct_values[group]))
        elif aggregate == "min":
            totals[group] = min(totals.get(group, value), value)
        elif aggregate == "max":
            totals[group] = max(totals.get(group, value), value)
        elif aggregate == "count":
            totals[group] = Fraction(counts[group])
        else:
            totals[group] = totals.get(group, Fraction()) + value
        if row_expression is not None:_bounded_expression_fraction(totals[group])
    if not totals and aggregate != "sum":
        raise ValueError("no numeric rows match aggregate")
    if aggregate == "avg":
        totals = {group: total / counts[group] for group, total in totals.items()}
    if leaves is not None:
        totals={group:evaluate_row_expression(scalar_program,{},aggregates=[
            _bounded_expression_fraction(value/counts[group]) if leaves[index][0]=="avg" else value
            for index,value in enumerate(values)]) for group,values in totals.items()}
    if row_expression is not None:
        for value in totals.values():_bounded_expression_fraction(value)
    return sorted(totals.items(), key=lambda item: (-item[1], item[0]))[:top_n]


def readback_numeric_groups(raw: bytes, column: str | None, *, group_by: str, top_n: int,
                            delimiter: str, decimal_comma: bool = False,
                            where: tuple[str, str] | None = None,
                            data_format: str = "delimited", sheet: str | None = None,
                            date_range: tuple[str, str, str] | None = None,
                            aggregate: str = "sum", where_op: str = "eq", grain: str | None = None,
                            distinct_type: str = "text", join: dict | None = None, peer_raw: bytes | None = None,
                            joins: tuple | list = (), peer_raws: list[bytes] | None = None,
                            join_receipts: list[dict] | None = None, row_expression: dict | None = None,
                            aggregate_expression: dict | None = None,
                            predicates: tuple | list = ()) -> list[tuple[str, Fraction]]:
    """Recompute groups with Decimal and a separate row traversal."""
    if (column==_ROW_WEIGHT or group_by==_ROW_WEIGHT or where is not None and where[0]==_ROW_WEIGHT
            or date_range is not None and date_range[0]==_ROW_WEIGHT):
        raise ValueError("reserved derived weight column")
    _join_measure_contract(join,joins,aggregate,aggregate_expression)
    if joins:
        if join is not None or peer_raw is not None:raise ValueError("ambiguous join contracts")
        join,peer_raw=joins,peer_raws
    elif peer_raws is not None:raise ValueError("unexpected join sources")
    if type(top_n) is not int or not 1 <= top_n <= 100:
        raise ValueError("invalid top_n")
    if aggregate not in {"sum", "avg", "min", "max", "count", "count_distinct", "expression"}:
        raise ValueError("unsupported aggregate")
    if (aggregate=="expression")!=(aggregate_expression is not None):raise ValueError("aggregate expression mode required")
    if aggregate_expression is not None and (column is not None or row_expression is not None):
        raise ValueError("choose exactly one source measure")
    if grain not in {None,"month","year"} or distinct_type not in {"text","number"}:
        raise ValueError("unsupported grain or distinct type")
    if join is None and peer_raw is not None:raise ValueError("unexpected join source")
    validate_date_range(date_range)
    if where_op not in {"eq","ne","gt","gte","lt","lte"} or where is None and where_op!="eq":
        raise ValueError("unsupported or missing predicate")
    threshold=None
    if where is not None and where_op not in {"eq","ne"}:
        literal=where[1].strip().translate(_DIGITS)
        if decimal_comma:literal=literal.replace(",",".")
        if not _NUMBER.fullmatch(literal):raise ValueError("non-numeric filter threshold")
        threshold=Decimal(literal)
    if delimiter not in (",", ";", "\t", "|") or decimal_comma and delimiter == ",":
        raise ValueError("unsupported delimiter")
    nullable = validate_predicates(predicates, where=where, data_format=data_format, join=join)
    reader = (_join_table_rows(raw,peer_raw,join,group_by=group_by,delimiter=delimiter,data_format=data_format,sheet=sheet,readback=True,receipts=join_receipts)
        if join is not None else _table_rows(raw, delimiter, data_format, sheet, nullable_columns=nullable))
    names = [name.strip() for name in next(reader, [])]
    program=None;scalar_program=None;leaves=None
    if row_expression is not None or aggregate_expression is not None:
        if column is not None or aggregate=="count_distinct" and distinct_type!="number":raise ValueError("numeric row expression contract required")
        allowed=set(names)
        if _ROW_WEIGHT in names:
            base=_table_rows(raw,delimiter,data_format,sheet)
            allowed={value.strip() for value in next(base,[])}
        if aggregate_expression is not None:scalar_program,leaves,expression_columns=compile_aggregate_expression(aggregate_expression,allowed)
        else:program,expression_columns=compile_row_expression(row_expression,allowed)
    else:expression_columns={column}
    required = expression_columns | {group_by} | ({where[0]} if where else set()) | ({date_range[0]} if date_range else set())
    if not required.issubset(names) or len(names) != len(set(names)) or len(names) > MAX_COLUMNS:
        raise ValueError("unknown or ambiguous column")
    readback_predicates = _compile_predicates(predicates, names, decimal_comma, Decimal)
    weighted=join is not None and _ROW_WEIGHT in names
    rational_totals={}
    aggregate_values={}
    distinct_values={}
    totals: dict[str, Decimal] = {}
    counts: dict[str, int] = {}
    with localcontext() as context:
        context.prec = 80
        for count, cells in enumerate(reader, 1):
            if count > MAX_ROWS or len(cells) != len(names):
                raise ValueError("invalid table shape")
            row = dict(zip(names, cells, strict=True))
            if any(
                not _readback_predicate_matches(row[name], op, kind, targets, decimal_comma)
                for name, op, kind, targets in readback_predicates
            ):
                continue
            if date_range:
                if row[date_range[0]] is None:
                    raise ValueError("grouped date cannot be null")
                day = date.fromisoformat(row[date_range[0]])
                if day.isoformat() != row[date_range[0]]:
                    raise ValueError("date cell requires ISO calendar date")
                if not date.fromisoformat(date_range[1]).toordinal() <= day.toordinal() <= date.fromisoformat(date_range[2]).toordinal():
                    continue
            if where:
                if where_op=="eq" and row[where[0]]!=where[1]:continue
                if where_op=="ne" and row[where[0]]==where[1]:continue
                if where_op not in {"eq","ne"}:
                    cell=row[where[0]].strip().translate(_DIGITS)
                    if decimal_comma:cell=cell.replace(",",".")
                    if not _NUMBER.fullmatch(cell):raise ValueError("non-numeric filter cell")
                    number_value=Decimal(cell)
                    if where_op=="gt" and number_value<=threshold:continue
                    if where_op=="gte" and number_value<threshold:continue
                    if where_op=="lt" and number_value>=threshold:continue
                    if where_op=="lte" and number_value>threshold:continue
            group = row[group_by]
            if group is None:
                raise ValueError("group key cannot be null")
            if column is not None and row[column] is None:
                raise ValueError("grouped measure cannot be null")
            if grain:
                parsed=date.fromisoformat(group)
                if parsed.isoformat()!=group:raise ValueError("group date requires ISO calendar date")
                group=group[:7] if grain=="month" else group[:4]
            if leaves is not None:
                counts[group]=counts.get(group,0)+1
                accumulated=aggregate_values.setdefault(group,[None]*len(leaves))
                weight=(1,1)
                if weighted:
                    numerator,_,denominator=row[_ROW_WEIGHT].partition("/")
                    weight=_readback_pair("div",Decimal(numerator).as_integer_ratio(),Decimal(denominator or "1").as_integer_ratio())
                for index,(function,leaf) in enumerate(leaves):
                    measured=readback_row_expression(leaf,row,decimal_comma=decimal_comma).as_integer_ratio()
                    measured=_readback_pair("mul",measured,weight)
                    previous=accumulated[index]
                    if function=="count":result=(counts[group],1)
                    elif function in {"min","max"}:
                        choose=previous is None or (measured[0]*previous[1]<previous[0]*measured[1] if function=="min" else measured[0]*previous[1]>previous[0]*measured[1])
                        result=measured if choose else previous
                    else:result=_readback_pair("add",previous or (0,1),measured)
                    accumulated[index]=result
                totals[group]=Decimal(0)
                continue
            if aggregate=="count_distinct" and distinct_type=="text":
                if not row[column].strip():raise ValueError("empty distinct cell requires explicit null policy")
                distinct_values.setdefault(group,[]).append(row[column])
                totals[group]=Decimal(0)
                continue
            if program is not None:
                measured=readback_row_expression(program,row,decimal_comma=decimal_comma)
            else:
                number = row[column].strip().translate(_DIGITS)
                if decimal_comma:
                    number = number.replace(",", ".")
                if not _NUMBER.fullmatch(number):
                    raise ValueError("non-numeric cell")
                measured = Decimal(number)
            counts[group] = counts.get(group, 0) + 1
            if weighted:
                numerator,_,denominator=row[_ROW_WEIGHT].partition("/")
                weight=Fraction(Decimal(numerator))/Fraction(Decimal(denominator or "1"))
                rational_totals[group]=rational_totals.get(group,Fraction())+Fraction(measured)*weight
                if program is not None:_bounded_expression_fraction(rational_totals[group])
                totals[group]=Decimal(0)
                continue
            if aggregate=="count_distinct":
                distinct_values.setdefault(group,[]).append(measured)
                totals[group]=Decimal(0)
            elif aggregate in {"min", "max"}:
                choose = min if aggregate == "min" else max
                totals[group] = choose(totals.get(group, measured), measured)
            elif aggregate == "count":
                totals[group] = Decimal(counts[group])
            else:
                totals[group] = totals.get(group, Fraction() if program is not None else Decimal(0)) + measured
            if program is not None:_bounded_expression_fraction(Fraction(totals[group]))
    if not totals and aggregate != "sum":
        raise ValueError("no numeric rows match aggregate")
    # Decimal sums/counts come from this separate traversal. Divide exactly
    # only after traversal: a repeating average must not become a float or a
    # rounded decimal masquerading as an exact independently checked value.
    if aggregate=="count_distinct":
        from itertools import groupby
        for group,values in distinct_values.items():totals[group]=Decimal(sum(1 for _ in groupby(sorted(values))))
    exact = {group: Fraction(total) / (counts[group] if aggregate == "avg" else 1)
             for group, total in totals.items()}
    if weighted:exact=rational_totals
    if leaves is not None:
        exact={}
        for group,values in aggregate_values.items():
            scalars=[_readback_pair("div",value,(counts[group],1)) if leaves[index][0]=="avg" else value
                     for index,value in enumerate(values)]
            exact[group]=readback_row_expression(scalar_program,{},aggregates=scalars)
    if program is not None:
        for value in exact.values():_bounded_expression_fraction(value)
    ranked = sorted(exact, key=lambda group: (-exact[group], group))[:top_n]
    return [(group, exact[group]) for group in ranked]



def allocation_policy_rows(raw, *, organization_id, workspace_id, data_format="delimited",delimiter=",",sheet=None):
    """Strict manager-registered policy data, not a policy/authority registry."""
    fields={"policy_id","organization_id","workspace_id","effective_from","effective_through","join_kind",
        "measure_policy","right_row_id","weight_column","max_matches_per_row","max_output_rows","unmatched_label"}
    if len(raw)>1024*1024:raise ValueError("allocation policy source exceeds limit")
    source=_table_rows(raw,delimiter,data_format,sheet);names=next(source,[])
    if len(names)!=len(fields) or set(names)!=fields:raise ValueError("exact explicit allocation policy schema required")
    result=[]
    for cells in source:
        if len(result)>=1000 or len(cells)!=len(names) or any(not isinstance(v,str) for v in cells):
            raise ValueError("allocation policy source shape")
        row=dict(zip(names,cells,strict=True))
        if (row["organization_id"]!=organization_id or row["workspace_id"]!=workspace_id
                or not row["policy_id"].strip() or len(row["policy_id"])>100):
            raise ValueError("allocation policy organization/workspace mismatch")
        begin,end=date.fromisoformat(row["effective_from"]),date.fromisoformat(row["effective_through"])
        if begin.isoformat()!=row["effective_from"] or end.isoformat()!=row["effective_through"] or begin>end:
            raise ValueError("explicit ISO allocation policy interval required")
        if (row["measure_policy"] not in {"allocate_equal","allocate_weighted"} or row["join_kind"] not in {"inner","left"}
                or not row["right_row_id"].strip() or len(row["right_row_id"])>100
                or (row["measure_policy"]=="allocate_weighted")!=bool(row["weight_column"])):
            raise ValueError("explicit supported organization allocation policy required")
        if (len(row["weight_column"])>100 or (row["join_kind"]=="left")!=bool(row["unmatched_label"].strip())
                or len(row["unmatched_label"])>100):raise ValueError("allocation policy unmatched/weight declaration")
        for field,maximum in (("max_matches_per_row",32),("max_output_rows",MAX_ROWS)):
            if not re.fullmatch(r"[1-9][0-9]{0,4}",row[field]) or int(row[field])>maximum:
                raise ValueError("allocation policy row budget invalid")
        for other in result:
            if (other["policy_id"]==row["policy_id"] and not(row["effective_through"]<other["effective_from"] or row["effective_from"]>other["effective_through"])):
                raise ValueError("allocation policy intervals overlap")
        result.append(row)
    if not result:raise ValueError("allocation policy source empty")
    return result


def allocation_policy_at(rows,policy_id,as_of,*,readback=False):
    if date.fromisoformat(as_of).isoformat()!=as_of:raise ValueError("explicit ISO allocation policy date required")
    if not readback:
        selected=[r for r in rows if r["policy_id"]==policy_id and r["effective_from"]<=as_of<=r["effective_through"]]
    else:
        import sqlite3
        with sqlite3.connect(":memory:") as con:
            con.execute("CREATE TABLE policies(id TEXT,begin TEXT,end TEXT,payload TEXT)")
            con.executemany("INSERT INTO policies VALUES (?,?,?,?)",[(r["policy_id"],r["effective_from"],r["effective_through"],json.dumps(r,sort_keys=True)) for r in rows])
            con.execute("PRAGMA query_only=ON")
            selected=[json.loads(r[0]) for r in con.execute("SELECT payload FROM policies WHERE id=? AND begin<=? AND end>=?",(policy_id,as_of,as_of)).fetchmany(2)]
    if len(selected)!=1:raise ValueError("one effective registered allocation policy required")
    return selected[0]


def profile_uploaded_table(raw,*,data_format="delimited",delimiter=",",sheet=None,decimal_comma=False):
    """Source-column evidence for explicit mapping, never an approved mapping.

    Reuses the native bounded readers. No R4 database driver, proposal store,
    label authority or auto-training is imported with the profiling capability.
    """
    source=_table_rows(raw,delimiter,data_format,sheet);names=next(source,[])
    if not names or len(names)>MAX_COLUMNS or len(set(names))!=len(names) or any(not isinstance(name,str) or not name.strip() or len(name)>100 for name in names):
        raise ValueError("unique bounded source headers required")
    stats=[{"empty":0,"number":0,"date":0,"text":0} for _ in names];count=0
    for row in source:
        count+=1
        if count>MAX_ROWS or len(row)!=len(names):raise ValueError("bounded rectangular source required")
        for index,value in enumerate(row):
            if not isinstance(value,str) or len(value)>10000:raise ValueError("bounded source scalar required")
            text=value.strip()
            if not text:stats[index]["empty"]+=1;continue
            numeric=text.translate(_DIGITS)
            if decimal_comma:numeric=numeric.replace(",",".")
            if len(numeric)<=80 and _NUMBER.fullmatch(numeric):
                stats[index]["number"]+=1;continue
            try:valid=date.fromisoformat(text).isoformat()==text
            except ValueError:valid=False
            stats[index]["date" if valid else "text"]+=1
    if not count:raise ValueError("empty source table cannot establish a profile")
    from app.files.predictive_suite import FRAME_COLUMNS
    aliases={"bedrag":"amount","مبلغ":"amount","datum":"date","تاریخ":"date","klant":"customer_id","مشتری":"customer_id",
             "leverancier":"supplier_id","تامین_کننده":"supplier_id","valuta":"currency","ارز":"currency",
             "aantal":"qty","تعداد":"qty","afdeling":"department","بخش":"department","uren":"hours","ساعت":"hours"}
    import unicodedata
    result=[]
    for name,item in zip(names,stats,strict=True):
        folded=unicodedata.normalize("NFKC",name).strip().lower().replace(" ","_")
        candidate=aliases.get(folded,folded)
        roles=sorted(f"{role}.{candidate}" for role,columns in FRAME_COLUMNS.items() if candidate in columns)
        result.append({"column":name,"rows":count,"empty_cells":item["empty"],"numeric_cells":item["number"],
            "iso_date_cells":item["date"],"text_cells":item["text"],
            "candidate_role_fields":json.dumps(roles,separators=(",",":")),
            "mapping_status":"PROPOSED_HEADER_MATCH_ONLY_NOT_CONFIRMED" if roles else "UNRESOLVED",
            "training":"NOT_REQUESTED","locale_basis":"explicit_decimal_comma" if decimal_comma else "explicit_decimal_point"})
    return {"rows":result,"missing_fields":[]}
