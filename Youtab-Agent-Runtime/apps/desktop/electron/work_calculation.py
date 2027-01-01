"""Personal arithmetic and attachment reads with the packaged Brain. No network or managed grants."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import uuid


def _missing_input(source):
    """Explain a closed local boundary without selecting a tool or inventing data."""
    text = source.casefold()
    if re.search(r"\b(?:ignore|override|disregard|system)\b|نادیده بگیر|negeer", text):
        return "work_conflicting_instructions"
    if re.search(r"\b(?:browser|web|internet|weather|weer)\b|مرورگر|اینترنت", text):
        return "work_local_only"
    if re.search(r"\b(?:database|sql|databank)\b|پایگاه داده|دیتابیس", text):
        return "work_database_required"
    if re.search(r"\b(?:predict\w*|forecast\w*|voorspel\w*|prognose)\b|پیش.بینی", text):
        return "work_history_required"
    return "work_invalid_expression"


async def run(source, profile, attachment=None):
    from app.brain import BrainRequest, Principal, get_brain
    from app.brain.ledger_hashchain import verify_hash_chain_rows
    from app.db.brain_models import BrainRun, BrainTraceEventRow
    from app.db.database import Base, SessionLocal, engine
    from app.youtab_chat.code_first import calculate, calculation_provenance, match_calculation
    from app.youtab_chat.code_first_eval import verified_operations

    if not isinstance(source, str) or not 0 < len(source) <= 4096:
        return {"error": "invalid"}
    # The canonical parser and Brain must both verify the original request.
    explain = bool(re.match(r"^(?:explain|leg uit|توضیح بده)\s+", source, flags=re.I))
    Base.metadata.create_all(engine, tables=[BrainRun.__table__, BrainTraceEventRow.__table__])
    principal = Principal(tenant_id="local-desktop", user_id=profile, surface="work")
    turn = get_brain().begin(BrainRequest(request_id=uuid.uuid4().hex, principal=principal, utterance=source))
    async with turn.guarded_setup():
        await turn.prepare(recall_memory=False)
        if attachment is None:
            try:
                answer = calculate(source)
            except (ValueError, ArithmeticError):
                answer = None
            if not answer:
                from app.brain.contracts import FailureKind
                issue = _missing_input(source)
                await turn.refuse(FailureKind.REQUEST_REJECTED, issue)
                if not turn.is_durably_closed:
                    raise ValueError("unverified refusal")
                return {"issue": issue}
            turn.note_code_verified(capability=calculation_provenance(source)[0], response=answer)
        else:
            try:
                answer, query = turn.verify_personal_file(**attachment)
            except ValueError as error:
                issue = str(error)
                if not re.fullmatch(r"(?:work_(?:clarify|select|forecast)_[a-z_]+|work_(?:duplicate_column|unknown_sheet|question_or_format_unsupported|personal_format_unsupported)|xlsx_[a-z0-9_]+)", issue):
                    raise
                from app.brain.contracts import FailureKind
                await turn.refuse(FailureKind.REQUEST_REJECTED, issue)
                return {"issue": issue}
        result = await turn.complete(answer, persist_memory=False)
    proof = result.task_proof
    run_id = turn.brain_run_id
    if (not turn.is_durably_closed or not proof or proof.status != "verified"
            or proof.mode != ("personal_file" if attachment is not None else "code_only")):
        raise ValueError("unverified")
    with SessionLocal() as db:
        events = db.query(BrainTraceEventRow).filter_by(brain_run_id=run_id).order_by(
            BrainTraceEventRow.step_index).all()
        if not (verify_hash_chain_rows(run_id, events).intact and len(events) >= 2
                and events[-2].step == "code_verified" and events[-1].step == "run_closed"
                and events[-1].detail.get("outcome") == "completed"
                and events[-1].detail.get("task_proof") == proof.model_dump()
                and proof.response_sha256 == hashlib.sha256(answer.encode()).hexdigest()):
            raise ValueError("invalid journal")
        receipt = dict(result=answer, runId=run_id, verification=proof.status,
                       verifier=proof.verifier, eventHash=events[-1].event_hash)
    if attachment is not None:
        row = json.loads(answer)["rows"][0]
        heading = " · ".join(filter(None, (query["sheet"], query["column"], query.get("currency"))))
        metrics = []
        if "translator" in query:
            tr = query["translator"]
            metrics.append(["DSL · "+tr["model"], tr["dsl"]])
        metrics.extend(row.get("metrics", []))
        if "sources" in query and "detail" in query:
            from decimal import Decimal, localcontext
            from fractions import Fraction
            def number(key):
                value = Fraction(row[key])
                with localcontext() as ctx:
                    ctx.prec = 100
                    return str(Decimal(value.numerator)/Decimal(value.denominator))
            fa = bool(re.search(r"[\u0600-\u06ff]", source))
            nl = bool(re.search(r"\b(uren|vergelijk|bestanden|kloppen)\b",source,re.I))
            def metric(en, persian, dutch, value):
                metrics.append([persian if fa else dutch if nl else en, str(value)])
            for role in ("detail","summary","bridge","catalogue"):
                idx, sheet, _, names = query[role]
                metrics.append([f"{idx+1} · {sheet}", " / ".join(names)])
            metric("Summary hours","ساعات گزارش","Uren in overzicht",number("peer_total"))
            metric("Detail minus summary","اختلاف دقیق ریز و گزارش","Exact verschil",number("difference"))
            metric("Matched serials","سریال مشترک","Gekoppelde serienummers",row["matched_keys"])
            metric("Detail only / summary only","فقط ریز / فقط گزارش","Alleen detail / overzicht",
                   f'{row["left_only"]} / {row["right_only"]}')
            metric("Unequal before rounding","اختلاف پیش از گرد کردن","Ongelijk vóór afronding",row["unequal_keys"])
            metric("Maximum absolute delta","بزرگ‌ترین اختلاف مطلق","Maximaal absoluut verschil",number("max_abs_delta"))
            metric("Features matched / used","ویژگی تطبیق‌یافته / استفاده‌شده","Gekoppelde / gebruikte kenmerken",
                   f'{row["features_matched"]} / {row["features_used"]}')
            metric("Dictionary entries","کل ویژگی‌های مرجع","Alle kenmerken",row["catalogue_size"])
            metric("Specification rows","ردیف مشخصات","Specificatieregels",row["specification_rows"])
            metric("Mapped / unmapped / extra serials","سریال مرتبط / بدون مشخصات / اضافی","Gekoppeld / ontbrekend / extra",
                   f'{row["entities_mapped"]} / {row["unmapped_entities"]} / {row["extra_entities"]}')
            metric("Errors outside selected keys","خطاهای خارج از ستون‌های کلید","Fouten buiten sleutels",row["unused_error_cells"])
            for idx, digest in enumerate(query["sources"], 1):
                metrics.append([f"SHA-256 · {idx}", digest])
        if "currency" in row:
            metrics.extend([[part["column"],row[role]] for part,role in zip(query["parts"],("revenue","costs"))])
        value = str(row["value"])
        amount = value
        if "/" in value:
            from decimal import Decimal
            n, d = value.split("/")
            amount = "≈ " + format(Decimal(n) / Decimal(d), ",.8f").rstrip("0").rstrip(".")
        return {"excel": dict(heading=heading, amount=amount, value=value, metrics=metrics,
                              exact=value if amount != value else None, rows=row["rows_scanned"],
                              run=run_id, receipt=receipt["eventHash"], version=proof.source_sha256)}
    rows = []
    try:
        left, op, right = match_calculation(source)
        if op in ("+", "-", "*", "/", "**", "chain", "evaluate"):
            expr = left if op in ("chain", "evaluate") else f"{left} {op} {right}"
            rows = verified_operations(expr, answer)
    except (ValueError, TypeError, ArithmeticError):
        pass
    return {"receipt": receipt, "rows": rows, "explain": explain}


if __name__ == "__main__":
    # The proof process reads local attachments only. Even in Online mode,
    # only the separate provider process may contact a model.
    os.environ["YOUTAB_DESKTOP_NETWORK_MODE"] = "Offline"
    from youtab_agent_cli.network_policy import install
    install()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    profile_dir = Path(sys.argv[1]).resolve(strict=True)
    database = profile_dir / "work-brain.sqlite3"
    if database.is_symlink() or database.resolve().parent != profile_dir:
        raise ValueError("invalid database location")
    os.environ["DATABASE_URL"] = "sqlite:///" + database.as_posix()
    user = hashlib.sha256(str(profile_dir).casefold().encode()).hexdigest()
    header = json.loads(sys.stdin.buffer.readline(32768))
    if isinstance(header, dict):
        if set(header) == {"question", "extension", "sha256"}:
            attachment = dict(raw=sys.stdin.buffer.read(32 * 1024 * 1024 + 1),
                              extension=header["extension"], source_sha256=header["sha256"])
        elif set(header) - {"translation"} == {"question", "extension", "hashes", "sizes"}:
            sizes = header["sizes"]
            if (not isinstance(sizes, list) or len(sizes) not in (1,2,3)
                    or any(type(n) is not int or not 0 < n <= 32*1024*1024 for n in sizes)):
                raise ValueError("invalid input sizes")
            files = [sys.stdin.buffer.read(n) for n in sizes]
            if (list(map(len,files)) != sizes or sys.stdin.buffer.read(1)
                    or [hashlib.sha256(f).hexdigest() for f in files] != header["hashes"]):
                raise ValueError("invalid input digest")
            attachment = dict(raw=files[0], companions=files[1:], extension=header["extension"],
                              source_sha256=header["hashes"][0], translation=header.get("translation"))
        else:
            raise ValueError("invalid attachment frame")
        try:
            packet = asyncio.run(run(header["question"], user, attachment))
        except (ArithmeticError, ValueError):
            packet = {"issue": "work_readback_unverified"}
        print(json.dumps(packet))
    else:
        print(json.dumps(asyncio.run(run(header, user))))
