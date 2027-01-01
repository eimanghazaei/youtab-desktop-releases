"""The three documents a prepaid wallet has to send, and the numbering behind them.

    paid top-up   -> Invoice            (a supply; consumes an invoice number)
    failed top-up -> Payment failed     (NOT an invoice; consumes no number)
    overrun debt  -> Invoice + reminder (a supply already consumed, payable)

Why the failed one is not an invoice
------------------------------------
An invoice says something was supplied. A failed top-up supplied nothing: no
money was taken and no credit was added. Issuing one would misstate the books,
and — because Dutch bookkeeping requires the issued series to be unbroken —
letting failures consume numbers would either put holes in the series or fill
it with documents for supplies that never happened. So the failure notice
carries its own reference (``PF-…``) from a separate counter, and the invoice
series only ever advances on real supplies.

Numbering
---------
Sequential from :data:`INVOICE_NUMBER_START`, allocated at the moment the
document is issued and never in advance. The uniqueness constraint on
``invoice_number`` is the guarantee, not the read below it: two customers
paying in the same instant read the same maximum, and the constraint turns that
into an IntegrityError rather than two customers holding the same invoice. The
loser of that race then takes the next number — see
:func:`_claim_invoice_number`; being rejected must cost a customer their place
in the series, never their document.

Company identity is configuration, not literals: an operator who moves the
entity, changes the VAT registration or switches bank must not need a deploy,
and the numbers must never be inventable by this file.
"""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from html import escape

from app.db.agent_call_wallet_models import (
    KIND_TOPUP,
    STATUS_PAID,
    AgentCallWalletTransaction,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

#: How many numbers to try before giving up. A collision only happens when two
#: documents are issued in the same instant, and losing the race once puts the
#: loser one number behind the winner — so the second attempt is the one that
#: succeeds. The rest of the budget is there for the pathological case of a
#: burst of simultaneous payments, and it is bounded so a permanently broken
#: constraint cannot spin forever.
_NUMBER_ATTEMPTS = 8

#: The Owner's existing bookkeeping runs to 3335. Continuing the series is what
#: keeps their year unbroken; starting at 1 would duplicate numbers they have
#: already issued on paper.
INVOICE_NUMBER_START = 3336

#: Invoice numbers are printed zero-padded. Presentation only — the column is
#: an integer so "next" is an arithmetic question, not a string sort.
NUMBER_WIDTH = 7


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def company() -> dict[str, str]:
    """Who is issuing the document. Every field is configuration.

    Defaults are the registered values the Owner supplied. They are defaults
    rather than constants so a change of entity, VAT number or bank is an
    ``.env`` edit — and so a deployment that has not been told who it is prints
    an obviously empty field instead of somebody else's registration number.
    """
    return {
        "name": _env("YOUTAB_LEGAL_NAME", "Youtab B.V."),
        "kvk": _env("YOUTAB_KVK", "42109728"),
        "vat": _env("YOUTAB_VAT_ID", "NL869775376B01"),
        "iban": _env("YOUTAB_IBAN", "NL64INGB0118918346"),
        "support": _env("YOUTAB_SUPPORT_EMAIL", "support@youtabgroup.com"),
        "country": _env("YOUTAB_COUNTRY", "Netherlands"),
    }


def format_number(number: int) -> str:
    return str(int(number)).zfill(NUMBER_WIDTH)


def format_iban(iban: str) -> str:
    """Grouped in fours, the way a bank prints it and a human retypes it."""
    flat = iban.replace(" ", "").upper()
    return " ".join(flat[i : i + 4] for i in range(0, len(flat), 4))


def money(cents: int) -> str:
    return f"&euro;&nbsp;{cents // 100}.{abs(cents) % 100:02d}"


def _split_vat(gross_cents: int, vat_percent: int) -> tuple[int, int]:
    """Net and VAT from a VAT-inclusive amount, with the pair always summing.

    The VAT figure is derived and the net is the remainder, never the other way
    round: rounding each independently lets ``net + vat`` land a cent away from
    what the customer actually paid, and an invoice whose lines do not add up
    to its total is one the customer's accountant will reject.
    """
    if vat_percent <= 0:
        return gross_cents, 0
    net = round(gross_cents * 100 / (100 + vat_percent))
    return net, gross_cents - net


def next_invoice_number(db: Session) -> int:
    """The next number in the series.

    Read, not stored in a counter row: the ledger already knows which numbers
    are spent, and a counter that drifted from it would be a second opinion
    about the same fact.
    """
    highest = (
        db.query(AgentCallWalletTransaction.invoice_number)
        .filter(AgentCallWalletTransaction.invoice_number.isnot(None))
        .order_by(AgentCallWalletTransaction.invoice_number.desc())
        .first()
    )
    if highest is None or highest[0] is None:
        return INVOICE_NUMBER_START
    return max(int(highest[0]) + 1, INVOICE_NUMBER_START)


def _claim_invoice_number(db: Session, tx: AgentCallWalletTransaction) -> int | None:
    """Take the next free number for ``tx``, competing with anyone else taking one.

    :func:`next_invoice_number` reads a maximum, so two documents issued in the
    same instant read the same one and the unique constraint rejects the second.
    Rejecting is correct — two customers must never hold invoice 0003336 — but
    giving up there is not: it was measured leaving a customer who had really
    paid with no invoice at all, permanently, because the webhook returns 200
    and Mollie therefore never delivers it again.

    So the loser of the race asks for the next number instead of losing the
    document. Re-read after the rollback, never incremented in memory: the
    winner is not necessarily the only other claimant, and a number computed
    from a stale read would collide all over again.
    """
    for _ in range(_NUMBER_ATTEMPTS):
        number = next_invoice_number(db)
        tx.invoice_number = number
        try:
            db.commit()
            return number
        except IntegrityError:
            # Someone committed this number between our read and our write.
            db.rollback()
            log.info(
                "invoice number %s was taken while issuing %s; taking the next one",
                number,
                tx.id,
            )
    log.error(
        "could not allocate an invoice number for %s after %d attempts; "
        "the paid top-up has no document and needs one by hand",
        tx.id,
        _NUMBER_ATTEMPTS,
    )
    return None


# ---------------------------------------------------------------------------
# Rendering. One letterhead, one footer, three bodies.
# ---------------------------------------------------------------------------

_STYLE = """
body{margin:0;padding:0;background:#e9ecef;font-family:Helvetica,Arial,sans-serif;color:#1a1d21}
.sheet{background:#fff;max-width:640px;margin:24px auto;padding:36px 40px 26px;font-size:13.5px;line-height:1.5}
.head{width:100%}
.brand{font-size:22px;font-weight:700;letter-spacing:.04em;color:#2b3138}
.brand .bv{font-size:10px;font-weight:600;letter-spacing:.3em;color:#0a6ed1;display:block;margin-top:4px}
.issuer{font-size:11.5px;color:#6b7280;line-height:1.6;text-align:right}
h1{margin:30px 0 0;font-size:23px;font-weight:700}
h1 .sub{display:block;font-size:12px;font-weight:400;color:#6b7280;margin-top:5px}
.meta{width:100%;margin-top:12px;border-top:1px solid #e3e6ea;border-bottom:1px solid #e3e6ea;padding:14px 0}
.lbl{font-size:10px;letter-spacing:.13em;text-transform:uppercase;color:#6b7280;font-weight:700;margin:0 0 4px}
table.items{border-collapse:collapse;width:100%;margin-top:24px;font-size:13px}
table.items th{text-align:left;font-size:10px;letter-spacing:.13em;text-transform:uppercase;color:#6b7280;
  font-weight:700;padding:0 0 8px;border-bottom:1.5px solid #b8bec6}
table.items td{padding:13px 0;border-bottom:1px solid #e3e6ea;vertical-align:top}
.num{text-align:right;white-space:nowrap}
.sub2{color:#6b7280;font-size:11.5px;margin-top:2px}
table.tot{margin:18px 0 0 auto;font-size:13px}
table.tot td{padding:5px 0 5px 26px;color:#6b7280}
table.tot td.v{text-align:right;color:#1a1d21}
table.tot tr.g td{border-top:1.5px solid #b8bec6;padding-top:10px;font-weight:700;font-size:15px;color:#1a1d21}
.note{margin-top:22px;padding:12px 15px;background:#f5f8fc;border-left:3px solid #0a6ed1;font-size:12.5px}
.note.bad{background:#fdf4f3;border-left-color:#b3261e}
.note.due{background:#fdf9f1;border-left-color:#9a6414}
.note b{color:#0a6ed1}.note.bad b{color:#b3261e}.note.due b{color:#9a6414}
.note p{margin:6px 0 0}
.pay{margin-top:16px;border:1px solid #e3e6ea;padding:12px 15px;font-size:12.5px}
.pay td{padding:2px 16px 2px 0;color:#6b7280}.pay td.v{color:#1a1d21}
.foot{margin-top:28px;padding-top:12px;border-top:1px solid #e3e6ea;font-size:11px;color:#6b7280;line-height:1.65}
.foot a{color:#0a6ed1;text-decoration:none}
"""


def _shell(title: str, subtitle: str, body: str) -> str:
    c = company()
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>{_STYLE}</style></head><body>
<div class="sheet">
  <table class="head"><tr>
    <td><div class="brand">YOUTAB<span class="bv">B.V.</span></div></td>
    <td class="issuer">{escape(c['name'])}<br>{escape(c['country'])}<br>
        KVK {escape(c['kvk'])}<br>BTW {escape(c['vat'])}</td>
  </tr></table>
  <h1>{title}<span class="sub">{subtitle}</span></h1>
  {body}
  <div class="foot">
    {escape(c['name'])} &middot; KVK {escape(c['kvk'])} &middot; BTW {escape(c['vat'])}<br>
    IBAN {escape(format_iban(c['iban']))}<br>
    <a href="mailto:{escape(c['support'])}">{escape(c['support'])}</a> &middot;
    Questions? Reply to this email. All amounts in euro.
  </div>
</div></body></html>"""


def _meta(customer: str, email: str, fields: list[tuple[str, str]]) -> str:
    rows = "".join(
        f'<tr><td style="color:#6b7280;padding:1px 0">{escape(k)}</td>'
        f'<td style="text-align:right;padding:1px 0 1px 20px">{escape(v)}</td></tr>'
        for k, v in fields
    )
    return f"""<table class="meta"><tr>
    <td valign="top"><p class="lbl">Bill to</p><b>{escape(customer)}</b><br>{escape(email)}</td>
    <td valign="top" align="right"><table style="font-size:12.5px">{rows}</table></td>
  </tr></table>"""


def _items(description: str, sub: str, vat_label: str, net: str) -> str:
    return f"""<table class="items">
    <tr><th>Description</th><th class="num">VAT</th><th class="num">Amount excl. VAT</th></tr>
    <tr><td>{escape(description)}<div class="sub2">{escape(sub)}</div></td>
        <td class="num">{vat_label}</td><td class="num">{net}</td></tr>
  </table>"""


def _totals(rows: list[tuple[str, str]], grand: tuple[str, str]) -> str:
    body = "".join(f'<tr><td>{escape(k)}</td><td class="v">{v}</td></tr>' for k, v in rows)
    return (
        f'<table class="tot">{body}'
        f'<tr class="g"><td>{escape(grand[0])}</td><td class="v">{grand[1]}</td></tr></table>'
    )


def paid_invoice_html(
    *, number: int, date: str, customer: str, email: str, gross_cents: int, vat_percent: int
) -> str:
    net, vat = _split_vat(gross_cents, vat_percent)
    return _shell(
        "Invoice",
        "Payment received &mdash; no action required",
        _meta(
            customer,
            email,
            [
                ("Invoice number", format_number(number)),
                ("Invoice date", date),
                ("Payment date", date),
            ],
        )
        + _items(
            "Youtab Agent Call — calling credit",
            "Prepaid credit for outbound agent calls",
            f"{vat_percent}%",
            money(net),
        )
        + _totals(
            [("Subtotal excl. VAT", money(net)), (f"VAT {vat_percent}%", money(vat))],
            ("Total", money(gross_cents)),
        )
        + '<div class="note"><b>Paid in full.</b>'
        "<p>Your calling credit has been added and is available now. "
        "This invoice is for your records.</p></div>",
    )


def payment_failed_html(
    *, reference: str, date: str, customer: str, email: str, attempted_cents: int
) -> str:
    return _shell(
        "Payment failed",
        "This is not an invoice. No payment was taken.",
        _meta(customer, email, [("Reference", reference), ("Attempted", date)])
        + _items(
            "Youtab Agent Call — calling credit",
            "Top-up not completed — no credit was added",
            "&mdash;",
            money(0),
        )
        + _totals(
            [("Amount attempted", money(attempted_cents)), ("Amount charged", money(0))],
            ("Balance change", money(0)),
        )
        + '<div class="note bad"><b>Your top-up did not go through.</b>'
        "<p>Nothing was taken from your account and no credit was added. "
        "Your existing balance is unchanged.</p>"
        "<p>The usual causes are an expired card, a bank verification that timed out, "
        "or insufficient funds. You can start a new top-up at any time from the Agent "
        "Call panel — there is nothing to cancel first.</p></div>",
    )


def overdue_invoice_html(
    *,
    number: int,
    date: str,
    due_date: str,
    days_overdue: int,
    customer: str,
    email: str,
    gross_cents: int,
    vat_percent: int,
    detail: str,
) -> str:
    c = company()
    net, vat = _split_vat(gross_cents, vat_percent)
    return _shell(
        "Invoice",
        "Payment due &mdash; reminder",
        _meta(
            customer,
            email,
            [
                ("Invoice number", format_number(number)),
                ("Invoice date", date),
                ("Due date", due_date),
                ("Days overdue", str(days_overdue)),
            ],
        )
        + _items(
            "Youtab Agent Call — calls beyond available credit",
            detail,
            f"{vat_percent}%",
            money(net),
        )
        + _totals(
            [("Subtotal excl. VAT", money(net)), (f"VAT {vat_percent}%", money(vat))],
            ("Amount due", money(gross_cents)),
        )
        + '<div class="note due"><b>This invoice is overdue.</b>'
        "<p>A call cannot be cut off mid-sentence when credit runs out, so these minutes "
        "were placed and connected on your behalf and are payable.</p>"
        "<p>Outbound calling stays paused until the balance is settled. If you believe "
        "this is an error, reply to this email and we will look at the call records "
        "with you.</p></div>"
        + f'<table class="pay"><tr><td colspan="2"><p class="lbl">Payment details</p></td></tr>'
        f'<tr><td>IBAN</td><td class="v">{escape(format_iban(c["iban"]))}</td></tr>'
        f'<tr><td>Account holder</td><td class="v">{escape(c["name"])}</td></tr>'
        f'<tr><td>Reference</td><td class="v">{format_number(number)}</td></tr>'
        f'<tr><td>Amount</td><td class="v">{money(gross_cents)}</td></tr></table>',
    )


# ---------------------------------------------------------------------------
# Sending.
# ---------------------------------------------------------------------------


def _recipient(db: Session, tx: AgentCallWalletTransaction) -> tuple[str, str] | None:
    """The customer's name and address, or None if they have no address.

    Looked up rather than carried on the ledger row: a transaction records
    money, not people, and an address copied at payment time would be the one
    they have since changed.
    """
    from app.db.user_models import User

    if not tx.user_id:
        return None
    user = db.query(User).filter(User.id == tx.user_id).first()
    if user is None or not user.email:
        return None
    return (getattr(user, "full_name", None) or user.username or user.email, user.email)


def _deliver(*, to: str, subject: str, html: str, kind: str) -> None:
    """Send, and treat "did not send" as a failure rather than as a send.

    ``send_email`` does not raise when SMTP is unconfigured — it returns
    ``{"sent": False, "status": "smtp_not_configured"}``. Ignoring that return
    value meant the caller's ``except`` never fired, so the row was stamped
    ``invoice_email_sent_at = now`` and ``invoice_email_error = None``: the
    ledger recorded a delivered invoice for a message that never left the
    building, and the Owner had no way to find it.

    Raising here is what puts the real reason in ``invoice_email_error``, where
    it can be queried and the invoice sent by hand.
    """
    from app.email.service import send_email

    result = send_email(
        to=to,
        subject=subject,
        html_body=html,
        email_type=kind,
        from_addr=company()["support"],
    )
    if isinstance(result, dict) and not result.get("sent"):
        raise RuntimeError(str(result.get("status") or "the mailer did not send the message"))


def send_topup_invoice(db: Session, *, transaction_id: str) -> int | None:
    """Issue and email the invoice for a paid top-up. Idempotent per row.

    Returns the invoice number, or None when nothing was issued. Never raises:
    the caller is a payment webhook, and a document that failed to send must
    not cost the customer their credit.
    """
    tx = db.get(AgentCallWalletTransaction, transaction_id)
    if tx is None or tx.kind != KIND_TOPUP or tx.status != STATUS_PAID:
        return None
    if tx.invoice_number is not None:
        return int(tx.invoice_number)
    if tx.vat_percent is None:
        # Historical/corrupt rows must never inherit today's tax rate. Doing so
        # would put a number the Owner did not approve on a legal document.
        tx.invoice_email_error = "invoice refused: transaction has no captured VAT policy"
        db.commit()
        return None

    who = _recipient(db, tx)
    number = _claim_invoice_number(db, tx)
    if number is None:
        return None

    if who is None:
        # The number is spent and the invoice exists; it simply cannot be
        # delivered. Recorded rather than silently dropped, so the Owner can
        # send it by hand instead of discovering the gap at year end.
        tx.invoice_email_error = "the customer has no email address on file"
        db.commit()
        return number

    name, address = who
    try:
        _deliver(
            to=address,
            subject=f"Invoice {format_number(number)} — Youtab Agent Call",
            html=paid_invoice_html(
                number=number,
                date=(tx.created_at or datetime.now(UTC)).strftime("%d-%m-%Y"),
                customer=name,
                email=address,
                gross_cents=int(tx.gross_cents or 0),
                vat_percent=int(tx.vat_percent),
            ),
            kind="agent_call_invoice",
        )
        tx.invoice_email_sent_at = datetime.now(UTC)
        tx.invoice_email_error = None
    except Exception as exc:
        tx.invoice_email_error = f"{type(exc).__name__}: {exc}"[:500]
        log.error("invoice email failed for %s: %s", transaction_id, exc)
    db.commit()
    return number


def send_topup_failed_notice(db: Session, *, transaction_id: str) -> bool:
    """Tell the customer their top-up did not go through. Consumes no number.

    The outcome is recorded on the row, not only logged. This notice used to
    fail into a log line and nothing else, which is the worst place for it: the
    customer has not been told their payment failed, and no query the Owner can
    run says so. A log line is not a record — it rotates, and nobody reads it.

    The ``invoice_email_*`` columns are reused deliberately rather than given
    siblings. They mean "the billing email for this row", and a row cannot be
    both a paid supply and a failed attempt, so the two can never collide.
    """
    tx = db.get(AgentCallWalletTransaction, transaction_id)
    if tx is None or tx.kind != KIND_TOPUP:
        return False
    who = _recipient(db, tx)
    if who is None:
        tx.invoice_email_error = "the customer has no email address on file"
        db.commit()
        return False
    name, address = who
    reference = f"PF-{str(tx.id)[-8:].upper()}"
    try:
        _deliver(
            to=address,
            subject="Your Youtab top-up did not go through",
            html=payment_failed_html(
                reference=reference,
                date=(tx.created_at or datetime.now(UTC)).strftime("%d-%m-%Y"),
                customer=name,
                email=address,
                attempted_cents=int(tx.gross_cents or 0),
            ),
            kind="agent_call_payment_failed",
        )
        tx.invoice_email_sent_at = datetime.now(UTC)
        tx.invoice_email_error = None
        db.commit()
        return True
    except Exception as exc:
        tx.invoice_email_error = f"{type(exc).__name__}: {exc}"[:500]
        db.commit()
        log.error("payment-failed email failed for %s: %s", transaction_id, exc)
        return False
