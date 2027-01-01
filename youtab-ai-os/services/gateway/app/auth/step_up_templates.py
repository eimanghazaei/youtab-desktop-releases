"""Phase B.3.a — email templates for step-up MFA OTP.

Distinct from :mod:`app.auth.register_templates` (welcome + signup OTP)
and :mod:`app.email_verify.templates` (generic email verification): this
template is for *authenticated* callers confirming a *sensitive* action
via a fresh OTP. The messaging leans on security awareness — every
step-up email carries a warning banner ("if this wasn't you, rotate
your password immediately") because a step-up prompt on the recipient's
inbox that the recipient did not trigger is a very strong hijack signal.

Design notes
------------

* Same dark-gradient + teal-accent aesthetic as ``register_templates``
  so the brand line stays consistent.
* The 6-digit code is rendered contiguous with CSS ``letter-spacing``
  in HTML and space-separated in plain text (parity with signup).
* The scope name is displayed to the user as a human-readable label
  (``"Add / manage admin users"`` instead of ``"admin_write"``), so a
  non-technical recipient can decide whether the action matches what
  they just did in the admin panel.
* Footer keeps the same contact + copyright block used in signup and
  verification templates, so all Youtab transactional mail feels like
  one product.

Placeholders in the templates:

* ``{code}``          — 6-digit OTP (as in signup: HTML uses letter-
                        spacing, plain-text uses interleaved spaces).
* ``{scope_label}``   — human-readable label for the action, resolved
                        via :data:`SCOPE_LABELS` from the machine scope.
* ``{scope}``         — the raw scope tag (also shown, in monospace, so
                        an operator can grep for it in support tickets).
* ``{ttl_min}``       — code lifetime in minutes.
"""

from __future__ import annotations

from dataclasses import dataclass

BRAND: str = "Youtab"
COPYRIGHT_LINE: str = "© 2026 Youtab B.V. All rights reserved."
CONTACT_EMAILS: str = "direct@youtab.nl , support@youtabgroup.com"
CONTACT_WEBSITES: str = "https://youtab.io , https://youtabgroup.com"


# Human-readable labels for each scope. Keep in sync with
# ``app.auth.step_up_models.VALID_SCOPES``. Fallback for unknown scopes
# is the raw scope tag (defensive — a new scope shouldn't crash the
# email flow).
SCOPE_LABELS: dict[str, str] = {
    "admin_write": "Add or manage administrator accounts",
    "pricing": "Update public pricing or subscription plans",
    "hard_delete": "Permanently delete a user account (GDPR)",
    "kill_switch": "Activate emergency read-only mode",
    "cognitive_flag_change": "Change a cognitive feature flag",
    "business_read_policy": "Change business workspace read access",
    "credit_grant": "Grant customer account credit",
    "learning_verification": "Verify governed learning evidence",
}


@dataclass(frozen=True, slots=True)
class RenderedEmail:
    subject: str
    text: str
    html: str


def _format_code_spaced(code: str) -> str:
    """Space out the OTP digits for at-a-glance readability in plain-text.

    ``"123456"`` -> ``"1 2 3 4 5 6"``. Used only in the plain-text
    variant. The HTML variant renders the digits contiguously and lets
    CSS ``letter-spacing`` add the visual gap, so the code stays on a
    single line inside narrow email clients.
    """
    return " ".join(code)


def render_step_up_otp_email(
    *,
    code: str,
    scope: str,
    ttl_min: int = 5,
) -> RenderedEmail:
    """Render the step-up OTP email for a sensitive admin action.

    Both text and HTML variants are produced; the SMTP sender wraps
    them as MIME alternatives so the recipient's client picks whichever
    it prefers.
    """
    code_spaced = _format_code_spaced(code)  # plain-text only
    scope_label = SCOPE_LABELS.get(scope, scope)

    subject = f"{BRAND} — Verification code {code} for a sensitive admin action"

    text = (
        "Admin action verification required\n"
        "\n"
        "A sensitive action was requested on your Youtab account:\n"
        "\n"
        f"    Action: {scope_label}\n"
        f"    Scope tag: {scope}\n"
        "\n"
        "Your 6-digit verification code:\n"
        "\n"
        f"        {code_spaced}\n"
        "\n"
        f"This code expires in {ttl_min} minutes and can be used only once.\n"
        "\n"
        "==============================================================\n"
        "  SECURITY WARNING\n"
        "==============================================================\n"
        "If YOU did not just request this action inside the Youtab admin\n"
        "panel, your account may be compromised. Do the following now:\n"
        "\n"
        "  1. Ignore this code — do NOT share it with anyone.\n"
        "  2. Change your password immediately:\n"
        "     https://youtab.io/reset/\n"
        "  3. Contact support: direct@youtab.nl\n"
        "\n"
        "Youtab staff will never ask you for this code.\n"
        "\n"
        "-\n"
        f"{COPYRIGHT_LINE}\n"
        f"Email: {CONTACT_EMAILS}\n"
        f"Web:   {CONTACT_WEBSITES}\n"
    )

    html = (
        "<!DOCTYPE html>"
        '<html><body style="margin:0;padding:0;background:#0a0e1a;'
        "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;"
        'color:#eaeef8">'
        '<table role="presentation" cellpadding="0" cellspacing="0" border="0" '
        'width="100%" style="background:#0a0e1a;padding:32px 16px">'
        '<tr><td align="center">'
        '<table role="presentation" cellpadding="0" cellspacing="0" border="0" '
        'width="560" style="background:linear-gradient(180deg,#0f1424,#0a0e1a);'
        "border:1px solid rgba(255,255,255,0.08);border-radius:14px;"
        'padding:32px 40px">'
        # ---- Brand header ----
        "<tr><td>"
        '<div style="font-family:Georgia,serif;font-size:32px;font-weight:500;'
        "letter-spacing:0.02em;background:linear-gradient(90deg,#34e1c8,#7cc9ff);"
        "-webkit-background-clip:text;-webkit-text-fill-color:transparent;"
        f'background-clip:text;color:#34e1c8;margin-bottom:24px">{BRAND}</div>'
        "</td></tr>"
        # ---- Title ----
        '<tr><td style="font-size:22px;line-height:1.35;color:#eaeef8;'
        'margin-bottom:8px;font-weight:600">'
        "Admin action verification required"
        "</td></tr>"
        # ---- Intro copy ----
        '<tr><td style="padding-top:16px;color:#a0a8bc;font-size:14px;'
        'line-height:1.6">'
        "A sensitive action was requested on your "
        '<strong style="color:#34e1c8">Youtab</strong> account. Confirm '
        "the request by entering the code below inside the admin panel."
        "</td></tr>"
        # ---- Action label pill ----
        '<tr><td style="padding-top:20px">'
        '<div style="background:rgba(124,201,255,0.06);'
        "border:1px solid rgba(124,201,255,0.25);border-radius:8px;"
        'padding:14px 16px;color:#a0a8bc;font-size:13px;line-height:1.5">'
        '<div style="color:#7cc9ff;font-size:11px;letter-spacing:0.12em;'
        'text-transform:uppercase;margin-bottom:6px">Action</div>'
        f'<div style="color:#eaeef8;font-size:15px;font-weight:500">{scope_label}</div>'
        "<div style=\"color:#6a7288;font-size:11px;font-family:'JetBrains Mono',"
        f'Consolas,monospace;margin-top:4px">scope: {scope}</div>'
        "</div>"
        "</td></tr>"
        # ---- OTP block: contiguous digits + CSS letter-spacing ----
        '<tr><td style="padding-top:28px;color:#a0a8bc;font-size:14px">'
        "Your 6-digit verification code:"
        "</td></tr>"
        '<tr><td align="center" style="padding:16px 0 8px 0">'
        "<div style=\"font-family:'JetBrains Mono',Consolas,monospace;"
        "font-size:34px;font-weight:700;letter-spacing:0.4em;color:#34e1c8;"
        "background:rgba(52,225,200,0.08);"
        "border:1px solid rgba(52,225,200,0.3);border-radius:10px;"
        f'padding:18px 28px;display:inline-block;white-space:nowrap">{code}</div>'
        "</td></tr>"
        '<tr><td style="color:#a0a8bc;font-size:14px;padding-top:8px">'
        f"This code expires in <strong>{ttl_min} minutes</strong> and can be "
        "used only once."
        "</td></tr>"
        # ---- Security warning box ----
        '<tr><td style="padding-top:28px">'
        '<div style="background:rgba(255,140,120,0.06);'
        "border:1px solid rgba(255,140,120,0.35);border-radius:10px;"
        'padding:16px 18px">'
        '<div style="color:#ff8c78;font-size:12px;letter-spacing:0.12em;'
        'text-transform:uppercase;font-weight:600;margin-bottom:8px">'
        "⚠ Security warning"
        "</div>"
        '<div style="color:#eaeef8;font-size:14px;line-height:1.6">'
        "If <strong>you</strong> did not just request this action inside "
        "the Youtab admin panel, your account may be compromised. Do this "
        "immediately:"
        '<ol style="margin:10px 0 4px 20px;padding:0;color:#a0a8bc;font-size:13px;'
        'line-height:1.7">'
        "<li>Ignore this code — never share it with anyone.</li>"
        "<li>Change your password: "
        '<a href="https://youtab.io/reset/" style="color:#7cc9ff;'
        'text-decoration:none">youtab.io/reset</a></li>'
        '<li>Email <a href="mailto:direct@youtab.nl" style="color:#7cc9ff;'
        'text-decoration:none">direct@youtab.nl</a></li>'
        "</ol>"
        '<div style="color:#6a7288;font-size:12px;margin-top:8px">'
        "Youtab staff will <strong>never</strong> ask you for this code."
        "</div>"
        "</div>"
        "</div>"
        "</td></tr>"
        # ---- Divider ----
        '<tr><td style="padding-top:32px;border-top:1px solid rgba(255,255,255,0.08)">'
        "</td></tr>"
        # ---- Footer ----
        '<tr><td style="padding-top:20px;color:#6a7288;font-size:12px;'
        'line-height:1.7">'
        f"{COPYRIGHT_LINE}<br>"
        'Email: <a href="mailto:direct@youtab.nl" style="color:#7cc9ff;'
        'text-decoration:none">direct@youtab.nl</a> , '
        '<a href="mailto:support@youtabgroup.com" style="color:#7cc9ff;'
        'text-decoration:none">support@youtabgroup.com</a><br>'
        'Web: <a href="https://youtab.io" style="color:#7cc9ff;'
        'text-decoration:none">https://youtab.io</a> , '
        '<a href="https://youtabgroup.com" style="color:#7cc9ff;'
        'text-decoration:none">https://youtabgroup.com</a>'
        "</td></tr>"
        "</table>"
        "</td></tr>"
        "</table>"
        "</body></html>"
    )

    return RenderedEmail(subject=subject, text=text, html=html)


__all__ = [
    "BRAND",
    "SCOPE_LABELS",
    "RenderedEmail",
    "render_step_up_otp_email",
]
