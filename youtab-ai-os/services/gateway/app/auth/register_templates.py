"""Phase B.2 - welcome + OTP email templates for public signup.

Distinct from ``app.email_verify.templates`` (which is the generic
"verify this email address" flow used for already-authenticated
users adding a secondary email). These templates carry the
signup-specific welcome messaging + Youtab brand footer.

Rendered lazily by :func:`render_signup_email` so the templates can
adapt to future locale expansion without touching the register
service.

Both plain-text and HTML versions produced from the same content.
All content is English per the current product surface (multi-lingual
signup emails are a later phase).

Placeholders in the templates:

* ``{first_name}`` - user's first name captured on the register form
* ``{code}``       - 6-digit OTP (rendered as one line via CSS letter-
                     spacing in HTML; plain-text version keeps spaces
                     between digits for at-a-glance readability)
* ``{ttl_min}``    - code lifetime in minutes (default 5)
"""

from __future__ import annotations

from dataclasses import dataclass

BRAND: str = "Youtab"
COPYRIGHT_LINE: str = "© 2026 Youtab B.V. All rights reserved."
CONTACT_EMAILS: str = "direct@youtab.nl , support@youtabgroup.com"
CONTACT_WEBSITES: str = "https://youtab.io , https://youtabgroup.com"


@dataclass(frozen=True, slots=True)
class RenderedEmail:
    subject: str
    text: str
    html: str


def _format_code_spaced(code: str) -> str:
    """Space out the OTP digits for at-a-glance readability in plain-text.

    ``"123456"`` -> ``"1 2 3 4 5 6"``.

    Used only in the plain-text variant. The HTML variant renders the
    digits without literal spaces and lets CSS ``letter-spacing`` add
    the visual gap, so the code stays on a single line even inside
    narrow email clients.
    """
    return " ".join(code)


def render_signup_email(
    *,
    first_name: str,
    code: str,
    ttl_min: int = 5,
) -> RenderedEmail:
    """Render the welcome + OTP email for a new signup.

    Both text and HTML variants are produced; the SMTP sender will
    include both as MIME alternatives so the recipient's client
    chooses.
    """
    code_spaced = _format_code_spaced(code)  # plain-text only
    subject = f"{BRAND} - Welcome, {first_name}! Your verification code"
    text = (
        f"Hello and welcome, {first_name}!\n"
        "\n"
        f"Thank you for choosing {BRAND}.\n"
        "\n"
        "Your 6-digit verification code:\n"
        "\n"
        f"        {code_spaced}\n"
        "\n"
        f"This code expires in {ttl_min} minutes.\n"
        "\n"
        "If you didn't sign up, please ignore this email.\n"
        "\n"
        "-\n"
        f"{COPYRIGHT_LINE}\n"
        f"Email: {CONTACT_EMAILS}\n"
        f"Web:   {CONTACT_WEBSITES}\n"
    )
    html = (
        "<!DOCTYPE html>"
        "<html><body style=\"margin:0;padding:0;background:#0a0e1a;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;color:#eaeef8\">"
        '<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="100%" style="background:#0a0e1a;padding:32px 16px">'
        '<tr><td align="center">'
        '<table role="presentation" cellpadding="0" cellspacing="0" border="0" width="560" style="background:linear-gradient(180deg,#0f1424,#0a0e1a);border:1px solid rgba(255,255,255,0.08);border-radius:14px;padding:32px 40px">'
        # Brand header
        "<tr><td>"
        '<div style="font-family:Georgia,serif;font-size:32px;font-weight:500;letter-spacing:0.02em;'
        f'background:linear-gradient(90deg,#34e1c8,#7cc9ff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;color:#34e1c8;margin-bottom:24px">{BRAND}</div>'
        "</td></tr>"
        # Greeting
        f'<tr><td style="font-size:20px;line-height:1.4;color:#eaeef8;margin-bottom:16px">Hello and welcome, <strong>{first_name}</strong>!</td></tr>'
        f'<tr><td style="padding-top:16px;color:#a0a8bc;font-size:14px">Thank you for choosing <strong style="color:#34e1c8">{BRAND}</strong>.</td></tr>'
        '<tr><td style="padding-top:24px;color:#a0a8bc;font-size:14px">Your 6-digit verification code:</td></tr>'
        # OTP code - large, single line, prominent. Digits are contiguous
        # in the source; CSS letter-spacing adds the visual gap. white-space:
        # nowrap prevents wrapping in narrow clients.
        '<tr><td align="center" style="padding:24px 0">'
        f"<div style=\"font-family:'JetBrains Mono',Consolas,monospace;font-size:32px;font-weight:700;letter-spacing:0.35em;color:#34e1c8;background:rgba(52,225,200,0.08);border:1px solid rgba(52,225,200,0.3);border-radius:10px;padding:16px 24px;display:inline-block;white-space:nowrap\">{code}</div>"
        "</td></tr>"
        f'<tr><td style="color:#a0a8bc;font-size:14px">This code expires in <strong>{ttl_min} minutes</strong>.</td></tr>'
        '<tr><td style="padding-top:24px;color:#6a7288;font-size:13px">If you didn\'t sign up, please ignore this email.</td></tr>'
        # Divider
        '<tr><td style="padding-top:32px;border-top:1px solid rgba(255,255,255,0.08);margin-top:32px"></td></tr>'
        # Footer
        '<tr><td style="padding-top:24px;color:#6a7288;font-size:12px;line-height:1.6">'
        f"{COPYRIGHT_LINE}<br>"
        f'Email: <a href="mailto:direct@youtab.nl" style="color:#7cc9ff;text-decoration:none">direct@youtab.nl</a> , '
        f'<a href="mailto:support@youtabgroup.com" style="color:#7cc9ff;text-decoration:none">support@youtabgroup.com</a><br>'
        f'Web: <a href="https://youtab.io" style="color:#7cc9ff;text-decoration:none">https://youtab.io</a> , '
        f'<a href="https://youtabgroup.com" style="color:#7cc9ff;text-decoration:none">https://youtabgroup.com</a>'
        "</td></tr>"
        "</table>"
        "</td></tr>"
        "</table>"
        "</body></html>"
    )
    return RenderedEmail(subject=subject, text=text, html=html)


__all__ = ["render_signup_email", "RenderedEmail", "BRAND"]
