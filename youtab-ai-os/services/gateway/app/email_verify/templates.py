"""Locale-aware email templates for Phase 5.B.

We keep templates inline (string constants) rather than file-system
loaders to ensure the templates survive any future packaging change
unchanged. Each locale provides:

* ``subject`` — One short sentence with ``{code}`` and ``{brand}``.
* ``text``    — Plain-text body (the user's mail client always renders).
* ``html``    — HTML body (richer rendering; falls back to text).

Locales shipped in 5.B: en, fa, nl, de, it, fr, ar, es, zh. English is
the fallback for any unknown locale, matching the Phase 3.1 language
catalogue.
"""
from __future__ import annotations

from dataclasses import dataclass

BRAND_DEFAULT = "Youtab"


@dataclass(frozen=True, slots=True)
class RenderedEmail:
    subject: str
    text: str
    html: str


# ---------------------------------------------------------------------------
# Per-locale strings. {code} is the 6-digit OTP; {ttl_min} the lifetime.
# ---------------------------------------------------------------------------


_OTP = {
    "en": dict(
        subject="Your {brand} verification code: {code}",
        text=(
            "Your {brand} verification code is: {code}\n"
            "\n"
            "It expires in {ttl_min} minutes and is single-use.\n"
            "\n"
            "If you didn't request this, you can safely ignore this email.\n"
            "\n"
            "— {brand}"
        ),
        html=(
            "<p>Your <strong>{brand}</strong> verification code is:</p>"
            "<p style=\"font-size:28px;letter-spacing:6px;font-weight:700\">{code}</p>"
            "<p>It expires in <strong>{ttl_min} minutes</strong> and is single-use.</p>"
            "<p style=\"color:#666\">If you didn't request this, you can safely ignore this email.</p>"
            "<p style=\"color:#999;margin-top:32px\">— {brand}</p>"
        ),
    ),
    "fa": dict(
        subject="کد تأیید {brand}: {code}",
        text=(
            "کد تأیید {brand} شما: {code}\n"
            "\n"
            "این کد تا {ttl_min} دقیقه دیگر معتبر است و فقط یک‌بار قابل استفاده است.\n"
            "\n"
            "اگر شما این درخواست را نداده‌اید، می‌توانید این پیام را نادیده بگیرید.\n"
            "\n"
            "— {brand}"
        ),
        html=(
            "<p dir=\"rtl\">کد تأیید <strong>{brand}</strong> شما:</p>"
            "<p dir=\"rtl\" style=\"font-size:28px;letter-spacing:6px;font-weight:700\">{code}</p>"
            "<p dir=\"rtl\">این کد تا <strong>{ttl_min} دقیقه</strong> دیگر معتبر است و فقط یک‌بار قابل استفاده است.</p>"
            "<p dir=\"rtl\" style=\"color:#666\">اگر شما این درخواست را نداده‌اید، می‌توانید این پیام را نادیده بگیرید.</p>"
            "<p dir=\"rtl\" style=\"color:#999;margin-top:32px\">— {brand}</p>"
        ),
    ),
    "nl": dict(
        subject="Je {brand}-verificatiecode: {code}",
        text=(
            "Je {brand}-verificatiecode is: {code}\n"
            "\n"
            "De code is {ttl_min} minuten geldig en kan maar één keer worden gebruikt.\n"
            "\n"
            "Heb je dit niet aangevraagd, dan kun je deze e-mail negeren.\n"
            "\n"
            "— {brand}"
        ),
        html=(
            "<p>Je <strong>{brand}</strong>-verificatiecode is:</p>"
            "<p style=\"font-size:28px;letter-spacing:6px;font-weight:700\">{code}</p>"
            "<p>De code is <strong>{ttl_min} minuten</strong> geldig en kan maar één keer worden gebruikt.</p>"
            "<p style=\"color:#666\">Heb je dit niet aangevraagd, dan kun je deze e-mail negeren.</p>"
            "<p style=\"color:#999;margin-top:32px\">— {brand}</p>"
        ),
    ),
    "de": dict(
        subject="Dein {brand}-Verifizierungscode: {code}",
        text=(
            "Dein {brand}-Verifizierungscode lautet: {code}\n"
            "\n"
            "Der Code ist {ttl_min} Minuten gültig und kann nur einmal verwendet werden.\n"
            "\n"
            "Falls du das nicht angefordert hast, ignoriere diese E-Mail einfach.\n"
            "\n"
            "— {brand}"
        ),
        html=(
            "<p>Dein <strong>{brand}</strong>-Verifizierungscode lautet:</p>"
            "<p style=\"font-size:28px;letter-spacing:6px;font-weight:700\">{code}</p>"
            "<p>Der Code ist <strong>{ttl_min} Minuten</strong> gültig und kann nur einmal verwendet werden.</p>"
            "<p style=\"color:#666\">Falls du das nicht angefordert hast, ignoriere diese E-Mail einfach.</p>"
            "<p style=\"color:#999;margin-top:32px\">— {brand}</p>"
        ),
    ),
    "it": dict(
        subject="Il tuo codice di verifica {brand}: {code}",
        text=(
            "Il tuo codice di verifica {brand} è: {code}\n"
            "\n"
            "Scade tra {ttl_min} minuti ed è valido una sola volta.\n"
            "\n"
            "Se non hai richiesto tu, ignora questa email.\n"
            "\n"
            "— {brand}"
        ),
        html=(
            "<p>Il tuo codice di verifica <strong>{brand}</strong> è:</p>"
            "<p style=\"font-size:28px;letter-spacing:6px;font-weight:700\">{code}</p>"
            "<p>Scade tra <strong>{ttl_min} minuti</strong> ed è valido una sola volta.</p>"
            "<p style=\"color:#666\">Se non hai richiesto tu, ignora questa email.</p>"
            "<p style=\"color:#999;margin-top:32px\">— {brand}</p>"
        ),
    ),
    "fr": dict(
        subject="Votre code de vérification {brand} : {code}",
        text=(
            "Votre code de vérification {brand} est : {code}\n"
            "\n"
            "Il expire dans {ttl_min} minutes et est à usage unique.\n"
            "\n"
            "Si vous n'avez pas fait cette demande, vous pouvez ignorer cet e-mail.\n"
            "\n"
            "— {brand}"
        ),
        html=(
            "<p>Votre code de vérification <strong>{brand}</strong> est :</p>"
            "<p style=\"font-size:28px;letter-spacing:6px;font-weight:700\">{code}</p>"
            "<p>Il expire dans <strong>{ttl_min} minutes</strong> et est à usage unique.</p>"
            "<p style=\"color:#666\">Si vous n'avez pas fait cette demande, vous pouvez ignorer cet e-mail.</p>"
            "<p style=\"color:#999;margin-top:32px\">— {brand}</p>"
        ),
    ),
    "ar": dict(
        subject="رمز التحقق {brand}: {code}",
        text=(
            "رمز التحقق {brand} الخاص بك: {code}\n"
            "\n"
            "ينتهي خلال {ttl_min} دقيقة ويمكن استخدامه مرة واحدة فقط.\n"
            "\n"
            "إذا لم تطلب هذا، يمكنك تجاهل هذا البريد الإلكتروني بأمان.\n"
            "\n"
            "— {brand}"
        ),
        html=(
            "<p dir=\"rtl\">رمز التحقق <strong>{brand}</strong> الخاص بك:</p>"
            "<p dir=\"rtl\" style=\"font-size:28px;letter-spacing:6px;font-weight:700\">{code}</p>"
            "<p dir=\"rtl\">ينتهي خلال <strong>{ttl_min} دقيقة</strong> ويمكن استخدامه مرة واحدة فقط.</p>"
            "<p dir=\"rtl\" style=\"color:#666\">إذا لم تطلب هذا، يمكنك تجاهل هذا البريد الإلكتروني بأمان.</p>"
            "<p dir=\"rtl\" style=\"color:#999;margin-top:32px\">— {brand}</p>"
        ),
    ),
    "es": dict(
        subject="Tu código de verificación {brand}: {code}",
        text=(
            "Tu código de verificación {brand} es: {code}\n"
            "\n"
            "Expira en {ttl_min} minutos y es de un solo uso.\n"
            "\n"
            "Si no fuiste tú, puedes ignorar este correo.\n"
            "\n"
            "— {brand}"
        ),
        html=(
            "<p>Tu código de verificación <strong>{brand}</strong> es:</p>"
            "<p style=\"font-size:28px;letter-spacing:6px;font-weight:700\">{code}</p>"
            "<p>Expira en <strong>{ttl_min} minutos</strong> y es de un solo uso.</p>"
            "<p style=\"color:#666\">Si no fuiste tú, puedes ignorar este correo.</p>"
            "<p style=\"color:#999;margin-top:32px\">— {brand}</p>"
        ),
    ),
    "zh": dict(
        subject="您的 {brand} 验证码：{code}",
        text=(
            "您的 {brand} 验证码是：{code}\n"
            "\n"
            "此验证码 {ttl_min} 分钟内有效，仅可使用一次。\n"
            "\n"
            "如果不是您本人操作，可忽略此邮件。\n"
            "\n"
            "— {brand}"
        ),
        html=(
            "<p>您的 <strong>{brand}</strong> 验证码是：</p>"
            "<p style=\"font-size:28px;letter-spacing:6px;font-weight:700\">{code}</p>"
            "<p>此验证码 <strong>{ttl_min} 分钟</strong>内有效，仅可使用一次。</p>"
            "<p style=\"color:#666\">如果不是您本人操作，可忽略此邮件。</p>"
            "<p style=\"color:#999;margin-top:32px\">— {brand}</p>"
        ),
    ),
}


SUPPORTED_LOCALES: tuple[str, ...] = tuple(_OTP.keys())
DEFAULT_LOCALE = "en"


def render_otp(
    *,
    code: str,
    locale: str | None = None,
    ttl_minutes: int = 10,
    brand: str = BRAND_DEFAULT,
) -> RenderedEmail:
    """Render the OTP email for ``locale``. Falls back to English."""
    lang = (locale or DEFAULT_LOCALE).lower().split("-")[0]
    tmpl = _OTP.get(lang) or _OTP[DEFAULT_LOCALE]
    fmt: dict[str, str | int] = {"code": code, "ttl_min": ttl_minutes, "brand": brand}
    return RenderedEmail(
        subject=tmpl["subject"].format(**fmt),
        text=tmpl["text"].format(**fmt),
        html=tmpl["html"].format(**fmt),
    )


__all__ = ["render_otp", "RenderedEmail", "SUPPORTED_LOCALES", "DEFAULT_LOCALE"]
