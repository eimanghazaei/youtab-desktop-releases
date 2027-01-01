"""Phase 5.B — self-managed email verification.

Mirrors the structure of :mod:`app.voice` for phone verification but
keyed by email address. The ``EmailSmtpChannel`` registered with the
5.A registry uses :mod:`app.email_verify.service` for state and
:mod:`app.email_verify.sender` for SMTP relay handoff.

Public surface:

    from app.email_verify import service, sender, templates
    from app.email_verify.routes import router as email_verify_router
"""
