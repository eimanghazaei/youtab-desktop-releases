"""Subscription renewal worker — a background loop like ``call_scheduler``.

Runs periodically and charges every subscription whose paid period has lapsed
via its stored Mollie mandate. The whole iteration — including session
construction — lives inside the try so a failure cannot silently kill the
loop; a CancelledError (shutdown) is re-raised rather than swallowed.
"""

from __future__ import annotations

import asyncio
import logging

from app.agent_call_wallet.routes import unreachable_webhook_reason
from app.db.database import SessionLocal
from app.voice.service import _public_base_url

from . import service

log = logging.getLogger(__name__)

WEBHOOK_PATH = "/v1/subscriptions/webhook/mollie"
_INTERVAL_SECONDS = 3600  # hourly


async def process_renewals() -> None:
    while True:
        try:
            db = SessionLocal()
            try:
                base = _public_base_url()
                webhook_url = f"{base}{WEBHOOK_PATH}"
                if unreachable_webhook_reason(webhook_url) is not None:
                    log.error("renewal worker skipping: webhook URL unreachable (%r)", base)
                else:
                    started = await service.run_renewals(db, webhook_url=webhook_url)
                    if started:
                        log.info("renewal worker started %d payments", started)
            except Exception:
                db.rollback()
                log.exception("subscription renewal iteration failed")
            finally:
                db.close()
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("subscription renewal worker failed to open a session")
        await asyncio.sleep(_INTERVAL_SECONDS)
