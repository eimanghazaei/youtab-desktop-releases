from __future__ import annotations

from datetime import UTC, datetime
from io import BytesIO

import pytest
from app.superadmin import board_routes
from pptx import Presentation


def _evidence() -> dict:
    return {
        "generated_at": datetime.now(UTC),
        "analytics": {"total_users": 10, "active_users_30d": 4},
        "cohorts": {
            "cohorts": [
                {
                    "cohort": "2026-08",
                    "size": 3,
                    "retained_d7": 2,
                    "retained_d30": 1,
                    "retained_d90": 0,
                }
            ]
        },
        "commerce": {
            "paid_invoice_revenue_cents": 12345,
            "paid_invoices": 2,
            "verified_active_subscriptions": 3,
            "cancel_at_period_end": 1,
        },
        "security": {"mfa_enabled_users": 8, "locked_users": 1, "login_failures_24h": 2},
        "usage": {"rolling_30d": {"settled_micro_eur": 500000, "operations": 20}},
        "limitations": [],
    }


@pytest.mark.asyncio
async def test_board_export_is_a_real_openable_pptx(monkeypatch: pytest.MonkeyPatch):
    async def report(_actor):
        return _evidence()

    monkeypatch.setattr(board_routes, "_report", report)
    response = await board_routes.board_report_pptx(actor={"user_id": "owner"})
    content = b"".join([chunk async for chunk in response.body_iterator])
    assert content.startswith(b"PK")
    deck = Presentation(BytesIO(content))
    assert len(deck.slides) == 5
    assert deck.slides[0].shapes.title.text == "Youtab AI OS — Owner Board Report"
    assert response.headers["cache-control"] == "no-store"
