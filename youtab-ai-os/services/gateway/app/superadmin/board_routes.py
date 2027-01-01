"""Owner board-report aggregate and in-memory PowerPoint export."""

from __future__ import annotations

from io import BytesIO

from app.auth.dependencies import require_super_admin
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_ADMIN_WRITE
from app.superadmin.insights_routes import analytics, cohorts, commerce, security
from app.superadmin.usage_pricing_routes import usage_cost_monitoring
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pptx import Presentation
from pptx.presentation import Presentation as PresentationDocument
from pptx.util import Inches, Pt

router = APIRouter(prefix="/v1/superadmin/board-report", tags=["superadmin"])


async def _report(actor: dict) -> dict:
    analytics_data = await analytics(days=30, _actor=actor)
    cohort_data = await cohorts(months=12, _actor=actor)
    commerce_data = await commerce(_actor=actor)
    security_data = await security(_actor=actor)
    usage_data = await usage_cost_monitoring(_actor=actor)
    return {
        "generated_at": analytics_data["generated_at"],
        "analytics": analytics_data,
        "cohorts": cohort_data,
        "commerce": commerce_data,
        "security": security_data,
        "usage": usage_data,
        "limitations": commerce_data.get("limitations", []),
    }


@router.get("")
async def board_report(actor=Depends(require_super_admin())) -> dict:
    return await _report(actor)


def _add_slide(prs: PresentationDocument, title: str, lines: list[str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = title
    box = slide.shapes.add_textbox(Inches(0.7), Inches(1.5), Inches(11.8), Inches(5.2))
    frame = box.text_frame
    frame.clear()
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = line
        paragraph.font.size = Pt(20)
        paragraph.space_after = Pt(12)


@router.post(".pptx", dependencies=[Depends(require_step_up(SCOPE_ADMIN_WRITE))])
async def board_report_pptx(actor=Depends(require_super_admin())):
    report = await _report(actor)
    prs = Presentation()
    title = prs.slides.add_slide(prs.slide_layouts[0])
    title.shapes.title.text = "Youtab AI OS — Owner Board Report"
    title.placeholders[1].text = f"Generated {report['generated_at'].isoformat()} from live ledgers"
    analytics_data = report["analytics"]
    _add_slide(
        prs,
        "Product activity",
        [
            f"Total users: {analytics_data['total_users']}",
            f"Active users (30d): {analytics_data['active_users_30d']}",
            "Sources: users and successful authentication audit events",
        ],
    )
    commerce_data = report["commerce"]
    _add_slide(
        prs,
        "Commercial evidence",
        [
            f"Paid invoice revenue: EUR {commerce_data['paid_invoice_revenue_cents'] / 100:.2f}",
            f"Paid invoices: {commerce_data['paid_invoices']}",
            f"Verified active subscriptions: {commerce_data['verified_active_subscriptions']}",
            f"Cancel at period end: {commerce_data['cancel_at_period_end']}",
        ],
    )
    usage = report["usage"]["rolling_30d"]
    _add_slide(
        prs,
        "Usage and security",
        [
            f"Settled cost (30d): EUR {usage['settled_micro_eur'] / 1_000_000:.4f}",
            f"Settled operations: {usage['operations']}",
            f"MFA-enabled users: {report['security']['mfa_enabled_users']}",
            f"Locked users: {report['security']['locked_users']}",
            f"Login failures (24h): {report['security']['login_failures_24h']}",
        ],
    )
    _add_slide(
        prs,
        "Retention cohorts",
        [
            f"{row['cohort']}: size {row['size']}, D7 {row['retained_d7']}, D30 {row['retained_d30']}, D90 {row['retained_d90']}"
            for row in report["cohorts"]["cohorts"][:12]
        ]
        or ["No signup cohorts are present in the selected window."],
    )
    stream = BytesIO()
    prs.save(stream)
    stream.seek(0)
    return StreamingResponse(
        stream,
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers={
            "Content-Disposition": 'attachment; filename="youtab-owner-board-report.pptx"',
            "Cache-Control": "no-store",
        },
    )


__all__ = ["router"]
