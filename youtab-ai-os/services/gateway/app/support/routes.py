"""Support tickets.

Every route here is authenticated and scoped to the signed-in user.

Before this module was closed, all four routes were reachable without a token:
anyone could read every ticket of every customer, file a ticket **as** somebody
else, reply **as** somebody else, and set any ticket to any status. The identity
was taken from the request body — the client declared who it was and the server
believed it.

The rule that fixes that class of defect, and the one every handler below
follows: **identity comes from the session, never from input.** `user_id` on the
request models is accepted so existing callers do not break, and then ignored.

Scoping is by ``user_id``, not by tenant. That is deliberate and it is the
difference between a fix and the appearance of one: self-signup accounts once
shared a single tenant, so a tenant-scoped filter showed every customer every
other one's tickets. They have their own tenants now and this stays keyed on
the person — a ticket belongs to whoever raised it, and a tenant is a
container that may hold more than one person again. Support staff
(``super_admin``) legitimately see all.
"""

import uuid

from app.auth import audit
from app.auth.dependencies import get_current_user, require_super_admin
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_ADMIN_WRITE
from app.db.database import SessionLocal
from app.db.support_models import SupportReply, SupportTicket
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/support", tags=["support"])
owner_router = APIRouter(prefix="/v1/superadmin/support", tags=["superadmin", "support"])

# Staff who may see and act on tickets that are not their own.
SUPPORT_STAFF_ROLES = frozenset({"super_admin"})

# A closed set, so the column cannot be filled with an arbitrary string from a
# path segment. Anything outside it is a 422 rather than a silent write.
ALLOWED_TICKET_STATUSES = frozenset({"open", "pending", "resolved", "closed"})


def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def _is_staff(user: dict) -> bool:
    return user.get("role") in SUPPORT_STAFF_ROLES


def _ticket_for(database: Session, *, ticket_id: str, user: dict) -> SupportTicket:
    """Load a ticket the caller is allowed to touch, or 404.

    404 and not 403 for someone else's ticket: a 403 would confirm that the id
    exists, which lets an unauthorised caller enumerate ticket ids by watching
    the status code. The voice module already answers cross-tenant lookups this
    way; this matches it.
    """
    ticket = database.query(SupportTicket).filter(SupportTicket.id == ticket_id).first()

    if ticket is None:
        raise HTTPException(status_code=404, detail="ticket_not_found")
    if not _is_staff(user) and ticket.user_id != user["user_id"]:
        raise HTTPException(status_code=404, detail="ticket_not_found")
    return ticket


class CreateTicketRequest(BaseModel):
    # Accepted for backwards compatibility and deliberately ignored — see the
    # module docstring. Optional so a corrected caller can stop sending it.
    user_id: str | None = None
    subject: str
    message: str
    priority: str = "normal"


class ReplyRequest(BaseModel):
    user_id: str | None = None  # ignored; the author is the signed-in user
    message: str


@router.post("/tickets")
async def create_ticket(
    req: CreateTicketRequest, user=Depends(get_current_user), database: Session = Depends(db)
):
    ticket = SupportTicket(
        id=str(uuid.uuid4()),
        user_id=user["user_id"],
        subject=req.subject,
        message=req.message,
        priority=req.priority,
    )
    database.add(ticket)
    database.commit()
    return {"success": True, "ticket_id": ticket.id}


@router.get("/tickets")
async def list_tickets(user=Depends(get_current_user), database: Session = Depends(db)):
    query = database.query(SupportTicket)
    if not _is_staff(user):
        query = query.filter(SupportTicket.user_id == user["user_id"])
    rows = query.all()
    return {
        "tickets": [
            {
                "id": row.id,
                "user_id": row.user_id,
                "subject": row.subject,
                "status": row.status,
                "priority": row.priority,
            }
            for row in rows
        ]
    }


@router.post("/tickets/{ticket_id}/reply")
async def reply_ticket(
    ticket_id: str,
    req: ReplyRequest,
    user=Depends(get_current_user),
    database: Session = Depends(db),
):
    # Load first. The old handler never read the ticket at all, so replies could
    # be attached to ids that did not exist and to tickets belonging to anyone.
    ticket = _ticket_for(database, ticket_id=ticket_id, user=user)

    reply = SupportReply(
        id=str(uuid.uuid4()), ticket_id=ticket.id, user_id=user["user_id"], message=req.message
    )
    database.add(reply)
    database.commit()
    return {"success": True}


@router.post("/tickets/{ticket_id}/status/{status}")
async def update_status(
    ticket_id: str, status: str, user=Depends(get_current_user), database: Session = Depends(db)
):
    if status not in ALLOWED_TICKET_STATUSES:
        raise HTTPException(
            status_code=422,
            detail=f"status must be one of {sorted(ALLOWED_TICKET_STATUSES)}",
        )

    ticket = _ticket_for(database, ticket_id=ticket_id, user=user)

    ticket.status = status
    database.commit()
    return {"success": True, "status": status}


@owner_router.get("/tickets")
async def owner_list_tickets(
    _actor=Depends(require_super_admin()), database: Session = Depends(db)
):
    rows = database.query(SupportTicket).order_by(SupportTicket.created_at.desc()).all()
    return {
        "tickets": [
            {
                "id": row.id,
                "user_id": row.user_id,
                "subject": row.subject,
                "message": row.message,
                "status": row.status,
                "priority": row.priority,
                "created_at": row.created_at,
            }
            for row in rows
        ]
    }


@owner_router.post(
    "/tickets/{ticket_id}/status/{status}",
    dependencies=[Depends(require_step_up(SCOPE_ADMIN_WRITE))],
)
async def owner_update_ticket_status(
    ticket_id: str,
    status: str,
    request: Request,
    actor=Depends(require_super_admin()),
    database: Session = Depends(db),
):
    if status not in ALLOWED_TICKET_STATUSES:
        raise HTTPException(status_code=422, detail="invalid_ticket_status")
    ticket = database.query(SupportTicket).filter(SupportTicket.id == ticket_id).first()
    if ticket is None:
        raise HTTPException(status_code=404, detail="ticket_not_found")
    before = ticket.status
    ticket.status = status
    audit.record(
        database,
        kind="support_ticket_status_changed",
        org_id=actor.get("tenant_id") or "_platform",
        user_id=ticket.user_id,
        actor_user_id=actor["user_id"],
        payload={"ticket_id": ticket.id, "before": before, "after": status},
        ip_address=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
        request_id=request.headers.get("x-request-id"),
        commit=False,
        strict=True,
    )
    database.commit()
    return {"success": True, "status": status}


__all__ = ["owner_router", "router"]
