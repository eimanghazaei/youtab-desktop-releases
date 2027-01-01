from fastapi import APIRouter, Depends

from app.auth.dependencies import get_current_user
from app.userpanel.service import user_dashboard

router = APIRouter(prefix="/v1/user", tags=["user-panel"])


@router.get("/dashboard")
async def dashboard(user=Depends(get_current_user)):
    # The account is resolved from the authenticated session's user_id (a
    # UUID), never from the username. The previous code passed ``username``
    # (which is the email for self-signup accounts) as if it were a user id,
    # so ``user_dashboard`` looked up ``User.id == <email>`` and always
    # returned ``user_not_found`` for every real user. It also mapped
    # ``username == "admin"`` to a hard-coded ``user_admin`` id, returning the
    # legacy bootstrap account's dashboard instead of the caller's own.
    return user_dashboard(user["user_id"])
