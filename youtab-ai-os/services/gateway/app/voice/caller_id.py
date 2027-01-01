"""Which number an outbound call is placed from.

The rule, and there is nothing left to interpret in it: **the caller ID is the
user's choice and the system honours exactly what was chosen.** A mode that
cannot be honoured is refused. It is never quietly swapped for another.

What went wrong
---------------
Call ``e6fc51cf-0c67-488e-8289-596a403fbcf1`` was placed with
``caller_id_mode="company"``. The tenant holds no company number, so the
``company`` branch fell through — there was no ``else`` — into the personal
verified-number lookup, and the call went out from the Owner's **private**
number. It was not refused and nobody was told.

Worse, the returned dict relabelled itself ``caller_id_mode: "user"``. The
result carried what was *used* and had no room for what was *asked*, so no
caller downstream could detect the substitution: not ``place_call``, not the
events trail, not the ledger. The ``voice_calls`` row recorded
``provenance.caller_id_mode="company"`` beside a personal ``from_number`` and
nothing in the system compared the two.

Exposing someone's private number to a recipient who was told to expect a
company number is a privacy failure, not a fallback.

Why the modes had diverged
--------------------------
``managed`` returned early into :func:`resolve_managed_caller_id`, which
*raises*. ``company`` was an ``if`` with no alternative. They were not two
behaviours of one policy — there was no policy, just two code shapes that
happened to differ. That is why the fix is structural: a fourth mode written in
the same style as ``company`` would have reintroduced this.

How that is now impossible rather than merely wrong
---------------------------------------------------
Every successful resolution is built by :func:`_resolved`, which is the only
place in this module that constructs a result, and which sets both mode fields
from the *requested* mode. A branch cannot relabel what it returns, because no
branch writes the label. ``tests/voice/test_caller_id_honours_the_choice.py``
fails if a second construction site ever appears.
"""

from sqlalchemy.orm import Session

from app.db.voice_models import CompanyPhoneNumber, VerifiedPhoneNumber

#: Every mode a caller may ask for. ``managed`` is resolved elsewhere.
CALLER_ID_MODES = frozenset({"user", "company", "managed"})


def _resolved(
    requested_mode: str,
    *,
    from_number: str | None,
    display_name: str | None,
) -> dict:
    """The only construction site for a resolution in this module.

    ``requested_mode`` fills both mode fields, so the resolved mode is the
    requested mode by construction. There is no code path that can produce a
    result claiming to be a mode nobody asked for — which is precisely the step
    that hid the substitution last time.

    ``verified`` is derived, never passed: a resolution has a number or it does
    not, and letting a caller assert otherwise is a third way to lie.
    """
    return {
        "requested_mode": requested_mode,
        "caller_id_mode": requested_mode,
        "from_number": from_number,
        "display_name": display_name,
        "verified": bool(from_number),
    }


def resolve_caller_id(
    *,
    db: Session,
    org_id: str,
    user_id: str,
    preferred_display_name: str | None = None,
    caller_id_mode: str = "user",
):
    """Pick the caller ID for an outbound call, or decline to.

    Modes:
      - ``user``    — the caller's own verified number. Reachable ONLY by
        explicit request. It is never a fallback for anything, because the
        person on the other end was told to expect something else.
      - ``company`` — the org's default active number.
      - ``managed`` — a Youtab-provisioned number (subscription-gated).

    An unsatisfiable request returns ``from_number=None`` with the requested
    mode intact, and the caller refuses. It never returns a different number.
    """
    if caller_id_mode == "managed":
        # Imported lazily to avoid a circular import via subscription_models.
        from app.voice.managed_numbers import resolve_managed_caller_id

        managed = resolve_managed_caller_id(
            db=db,
            tenant_id=org_id,
            user_id=user_id,
            preferred_display_name=preferred_display_name,
        )
        # Re-emitted through the same constructor rather than passed along, so
        # this module has exactly one shape of result and one place that labels
        # it. That function raises on every failure, so reaching here means it
        # resolved.
        return _resolved(
            caller_id_mode,
            from_number=managed.get("from_number"),
            display_name=managed.get("display_name") or preferred_display_name,
        )

    if caller_id_mode == "company":
        company_number = (
            db.query(CompanyPhoneNumber)
            .filter(
                CompanyPhoneNumber.org_id == org_id,
                CompanyPhoneNumber.active.is_(True),
                CompanyPhoneNumber.default_for_org.is_(True),
            )
            .first()
        )
        # Returns either way. The missing `else` here is what placed a call from
        # a private number, so this branch now terminates unconditionally and
        # there is nothing below it for control to fall into.
        if company_number is None:
            return _resolved(caller_id_mode, from_number=None, display_name=preferred_display_name)
        return _resolved(
            caller_id_mode,
            from_number=company_number.phone_number,
            display_name=preferred_display_name or company_number.display_name,
        )

    if caller_id_mode == "user":
        user_number = (
            db.query(VerifiedPhoneNumber)
            .filter(
                VerifiedPhoneNumber.org_id == org_id,
                VerifiedPhoneNumber.user_id == user_id,
                VerifiedPhoneNumber.verified.is_(True),
                VerifiedPhoneNumber.default_for_user.is_(True),
            )
            .first()
        )
        if user_number is None:
            return _resolved(caller_id_mode, from_number=None, display_name=preferred_display_name)
        return _resolved(
            caller_id_mode,
            from_number=user_number.phone_number,
            display_name=preferred_display_name or user_number.display_name,
        )

    # An unrecognised mode resolves to nothing rather than to a default. The
    # request schema already constrains this field; if that ever loosens, the
    # failure must be a refusal and not a silent choice of number.
    return _resolved(caller_id_mode, from_number=None, display_name=preferred_display_name)
