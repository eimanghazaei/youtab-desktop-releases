from app.db.apikey_models import APIKey
from app.db.database import SessionLocal
from app.db.org_models import Organization
from app.db.subscription_models import Subscription
from app.db.user_models import User
from fastapi import HTTPException


def list_organizations():
    db = SessionLocal()

    items = db.query(Organization).all()

    result = [
        {
            "id": x.id,
            "name": x.name,
            "plan": x.plan,
            "active": x.active
        }
        for x in items
    ]

    db.close()

    return result

def create_organization(req):
    db = SessionLocal()

    existing = (
        db.query(Organization)
        .filter(Organization.id == req.id)
        .first()
    )

    if existing:
        db.close()
        raise HTTPException(
            status_code=409,
            detail="organization_exists"
        )

    org = Organization(
        id=req.id,
        name=req.name,
        plan=req.plan,
        active=True
    )

    db.add(org)
    db.commit()

    db.close()

    return {
        "created": True,
        "organization": req.id
    }

def list_users():
    db = SessionLocal()

    items = db.query(User).all()

    result = [
        {
            "id": x.id,
            "org_id": x.org_id,
            "username": x.username,
            "role": x.role,
            "active": x.active
        }
        for x in items
    ]

    db.close()

    return result

def create_user(req):
    db = SessionLocal()

    existing = (
        db.query(User)
        .filter(User.id == req.id)
        .first()
    )

    if existing:
        db.close()
        raise HTTPException(
            status_code=409,
            detail="user_exists"
        )

    user = User(
        id=req.id,
        org_id=req.org_id,
        username=req.username,
        hashed_password=req.hashed_password,
        role=req.role,
        active=True
    )

    db.add(user)
    from app.office.provisioning_service import provision_private_workspace

    provision_private_workspace(
        db,
        user=user,
        source="legacy_admin_user_creation",
        correlation_ref=f"correlation:legacy-admin-user:{user.id}",
    )
    db.commit()

    db.close()

    return {
        "created": True,
        "user_id": req.id
    }

def update_user_role(user_id: str, role: str):
    db = SessionLocal()

    user = (
        db.query(User)
        .filter(User.id == user_id)
        .first()
    )

    if not user:
        db.close()
        raise HTTPException(
            status_code=404,
            detail="user_not_found"
        )

    user.role = role

    db.commit()
    db.close()

    return {
        "updated": True,
        "user_id": user_id,
        "role": role
    }

def suspend_user(user_id: str):
    db = SessionLocal()

    user = (
        db.query(User)
        .filter(User.id == user_id)
        .first()
    )

    if not user:
        db.close()
        raise HTTPException(
            status_code=404,
            detail="user_not_found"
        )

    user.active = False

    db.commit()
    db.close()

    return {
        "suspended": True,
        "user_id": user_id
    }

def dashboard_overview():
    db = SessionLocal()

    return {
        "organizations": db.query(Organization).count(),
        "users": db.query(User).count(),
        "api_keys": db.query(APIKey).count(),
        "subscriptions": db.query(Subscription).count()
    }
