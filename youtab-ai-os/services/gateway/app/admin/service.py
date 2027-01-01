from datetime import datetime, timedelta
from uuid import uuid4

from app.db.apikey_models import APIKey
from app.db.database import SessionLocal
from app.db.plan_models import Plan, Product
from app.db.subscription_models import Subscription
from app.db.usage_models import UsageRecord
from fastapi import HTTPException


def list_products():
    db = SessionLocal()
    items = db.query(Product).all()
    db.close()
    return items

def list_plans():
    db = SessionLocal()
    items = db.query(Plan).all()
    db.close()
    return items

def assign_plan(org_id: str, product_id: str, plan_id: str, trial_days=None):
    db = SessionLocal()

    plan = db.query(Plan).filter(Plan.id == plan_id).first()
    if not plan:
        db.close()
        raise HTTPException(status_code=404, detail="plan_not_found")

    existing = (
        db.query(Subscription)
        .filter(
            Subscription.org_id == org_id,
            Subscription.product_id == product_id
        )
        .first()
    )

    trial = trial_days is not None
    trial_ends_at = None

    if trial:
        trial_ends_at = datetime.utcnow() + timedelta(days=trial_days)

    if existing:
        existing.plan_id = plan_id
        existing.status = "active"
        existing.trial = trial
        existing.trial_ends_at = trial_ends_at
        existing.active = True
    else:
        existing = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            product_id=product_id,
            plan_id=plan_id,
            status="active",
            trial=trial,
            trial_ends_at=trial_ends_at,
            active=True
        )
        db.add(existing)

    db.commit()
    db.close()

    return {
        "updated": True,
        "org_id": org_id,
        "product_id": product_id,
        "plan_id": plan_id,
        "trial": trial,
        "trial_ends_at": trial_ends_at.isoformat() if trial_ends_at else None
    }

def update_api_key_scopes(key_id: str, scopes: str):
    db = SessionLocal()

    key = db.query(APIKey).filter(APIKey.id == key_id).first()
    if not key:
        db.close()
        raise HTTPException(status_code=404, detail="api_key_not_found")

    key.scopes = scopes
    db.commit()
    db.close()

    return {
        "updated": True,
        "key_id": key_id,
        "scopes": scopes
    }

def revoke_api_key(key_id: str):
    db = SessionLocal()

    key = db.query(APIKey).filter(APIKey.id == key_id).first()
    if not key:
        db.close()
        raise HTTPException(status_code=404, detail="api_key_not_found")

    key.active = False
    db.commit()
    db.close()

    return {
        "revoked": True,
        "key_id": key_id
    }

def usage_summary(org_id: str):
    db = SessionLocal()

    records = (
        db.query(UsageRecord)
        .filter(UsageRecord.org_id == org_id)
        .all()
    )

    data = [
        {
            "product_id": r.product_id,
            "metric": r.metric,
            "date": str(r.usage_date),
            "count": r.count
        }
        for r in records
    ]

    db.close()

    return {
        "org_id": org_id,
        "usage": data
    }

def list_api_keys():
    db = SessionLocal()

    items = db.query(APIKey).all()

    result = [
        {
            "id": x.id,
            "org_id": x.org_id,
            "user_id": x.user_id,
            "name": x.name,
            "scopes": x.scopes,
            "rate_limit": x.rate_limit,
            "usage_count": x.usage_count,
            "last_used_at": x.last_used_at.isoformat() if x.last_used_at else None,
            "active": x.active
        }
        for x in items
    ]

    db.close()

    return result
