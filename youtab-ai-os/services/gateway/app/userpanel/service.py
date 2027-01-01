from app.db.apikey_models import APIKey
from app.db.database import SessionLocal
from app.db.org_models import Organization
from app.db.plan_models import Plan
from app.db.subscription_models import Subscription
from app.db.usage_models import UsageRecord
from app.db.user_models import User


def user_dashboard(user_id: str):
    db = SessionLocal()

    user = db.query(User).filter(User.id == user_id).first()

    if not user:
        db.close()
        return {"error": "user_not_found"}

    org = db.query(Organization).filter(Organization.id == user.org_id).first()

    subscriptions = (
        db.query(Subscription).filter(Subscription.org_id == user.org_id, Subscription.active).all()
    )

    plans = []
    for sub in subscriptions:
        plan = db.query(Plan).filter(Plan.id == sub.plan_id).first()

        if plan:
            plans.append(
                {
                    "product_id": sub.product_id,
                    "plan_id": plan.id,
                    "plan_name": plan.name,
                    "trial": sub.trial,
                    "trial_ends_at": sub.trial_ends_at.isoformat() if sub.trial_ends_at else None,
                    "limits": {
                        "max_agents": plan.max_agents,
                        "max_api_keys": plan.max_api_keys,
                        "max_storage_mb": plan.max_storage_mb,
                    },
                    "features": {
                        "rag_enabled": plan.rag_enabled,
                        "agents_enabled": plan.agents_enabled,
                        "audit_logs_enabled": plan.audit_logs_enabled,
                        "admin_dashboard_enabled": plan.admin_dashboard_enabled,
                        "custom_model_enabled": plan.custom_model_enabled,
                    },
                }
            )

    api_keys = db.query(APIKey).filter(APIKey.user_id == user.id).all()

    usage = db.query(UsageRecord).filter(UsageRecord.org_id == user.org_id).all()

    result = {
        "user": {
            "id": user.id,
            "username": user.username,
            "role": user.role,
            "active": user.active,
        },
        "organization": {
            "id": org.id if org else None,
            "name": org.name if org else None,
            "plan": org.plan if org else None,
            "active": org.active if org else None,
        },
        "subscriptions": plans,
        "api_keys": [
            {
                "id": k.id,
                "name": k.name,
                "scopes": k.scopes,
                "rate_limit": k.rate_limit,
                "usage_count": k.usage_count,
                "last_used_at": k.last_used_at.isoformat() if k.last_used_at else None,
                "active": k.active,
            }
            for k in api_keys
        ],
        "usage": [
            {
                "product_id": u.product_id,
                "metric": u.metric,
                "date": str(u.usage_date),
                "count": u.count,
            }
            for u in usage
        ],
    }

    db.close()
    return result
