from uuid import uuid4

from app.db.database import SessionLocal
from app.db.subscription_models import Subscription

db = SessionLocal()

items = [
    Subscription(
        id=str(uuid4()),
        org_id="org_youtab",
        product_id="youtab_ai_os",
        plan_id="enterprise_ai_os",
        status="active",
        trial=False,
        active=True
    ),
    Subscription(
        id=str(uuid4()),
        org_id="org_youtab",
        product_id="youtab_fact",
        plan_id="pro_fact",
        status="active",
        trial=False,
        active=True
    )
]

for item in items:
    exists = (
        db.query(Subscription)
        .filter(
            Subscription.org_id == item.org_id,
            Subscription.product_id == item.product_id
        )
        .first()
    )

    if not exists:
        db.add(item)

db.commit()
print("subscriptions_seeded")
