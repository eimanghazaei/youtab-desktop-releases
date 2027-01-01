from app.db.database import SessionLocal
from app.db.plan_models import Product, Plan

db = SessionLocal()

products = [
    Product(
        id="youtab_ai_os",
        name="Youtab AI OS"
    ),
    Product(
        id="youtab_fact",
        name="Youtab Fact"
    )
]

for p in products:

    exists = db.query(Product).filter(
        Product.id == p.id
    ).first()

    if not exists:
        db.add(p)

plans = [

    Plan(
        id="trial_ai_os",
        product_id="youtab_ai_os",
        name="free_trial_30_days",
        price_monthly=0,
        max_requests_per_day=1000,
        max_agents=1,
        max_api_keys=1,
        max_storage_mb=500,
        rag_enabled=True,
        agents_enabled=True,
        audit_logs_enabled=False,
        admin_dashboard_enabled=False
    ),

    Plan(
        id="pro_ai_os",
        product_id="youtab_ai_os",
        name="pro",
        price_monthly=49,
        max_requests_per_day=50000,
        max_agents=10,
        max_api_keys=20,
        max_storage_mb=5000,
        rag_enabled=True,
        agents_enabled=True,
        audit_logs_enabled=True,
        admin_dashboard_enabled=True
    ),

    Plan(
        id="enterprise_ai_os",
        product_id="youtab_ai_os",
        name="enterprise",
        price_monthly=999,
        max_requests_per_day=1000000,
        max_agents=999,
        max_api_keys=999,
        max_storage_mb=100000,
        rag_enabled=True,
        agents_enabled=True,
        audit_logs_enabled=True,
        admin_dashboard_enabled=True,
        custom_model_enabled=True
    ),

    Plan(
        id="pro_fact",
        product_id="youtab_fact",
        name="pro",
        price_monthly=29,
        max_requests_per_day=25000,
        max_agents=0,
        max_api_keys=10,
        max_storage_mb=1000,
        rag_enabled=False,
        agents_enabled=False,
        audit_logs_enabled=True,
        admin_dashboard_enabled=True
    )
]

for plan in plans:

    exists = db.query(Plan).filter(
        Plan.id == plan.id
    ).first()

    if not exists:
        db.add(plan)

db.commit()

print("plans_seeded")
