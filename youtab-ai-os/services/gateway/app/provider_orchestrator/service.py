from datetime import datetime

from app.db.database import SessionLocal
from app.db.provider_models import ProviderRecord
from app.engine_registry import get_engine_registry

# Backward-compatible operational seed. Provider membership is sourced from
# the versioned Engine Registry; this DB table remains health/priority state.
DEFAULT_PROVIDERS = get_engine_registry().legacy_provider_records()

def seed_providers():
    db = SessionLocal()

    for item in DEFAULT_PROVIDERS:
        exists = db.query(ProviderRecord).filter(
            ProviderRecord.id == item["id"]
        ).first()

        if not exists:
            db.add(
                ProviderRecord(
                    id=item["id"],
                    name=item["name"],
                    provider_type=item["provider_type"],
                    enabled=True,
                    healthy=True,
                    priority=item["priority"],
                    latency_ms=0,
                    cost_score=item["cost_score"],
                    failure_count=0,
                    last_checked_at=datetime.utcnow()
                )
            )

    db.commit()
    db.close()

    return {"seeded": True}

def list_providers():
    db = SessionLocal()

    items = db.query(ProviderRecord).all()

    result = [
        {
            "id": x.id,
            "name": x.name,
            "provider_type": x.provider_type,
            "enabled": x.enabled,
            "healthy": x.healthy,
            "priority": x.priority,
            "latency_ms": x.latency_ms,
            "cost_score": x.cost_score,
            "failure_count": x.failure_count,
            "last_checked_at": x.last_checked_at.isoformat() if x.last_checked_at else None
        }
        for x in items
    ]

    db.close()
    return result

def score_provider(provider):
    penalty = 0

    if not provider.enabled:
        penalty += 10000

    if not provider.healthy:
        penalty += 5000

    penalty += provider.failure_count * 100
    penalty += provider.latency_ms
    penalty += provider.cost_score

    return provider.priority + penalty

def select_provider(org_id: str, product_id: str, preferred: str | None = None):
    db = SessionLocal()

    query = db.query(ProviderRecord).filter(
        ProviderRecord.enabled == True
    )

    providers = query.all()

    if preferred:
        preferred_provider = (
            db.query(ProviderRecord)
            .filter(
                ProviderRecord.name == preferred,
                ProviderRecord.enabled == True,
                ProviderRecord.healthy == True
            )
            .first()
        )

        if preferred_provider:
            db.close()
            return preferred_provider.name

    healthy = [
        p for p in providers
        if p.healthy
    ]

    if not healthy:
        db.close()
        return "youtab"

    selected = sorted(
        healthy,
        key=score_provider
    )[0]

    result = selected.name
    db.close()

    return result

def mark_provider_failure(name: str):
    db = SessionLocal()

    provider = db.query(ProviderRecord).filter(
        ProviderRecord.name == name
    ).first()

    if provider:
        provider.failure_count = (provider.failure_count or 0) + 1

        if provider.failure_count >= 5:
            provider.healthy = False

        provider.last_checked_at = datetime.utcnow()
        db.commit()

    db.close()

def mark_provider_success(name: str, latency_ms: int = 0):
    db = SessionLocal()

    provider = db.query(ProviderRecord).filter(
        ProviderRecord.name == name
    ).first()

    if provider:
        provider.failure_count = 0
        provider.healthy = True
        provider.latency_ms = latency_ms
        provider.last_checked_at = datetime.utcnow()
        db.commit()

    db.close()
