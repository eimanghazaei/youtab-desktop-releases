from __future__ import annotations

import pytest
from app.db.database import Base
from app.db.model_registry import register_all_models
from app.db.usage_ledger_models import PricingPolicyVersion
from app.usage.admin_pricing import PricingPublishError, publish_policy
from app.usage.binding import AuthorityRefused
from app.usage.bootstrap import bootstrap_free_usage
from app.usage.pricing import EngineRates, PricingPolicyDocument, pricing_digest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture()
def db():
    register_all_models()
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def policy(version: str, output_rate: int) -> PricingPolicyDocument:
    rates = EngineRates(
        input_uncached_per_mtok=100,
        input_cached_per_mtok=10,
        output_per_mtok=output_rate,
    )
    return PricingPolicyDocument(
        policy_version=version,
        engine_rates={"engine.test": rates},
        fallback_rates=rates,
        compute_unit_micro_usd=500,
        provenance_ref="owner/test",
    )


def test_verification_does_not_invent_missing_authority(db):
    with pytest.raises(AuthorityRefused) as exc:
        bootstrap_free_usage(db)
    assert exc.value.operational_code == "entitlement_version_missing"
    assert db.scalar(select(PricingPolicyVersion.id)) is None


def test_free_installation_binds_rates_and_preserves_identity_on_readback(db):
    from app.usage.pricing import PRICING_POLICY_V1 as rates
    from sqlalchemy import func

    now = db.scalar(select(func.now()))
    row = dict(id="ppv_test", product_id="youtab", policy_version=rates.policy_version,
               effective_from=now, created_at=now, provenance_ref=rates.provenance_ref,
               config=rates.model_dump(mode="json"), config_digest=pricing_digest(rates))
    initial = bootstrap_free_usage(db, initial_pricing=row)
    db.commit()
    assert initial.package_key == "free" and initial.entitlement_version == 3
    assert initial.pricing_policy_id == "ppv_test"
    assert bootstrap_free_usage(db) == initial
    assert not db.new and not db.dirty


def test_publish_appends_and_closes_previous_policy(db):
    first = publish_policy(
        db, document=policy("v1", 200), product_id="youtab", actor_user_id="owner", reason="initial"
    )
    db.commit()
    second = publish_policy(
        db,
        document=policy("v2", 300),
        product_id="youtab",
        actor_user_id="owner",
        reason="supplier update",
    )
    db.commit()
    rows = (
        db.execute(select(PricingPolicyVersion).order_by(PricingPolicyVersion.created_at))
        .scalars()
        .all()
    )
    assert rows == [first, second]
    assert rows[0].status == "retired"
    assert rows[0].effective_until == rows[1].effective_from
    assert rows[1].config_digest == pricing_digest(policy("v2", 300))


def test_publish_refuses_same_version(db):
    publish_policy(
        db, document=policy("v1", 200), product_id="youtab", actor_user_id="owner", reason="initial"
    )
    db.commit()
    with pytest.raises(PricingPublishError):
        publish_policy(
            db,
            document=policy("v1", 300),
            product_id="youtab",
            actor_user_id="owner",
            reason="bad",
        )
    db.rollback()
