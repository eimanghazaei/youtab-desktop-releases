"""Pending purchases freeze one account's published tariff and VAT in PostgreSQL."""

import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from app.agent_call_wallet.mollie_client import MolliePayment
from app.commerce.tax_policy import SIMORGH_API_TAX_PRODUCT_ID, active_policy, publish_policy
from app.db.usage_ledger_models import SimorghApiInvoice, SimorghApiPurchase, UsageCreditFunding
from app.usage import purchases
from app.usage import reservation as lifecycle
from app.usage.contracts import UsageRefusalCode, UsageRefused
from pydantic import ValidationError
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError

from .harness import POSTGRES_ONLY, authority_of, new_account
from .test_simorgh_owner_credit_grants import _customer
from .test_simorgh_retail_binding import _publish
from .test_simorgh_retail_credit_hold import _request

pytestmark = POSTGRES_ONLY

IDENTITIES = {
    "buyer_identity": purchases.BillingIdentity(
        name="Test Buyer", address_line1="Example Street 10", postal_code="1000 AA",
        city="Amsterdam", country_code="NL", email="buyer@example.test",
    ),
    "seller_identity": purchases.BillingIdentity(
        name="Test Seller", address_line1="Example Street 20", postal_code="1000 AB",
        city="Amsterdam", country_code="NL", email="seller@example.test",
        vat_id="NL000000000B01", registration_id="12345678",
    ),
}


def _ready(db, monkeypatch):
    authority = authority_of(db)
    _publish(db, authority.entitlement_version_id)
    account = new_account()
    payer = _customer(db, account)
    tax = publish_policy(
        db, product_id=SIMORGH_API_TAX_PRODUCT_ID,
        vat_basis_points=2100, actor_user_id="owner", reason="purchase-test",
    )
    monkeypatch.setattr(purchases, "resolve_authority", lambda db, **kwargs: authority)
    assert active_policy(db, product_id=SIMORGH_API_TAX_PRODUCT_ID).id == tax.id
    return account, payer


def test_pending_purchase_freezes_price_vat_credit_and_replay(db, monkeypatch):
    account, payer = _ready(db, monkeypatch)
    key = f"attempt:{uuid.uuid4().hex}"
    args = {"billing_account_id": account, "payer_user_id": payer.id,
            "amount_minor": 100_000, "idempotency_key": key, **IDENTITIES}
    first, replayed = purchases.stage_purchase(db, **args)
    assert not replayed
    assert (first.currency, first.net_minor, first.vat_minor, first.gross_minor) == (
        "EUR", 100_000, 21_000, 121_000,
    )
    assert first.credit_units == 1_000_000_000
    assert first.commercial_version_id and len(first.commercial_digest) == 64
    assert first.tax_policy_version_id and first.vat_basis_points == 2100
    assert db.scalar(select(func.count()).select_from(UsageCreditFunding)) == 0

    publish_policy(
        db, product_id=SIMORGH_API_TAX_PRODUCT_ID,
        vat_basis_points=729, actor_user_id="owner", reason="changed after intent",
    )
    replay, replayed = purchases.stage_purchase(db, **args)
    assert replayed and replay.id == first.id and replay.vat_minor == 21_000
    with pytest.raises(purchases.PurchaseRefused, match="conflicts"):
        purchases.stage_purchase(db, **(args | {"amount_minor": 200_000}))
    later, replayed = purchases.stage_purchase(
        db, **(args | {"idempotency_key": f"attempt:{uuid.uuid4().hex}"}),
    )
    assert not replayed and later.vat_minor == 7_290
    assert later.tax_policy_version_id != first.tax_policy_version_id
    assert db.scalar(select(func.count()).select_from(UsageCreditFunding)) == 0
    db.rollback()


def test_pending_purchase_denies_foreign_payer_invalid_amount_and_bad_retry(db, monkeypatch):
    account, payer = _ready(db, monkeypatch)
    kwargs = {"billing_account_id": account, "payer_user_id": payer.id,
              "amount_minor": 100, "idempotency_key": "attempt:valid", **IDENTITIES}
    for bad in (0, True, "100", 9_000_000_000_001):
        with pytest.raises(purchases.PurchaseRefused):
            purchases.stage_purchase(db, **(kwargs | {"amount_minor": bad}))
    with pytest.raises(purchases.PurchaseRefused, match="idempotency"):
        purchases.stage_purchase(db, **(kwargs | {"idempotency_key": "short"}))
    with pytest.raises(purchases.PurchaseRefused, match="payer"):
        purchases.stage_purchase(db, **(kwargs | {"billing_account_id": new_account()}))
    assert db.scalar(select(func.count()).select_from(SimorghApiPurchase)) == 0
    db.rollback()


def test_database_refuses_amount_tampering(db, monkeypatch):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=100, idempotency_key="attempt:tamper", **IDENTITIES,
    )
    row.gross_minor -= 1
    with pytest.raises(DBAPIError, match="immutable"):
        db.flush()
    db.rollback()


@pytest.mark.parametrize("changes", [
    {"net_minor": 200, "gross_minor": 242},
    {"billing_account_id": "foreign-account"},
])
def test_database_refuses_compensated_money_or_account_rewrite(db, monkeypatch, changes):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=100, idempotency_key="attempt:frozen", **IDENTITIES,
    )
    original_id = row.id
    with pytest.raises(DBAPIError, match="immutable"):
        db.query(SimorghApiPurchase).filter_by(id=original_id).update(changes)
    db.rollback()


def test_billing_identity_is_required_frozen_and_part_of_retry(db, monkeypatch):
    account, payer = _ready(db, monkeypatch)
    args = {"billing_account_id": account, "payer_user_id": payer.id,
            "amount_minor": 1000, "idempotency_key": "attempt:identity", **IDENTITIES}
    row, _ = purchases.stage_purchase(db, **args)
    assert row.buyer_billing_identity["address_line1"] == "Example Street 10"
    assert row.seller_billing_identity["vat_id"] == "NL000000000B01"
    changed = IDENTITIES["buyer_identity"].model_copy(update={"address_line1": "Other Street 1"})
    with pytest.raises(purchases.PurchaseRefused, match="conflicts"):
        purchases.stage_purchase(db, **(args | {"buyer_identity": changed}))
    with pytest.raises(DBAPIError, match="immutable"):
        db.execute(text("UPDATE simorgh_api_purchases SET buyer_billing_identity = '{}' WHERE id = :id"),
                   {"id": row.id})
    db.rollback()


def test_billing_identity_refuses_controls_and_cross_border(db, monkeypatch):
    with pytest.raises(ValidationError):
        purchases.BillingIdentity(
            name="Bad\nName", address_line1="Example 1", postal_code="1000 AA",
            city="Amsterdam", country_code="NL", email="buyer@example.test",
        )
    account, payer = _ready(db, monkeypatch)
    foreign = IDENTITIES["buyer_identity"].model_copy(update={"country_code": "BE"})
    with pytest.raises(purchases.PurchaseRefused, match="cross-border"):
        purchases.stage_purchase(
            db, billing_account_id=account, payer_user_id=payer.id, amount_minor=1000,
            idempotency_key="attempt:foreign-vat", buyer_identity=foreign,
            seller_identity=IDENTITIES["seller_identity"],
        )
    forged = IDENTITIES["buyer_identity"].model_copy(update={"name": "Bad\nName"})
    with pytest.raises(purchases.PurchaseRefused, match="invalid"):
        purchases.stage_purchase(
            db, billing_account_id=account, payer_user_id=payer.id, amount_minor=1000,
            idempotency_key="attempt:forged-identity", buyer_identity=forged,
            seller_identity=IDENTITIES["seller_identity"],
        )
    assert db.scalar(select(func.count()).select_from(SimorghApiPurchase)) == 0
    db.rollback()


def _payment(row, **changes):
    data = {"payment_id": "tr_ABC123", "status": "paid",
            "amount_cents": row.gross_minor, "currency": row.currency,
            "checkout_url": None,
            "metadata": {"simorgh_purchase_id": row.id,
                         "billing_account_id": row.billing_account_id}}
    return MolliePayment(**(data | changes))


def test_verified_payment_posts_one_receipt_and_replays(db, monkeypatch):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=100_000, idempotency_key="attempt:payment", **IDENTITIES,
    )
    payment = _payment(row)
    paid, replay = purchases.apply_verified_payment(db, payment=payment)
    assert paid.id == row.id and paid.state == "paid" and not replay
    again, replay = purchases.apply_verified_payment(db, payment=payment)
    assert again.id == row.id and replay
    receipt = db.scalar(select(UsageCreditFunding).where(
        UsageCreditFunding.source_ref == "mollie:tr_ABC123",
    ))
    assert receipt.amount_units == row.credit_units
    assert receipt.billing_account_id == account and receipt.source_kind == "verified_payment"
    assert db.scalar(select(func.count()).select_from(UsageCreditFunding)) == 1
    invoice = db.scalar(select(SimorghApiInvoice).where(SimorghApiInvoice.purchase_id == row.id))
    assert invoice.snapshot["number"] == f"SIM-{invoice.number:07d}"
    assert invoice.snapshot["buyer"]["address_line1"] == "Example Street 10"
    assert invoice.snapshot["gross_minor"] == row.gross_minor
    db.rollback()


def test_concurrent_verified_callbacks_post_one_receipt(db, sessions, engine, monkeypatch):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=100_000, idempotency_key="attempt:concurrent-payment", **IDENTITIES,
    )
    payment, purchase_id = _payment(row), row.id
    db.commit()

    def settle():
        with sessions() as session:
            purchase, replayed = purchases.apply_verified_payment(session, payment=payment)
            session.commit()
            return purchase.id, replayed

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(lambda _: settle(), range(2)))
        assert sorted(outcomes) == [(purchase_id, False), (purchase_id, True)]
        assert db.scalar(select(func.count()).select_from(UsageCreditFunding).where(
            UsageCreditFunding.source_ref == "mollie:tr_ABC123",
        )) == 1
        assert db.scalar(select(func.count()).select_from(SimorghApiInvoice).where(
            SimorghApiInvoice.purchase_id == purchase_id,
        )) == 1
    finally:
        db.rollback()
        with engine.begin() as conn:
            conn.execute(text("SET session_replication_role = replica"))
            conn.execute(text("DELETE FROM usage_credit_funding WHERE source_ref = 'mollie:tr_ABC123'"))
            conn.execute(text("DELETE FROM simorgh_api_invoices WHERE purchase_id = :id"), {"id": purchase_id})
            conn.execute(text("DELETE FROM simorgh_api_purchases WHERE id = :id"), {"id": purchase_id})
            conn.execute(text("DELETE FROM commerce_tax_policy_versions WHERE provenance_ref = 'superadmin/owner/purchase-test'"))
            conn.execute(text("SET session_replication_role = origin"))


def test_concurrent_accounts_issue_distinct_sequential_invoices(db, sessions, engine, monkeypatch):
    account_a, payer_a = _ready(db, monkeypatch)
    account_b = new_account()
    payer_b = _customer(db, account_b)
    rows = [
        purchases.stage_purchase(
            db, billing_account_id=account, payer_user_id=payer.id,
            amount_minor=1000, idempotency_key=f"attempt:invoice-{index}", **IDENTITIES,
        )[0]
        for index, (account, payer) in enumerate(((account_a, payer_a), (account_b, payer_b)))
    ]
    ids = [row.id for row in rows]
    payments = [_payment(rows[0], payment_id="tr_INV111"),
                _payment(rows[1], payment_id="tr_INV222")]
    db.commit()

    def settle(payment):
        with sessions() as session:
            purchases.apply_verified_payment(session, payment=payment)
            session.commit()
            return session.scalar(select(SimorghApiInvoice.number).where(
                SimorghApiInvoice.purchase_id == payment.metadata["simorgh_purchase_id"],
            ))

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            numbers = list(pool.map(settle, payments))
        assert sorted(numbers) == [1, 2]
    finally:
        db.rollback()
        with engine.begin() as conn:
            conn.execute(text("SET session_replication_role = replica"))
            conn.execute(text("DELETE FROM usage_credit_funding WHERE source_ref IN "
                              "('mollie:tr_INV111', 'mollie:tr_INV222')"))
            conn.execute(text("DELETE FROM simorgh_api_invoices WHERE purchase_id IN (:a, :b)"),
                         {"a": ids[0], "b": ids[1]})
            conn.execute(text("DELETE FROM simorgh_api_purchases WHERE id IN (:a, :b)"),
                         {"a": ids[0], "b": ids[1]})
            conn.execute(text("DELETE FROM commerce_tax_policy_versions WHERE provenance_ref = 'superadmin/owner/purchase-test'"))
            conn.execute(text("SET session_replication_role = origin"))


@pytest.mark.parametrize("changes", [
    {"status": "open"}, {"amount_cents": 1}, {"currency": "USD"},
    {"metadata": {"simorgh_purchase_id": "sap_" + "0" * 32,
                  "billing_account_id": "foreign"}},
])
def test_unverified_or_mismatched_payment_never_funds(db, monkeypatch, changes):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=100_000, idempotency_key="attempt:negative", **IDENTITIES,
    )
    with pytest.raises(purchases.PurchaseRefused):
        purchases.apply_verified_payment(db, payment=_payment(row, **changes))
    assert db.scalar(select(func.count()).select_from(UsageCreditFunding)) == 0
    db.rollback()


@pytest.mark.parametrize("reversal", ["refunded_cents", "charged_back_cents"])
def test_reversed_payment_is_frozen_without_new_funding(db, monkeypatch, reversal):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=100_000, idempotency_key="attempt:reversal", **IDENTITIES,
    )
    reversed_row, _ = purchases.apply_verified_payment(
        db, payment=_payment(row, **{reversal: 100}),
    )
    assert reversed_row.state == "refunded"
    assert db.scalar(select(func.count()).select_from(UsageCreditFunding)) == 0
    with pytest.raises(purchases.PurchaseRefused):
        purchases.apply_verified_payment(db, payment=_payment(row))
    db.rollback()


def test_reversal_after_paid_keeps_receipt_for_reconciliation(db, monkeypatch):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=100_000, idempotency_key="attempt:paid-reversal", **IDENTITIES,
    )
    purchases.apply_verified_payment(db, payment=_payment(row))
    reversed_row, _ = purchases.apply_verified_payment(
        db, payment=_payment(row, refunded_cents=100),
    )
    assert reversed_row.state == "refunded"
    assert db.scalar(select(func.count()).select_from(UsageCreditFunding)) == 1
    with pytest.raises(UsageRefused) as refused:
        lifecycle.reserve(
            db, **_request(db, account, authority_of(db)),
            retail_required=True, retail_code_only=True,
        )
    assert refused.value.code is UsageRefusalCode.GOVERNANCE_UNAVAILABLE
    db.rollback()


def test_reversal_observation_retains_exact_provider_amounts(db, monkeypatch):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=100_000, idempotency_key="attempt:measured-reversal", **IDENTITIES,
    )
    purchases.apply_verified_payment(db, payment=_payment(row))
    reversed_row, replay = purchases.apply_verified_payment(
        db, payment=_payment(row, refunded_cents=100, charged_back_cents=200),
    )
    assert not replay
    assert (reversed_row.refunded_minor, reversed_row.charged_back_minor) == (100, 200)
    assert reversed_row.reversal_observed_at is not None
    first_observed = reversed_row.reversal_observed_at
    db.flush()
    db.expire_all()
    persisted = db.get(SimorghApiPurchase, row.id)
    assert (persisted.refunded_minor, persisted.charged_back_minor) == (100, 200)
    repeated, _ = purchases.apply_verified_payment(
        db, payment=_payment(row, refunded_cents=100, charged_back_cents=200),
    )
    assert repeated.reversal_observed_at == first_observed
    increased, _ = purchases.apply_verified_payment(
        db, payment=_payment(row, refunded_cents=150, charged_back_cents=200),
    )
    assert increased.refunded_minor == 150 and increased.reversal_observed_at > first_observed
    for bad in (75, -1, True, "150", row.gross_minor + 1):
        with pytest.raises(purchases.PurchaseRefused, match="reversal evidence"):
            purchases.apply_verified_payment(db, payment=_payment(
                row, refunded_cents=bad, charged_back_cents=200,
            ))
    with pytest.raises(DBAPIError, match="immutable"):
        db.execute(text(
            "UPDATE simorgh_api_purchases SET refunded_minor = refunded_minor - 1 WHERE id = :id"
        ), {"id": row.id})
    db.rollback()


@pytest.mark.parametrize(("sql", "reason"), [
    ("SET refunded_minor = refunded_minor + 1", "immutable"),
    ("SET state = 'paid'", "immutable"),
    ("SET refunded_minor = gross_minor + 1, reversal_observed_at = clock_timestamp()",
     "ck_simorgh_purchase_reversal_bounds"),
])
def test_purchase_reversal_amount_cannot_be_rewritten_without_new_observation(
    db, monkeypatch, sql, reason,
):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=100_000, idempotency_key="attempt:reversal-sql", **IDENTITIES,
    )
    purchases.apply_verified_payment(db, payment=_payment(row))
    purchases.apply_verified_payment(db, payment=_payment(row, refunded_cents=100))
    db.flush()
    with pytest.raises(DBAPIError, match=reason):
        db.execute(text("UPDATE simorgh_api_purchases " + sql + " WHERE id = :id"), {"id": row.id})
    db.rollback()


@pytest.mark.parametrize("paid_first", [False, True])
def test_reversal_refuses_new_top_up_and_retry_but_not_foreign_account(
    db, monkeypatch, paid_first,
):
    account, payer = _ready(db, monkeypatch)
    args = {"billing_account_id": account, "payer_user_id": payer.id,
            "amount_minor": 100_000, "idempotency_key": "attempt:reversed-top-up", **IDENTITIES}
    row, _ = purchases.stage_purchase(db, **args)
    if paid_first:
        purchases.apply_verified_payment(db, payment=_payment(row))
    purchases.apply_verified_payment(db, payment=_payment(row, refunded_cents=100))

    with pytest.raises(purchases.PurchaseRefused, match="reconciliation"):
        purchases.stage_purchase(db, **args)
    with pytest.raises(purchases.PurchaseRefused, match="reconciliation"):
        purchases.stage_purchase(db, **(args | {"idempotency_key": "attempt:another-top-up"}))
    assert db.scalar(select(func.count()).select_from(SimorghApiPurchase).where(
        SimorghApiPurchase.billing_account_id == account,
    )) == 1

    foreign = new_account()
    foreign_payer = _customer(db, foreign)
    foreign_row, replay = purchases.stage_purchase(db, **(
        args | {"billing_account_id": foreign, "payer_user_id": foreign_payer.id,
                "idempotency_key": "attempt:foreign-top-up"}
    ))
    assert not replay and foreign_row.state == "pending"
    db.rollback()


def test_paid_receipt_freezes_if_provider_later_disagrees(db, monkeypatch):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=100_000, idempotency_key="attempt:provider-disagrees", **IDENTITIES,
    )
    purchases.apply_verified_payment(db, payment=_payment(row))
    reversed_row, replay = purchases.apply_verified_payment(
        db, payment=_payment(row, status="failed"),
    )
    assert not replay and reversed_row.state == "refunded"
    assert db.scalar(select(func.count()).select_from(UsageCreditFunding)) == 1
    db.rollback()


def test_invoice_snapshot_refuses_direct_sql_rewrite(db, monkeypatch):
    account, payer = _ready(db, monkeypatch)
    row, _ = purchases.stage_purchase(
        db, billing_account_id=account, payer_user_id=payer.id,
        amount_minor=100_000, idempotency_key="attempt:invoice-frozen", **IDENTITIES,
    )
    purchases.apply_verified_payment(db, payment=_payment(row))
    invoice = db.scalar(select(SimorghApiInvoice).where(SimorghApiInvoice.purchase_id == row.id))
    assert invoice.snapshot["tax_policy_version_id"] == row.tax_policy_version_id
    assert invoice.snapshot["commercial_digest"] == row.commercial_digest
    assert invoice.snapshot["net_minor"] + invoice.snapshot["vat_minor"] == invoice.snapshot["gross_minor"]
    with pytest.raises(DBAPIError, match="immutable"):
        db.execute(text("UPDATE simorgh_api_invoices SET number = number + 1 WHERE id = :id"),
                   {"id": invoice.id})
    db.rollback()
