import pytest
from app.agent_call_wallet.tariff import TariffNotConfigured, active_tariff
from app.db.agent_call_wallet_models import AgentCallPricing


def test_agent_call_tariff_money_fields_have_no_orm_or_database_defaults() -> None:
    for name in (
        "commission_percent",
        "min_topup_cents",
        "min_call_balance_cents",
        "max_topup_cents",
        "vat_percent",
    ):
        column = AgentCallPricing.__table__.c[name]
        assert column.default is None, name
        assert column.server_default is None, name


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("commission_percent", None),
        ("commission_percent", 101),
        ("vat_percent", -1),
        ("vat_percent", 101),
        ("currency", None),
        ("currency", "USD"),
    ],
)
def test_corrupt_tariff_values_fail_closed_instead_of_being_clamped_or_defaulted(
    field, value
) -> None:
    row = AgentCallPricing(
        id="bad",
        price_cents_per_minute=100,
        commission_percent=30,
        min_topup_cents=1000,
        min_call_balance_cents=100,
        max_topup_cents=50000,
        vat_percent=21,
        currency="EUR",
        active=True,
    )
    setattr(row, field, value)

    class _Query:
        def filter(self, *_args):
            return self

        def order_by(self, *_args):
            return self

        def first(self):
            return row

    class _Db:
        def query(self, *_args):
            return _Query()

    with pytest.raises(TariffNotConfigured):
        active_tariff(_Db())
