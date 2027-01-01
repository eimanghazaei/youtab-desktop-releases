"""The customer app mounts billing routes with authentication and PSP guards."""

from app.main import app
from fastapi.testclient import TestClient


def test_main_mounts_customer_billing_routes_with_default_denial():
    paths = app.openapi()["paths"]
    assert "get" in paths["/v1/usage/simorgh/invoices"]
    assert "post" in paths["/v1/usage/simorgh/checkout"]
    assert "post" in paths["/v1/usage/simorgh/webhook/mollie"]
    assert "get" in paths["/v1/usage/simorgh/invoices/{invoice_id}/download"]
    client = TestClient(app)
    assert client.get("/v1/usage/simorgh/invoices").status_code == 401
    assert client.post("/v1/usage/simorgh/checkout", json={
        "amount_minor": 1000, "idempotency_key": "pilot:12345678",
        "price_version_id": "price1", "tax_policy_version_id": "tax1",
        "gross_minor": 1210, "billing_identity": {
            "name": "Test Buyer", "address_line1": "Example Street 10",
            "postal_code": "1000 AA", "city": "Amsterdam",
            "country_code": "NL", "email": "buyer@example.test",
        },
    }).status_code == 401
    assert client.post("/v1/usage/simorgh/webhook/mollie", data={}).status_code in {400, 503}
    assert client.get("/v1/usage/simorgh/invoices/sai_" + "0" * 32 + "/download").status_code == 401
