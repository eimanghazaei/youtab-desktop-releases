"""Structural guard: Mollie mutations require live runtime authority."""

from __future__ import annotations

import inspect

from app.agent_call_wallet import mollie_client

EXPECTED_MUTATIONS = {"create_customer", "create_payment"}


def test_central_mutation_registry_is_complete_and_runtime_gated() -> None:
    assert set(mollie_client.MOLLIE_MUTATIONS) == EXPECTED_MUTATIONS
    for name, mutation in mollie_client.MOLLIE_MUTATIONS.items():
        assert mutation is getattr(mollie_client, name)
        assert "authority" in inspect.signature(mutation).parameters
        assert not hasattr(mutation, "__wrapped__"), "must not expose an ungated primitive"
