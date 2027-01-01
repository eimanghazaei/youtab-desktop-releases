from __future__ import annotations

import pytest
from app.agents.tools.models import (
    ToolOutcome,
    ToolOutcomeStatus,
    ToolProvenance,
)
from pydantic import ValidationError


def _provenance(status: ToolOutcomeStatus) -> ToolProvenance:
    return ToolProvenance(
        tool_name="test.read",
        capability="test.read",
        status=status,
        sandbox_profile="restricted_readonly",
        egress_permitted=False,
        scope_key="tenant-001:user-001",
    )


@pytest.mark.parametrize(
    ("executed", "result"),
    [(False, {"model_claim": "success"}), (True, None), (False, None)],
)
def test_ok_tool_receipt_requires_actual_execution_and_typed_result(executed, result) -> None:
    with pytest.raises(ValidationError, match="tool_ok_requires_executed_result"):
        ToolOutcome(
            status=ToolOutcomeStatus.OK,
            executed=executed,
            result=result,
            provenance=_provenance(ToolOutcomeStatus.OK),
        )


def test_non_ok_tool_receipt_cannot_carry_tool_looking_result() -> None:
    with pytest.raises(ValidationError, match="non_ok_tool_outcome_cannot_claim_execution_result"):
        ToolOutcome(
            status=ToolOutcomeStatus.HANDLER_ERROR,
            executed=False,
            result={"tool_result": "success"},
            provenance=_provenance(ToolOutcomeStatus.HANDLER_ERROR),
        )


def test_tool_receipt_rejects_mismatched_provenance_status() -> None:
    with pytest.raises(ValidationError, match="tool_outcome_provenance_status_mismatch"):
        ToolOutcome(
            status=ToolOutcomeStatus.OK,
            executed=True,
            result={"value": "real"},
            provenance=_provenance(ToolOutcomeStatus.DENIED),
        )
