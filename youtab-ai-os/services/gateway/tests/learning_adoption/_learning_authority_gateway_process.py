"""Separate Gateway process used by the real Learning authority proof.

This is intentionally a thin caller around the production route functions. It
does not replace either authority with an in-process TestClient: importing the
Gateway under ``YOUTAB_PROCESS_ROLE=gateway`` removes producer/verifier session
factories, so both mutations must cross the authenticated HTTP transport and
then pass the Gateway's adoption-role durable postcondition.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from app.learning_authority import routes
from app.learning_authority.schemas import CandidateIntakeBody, EvidenceBody


def execute(payload: dict[str, Any]) -> dict[str, Any]:
    operation = payload["operation"]
    actor = payload["actor"]
    if operation == "candidates":
        result = routes.register_candidate(
            CandidateIntakeBody.model_validate(payload["body"]),
            actor=actor,
            _step_up=None,
            session=None,
        )
    elif operation == "evidence":
        result = routes.record_evidence(
            EvidenceBody.model_validate(payload["body"]),
            actor=actor,
            _step_up=None,
            session=None,
        )
    else:
        raise ValueError(f"unsupported process-proof operation: {operation}")
    return result.model_dump(mode="json")


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: _learning_authority_gateway_process.py PAYLOAD.json")
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(execute(payload), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
