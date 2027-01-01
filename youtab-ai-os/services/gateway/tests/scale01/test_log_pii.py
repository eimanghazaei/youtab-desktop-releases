"""SCALE-01 (BN-08) no-raw-user_id-in-logs regression tests.

One behavioral test (write_log correlates via opaque request_id, not user_id) and
one AST source-guard pinning the chat_completion call site so the raw user_id
cannot be reintroduced into the operational file log. The separate
write_audit_log compliance trail is intentionally NOT covered — it deliberately
retains user_id.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import app.observability.logger as logger_mod

GATEWAY_ROOT = Path(__file__).resolve().parents[2]
MAIN_PY = GATEWAY_ROOT / "app" / "main.py"


def test_write_log_correlates_via_opaque_request_id(tmp_path, monkeypatch):
    log_file = tmp_path / "platform.log"
    monkeypatch.setattr(logger_mod, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(logger_mod, "LOG_FILE", str(log_file))
    monkeypatch.setattr(logger_mod, "_logs_dir_ensured", False)

    logger_mod.write_log(level="INFO", event="chat_completion", details={"message_recorded": False})

    line = json.loads(log_file.read_text().strip().splitlines()[-1])
    assert "request_id" in line  # opaque correlation is always present
    assert "user_id" not in line["details"]
    # The whole record must not carry a raw user_id anywhere.
    assert "user_id" not in json.dumps(line)


def _chat_completion_write_log_details_keys() -> set[str]:
    """Return the literal keys of the details dict passed to the
    write_log(event="chat_completion", ...) call in main.py, via AST."""
    tree = ast.parse(MAIN_PY.read_text())
    found: set[str] | None = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        if name != "write_log":
            continue
        kwargs = {kw.arg: kw.value for kw in node.keywords}
        event = kwargs.get("event")
        if isinstance(event, ast.Constant) and event.value == "chat_completion":
            details = kwargs.get("details")
            if isinstance(details, ast.Dict):
                found = {
                    k.value
                    for k in details.keys
                    if isinstance(k, ast.Constant) and isinstance(k.value, str)
                }
    return found if found is not None else set()


def test_chat_completion_log_site_has_no_raw_user_id():
    keys = _chat_completion_write_log_details_keys()
    assert keys, "chat_completion write_log call site not found (guard is stale)"
    assert (
        "user_id" not in keys
    ), "raw user_id must not be logged to the operational file log (BN-08)"
    for forbidden in ("email", "phone", "tenant_id", "prompt", "message"):
        assert forbidden not in keys


def test_write_audit_log_still_present_untouched():
    # Defensive: SCALE-01 must NOT have removed the compliance audit trail.
    src = MAIN_PY.read_text()
    assert "write_audit_log(" in src
