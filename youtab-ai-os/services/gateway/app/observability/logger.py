import json
import os

from datetime import datetime

from app.core.settings import get_settings
from app.observability.request_context import (
    get_request_id
)

# LOG_DIR is now config-driven via settings.py per ADR 0003 (the centralised
# settings module is the only place that reads env vars for operationally-
# sensitive values). The ``os.makedirs`` call is deferred to first-write to
# keep module import side-effect-free — see
# ``docs/progress/PHASE_C_ANALYSIS_B_LOGDIR_INVESTIGATION.md`` Option D for
# rationale. Closes Issue #26 (A05 + A04). PR #24 was the surfacing event.
_settings = get_settings()
LOG_DIR = _settings.log_dir
LOG_FILE = f"{LOG_DIR}/platform.log"
_logs_dir_ensured = False


def write_log(level: str, event: str, details: dict):

    global _logs_dir_ensured
    if not _logs_dir_ensured:
        os.makedirs(LOG_DIR, exist_ok=True)
        _logs_dir_ensured = True

    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "level": level,
        "event": event,
        "request_id": get_request_id(),
        "details": details
    }

    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(log_entry) + "\n")
