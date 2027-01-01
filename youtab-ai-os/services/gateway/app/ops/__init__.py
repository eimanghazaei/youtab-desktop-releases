"""Operational subsystems that are not part of the request path.

Nothing here is imported by ``app.main``. These modules are executed by
operators and by CI — provisioning, reconciliation, preflight verification —
and they must stay importable with no side effects beyond reading settings.
"""
