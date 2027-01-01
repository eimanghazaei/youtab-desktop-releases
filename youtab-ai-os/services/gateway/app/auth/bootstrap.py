"""First-boot super_admin bootstrap (Phase 5.0).

Reads ``ADMIN_USERNAME`` + ``ADMIN_PASSWORD`` from env. On every gateway
start, if the platform tenant has no super_admin user yet, create one
with the env credentials. Idempotent — subsequent starts are a no-op.

Two important properties:

1. **No password policy enforcement** for the bootstrap user. The
   operator's first job is to log in and change it. We don't want the
   gateway to refuse to boot because the bootstrap password is "weak"
   — that would brick fresh installs.

2. **Bootstrap super_admin starts with ``must_change_password=False``**.
   Phase 5.0.1 will flip this to True so the operator is forced to
   rotate the env-supplied credential on first login. For Phase 5.0 we
   stay backwards-compatible with the in-memory behaviour.
"""
from __future__ import annotations

import logging
import os
import uuid

from sqlalchemy.orm import Session

from app.auth.passwords import hash_password
from app.db.database import SessionLocal
from app.db.user_models import PLATFORM_TENANT_ID, ROLE_SUPER_ADMIN, User

log = logging.getLogger(__name__)


def ensure_bootstrap_admin() -> None:
    """Create the platform super_admin if one doesn't exist. Idempotent."""
    username = os.getenv("ADMIN_USERNAME", "admin")
    password = os.getenv("ADMIN_PASSWORD")
    if not password:
        log.warning(
            "ADMIN_PASSWORD not set; skipping bootstrap super_admin creation"
        )
        return

    db: Session = SessionLocal()
    try:
        existing = (
            db.query(User)
            .filter(
                User.org_id == PLATFORM_TENANT_ID,
                User.username == username,
            )
            .first()
        )
        if existing is not None:
            # Rotate the password hash if the env password has changed
            # (operator changed ADMIN_PASSWORD between deploys). Cheap,
            # idempotent, and matches the legacy in-memory behaviour.
            from app.auth.passwords import verify_password
            if not verify_password(password, existing.hashed_password):
                existing.hashed_password = hash_password(password)
                db.commit()
                log.info(
                    "bootstrap super_admin password updated from env username=%s",
                    username,
                )
            return

        user = User(
            id=str(uuid.uuid4()),
            org_id=PLATFORM_TENANT_ID,
            username=username,
            email=os.getenv("ADMIN_EMAIL"),
            hashed_password=hash_password(password),
            role=ROLE_SUPER_ADMIN,
            active=True,
            must_change_password=False,
            email_verified=True,
        )
        db.add(user)
        from app.office.provisioning_service import provision_private_workspace

        provision_private_workspace(
            db,
            user=user,
            source="bootstrap_admin_creation",
            correlation_ref=f"correlation:bootstrap-admin:{user.id}",
        )
        db.commit()
        log.info(
            "bootstrap super_admin created username=%s tenant=%s",
            username,
            PLATFORM_TENANT_ID,
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("bootstrap admin creation failed: %s", exc)
        db.rollback()
    finally:
        db.close()
