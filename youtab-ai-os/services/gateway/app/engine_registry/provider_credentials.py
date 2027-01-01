"""Server-only encrypted credentials for Owner-added providers.

The existing MFA encryption root is domain-separated so a provider token can
never be interpreted as a TOTP token. Rotation of that root requires rewrapping
both stores before changing the environment value.
"""

from __future__ import annotations

import base64
import binascii
import os

from app.core.settings import get_settings
from app.db.database import CommerceAdminSessionLocal, SessionLocal
from app.db.provider_credential_models import ProviderCredential
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError


class ProviderCredentialError(RuntimeError):
    """A credential operation failed without exposing secret material."""


def _writer_session():
    settings = get_settings()
    if settings.is_production:
        try:
            configured = (
                settings.commerce_admin_database_url
                and settings.db_commerce_admin_role
                and make_url(settings.commerce_admin_database_url).username
                == settings.db_commerce_admin_role
            )
        except ArgumentError:
            configured = False
        if not configured:
            raise ProviderCredentialError("provider credential writer unavailable")
    return CommerceAdminSessionLocal()


def _cipher() -> Fernet:
    root = os.environ.get("MFA_ENCRYPTION_KEY", "")
    try:
        material = base64.b64decode(root, altchars=b"-_", validate=True)
        if len(material) != 32:
            raise ValueError("wrong key length")
        derived = HKDF(
            algorithm=hashes.SHA256(), length=32, salt=None,
            info=b"youtab-provider-credentials-v1",
        ).derive(material)
        return Fernet(base64.urlsafe_b64encode(derived))
    except (ValueError, binascii.Error):
        raise ProviderCredentialError("provider credential encryption unavailable") from None


def store(provider_id: str, token: str) -> None:
    if not token or len(token) > 8192 or any(ord(c) < 33 or ord(c) > 126 for c in token):
        raise ProviderCredentialError("invalid provider credential")
    ciphertext = _cipher().encrypt(token.encode("ascii")).decode("ascii")
    with _writer_session() as db, db.begin():
        dialect = db.get_bind().dialect.name
        if dialect not in {"postgresql", "sqlite"}:
            raise ProviderCredentialError("provider credential store unavailable")
        statement = (pg_insert if dialect == "postgresql" else sqlite_insert)(ProviderCredential).values(
            provider_id=provider_id, ciphertext=ciphertext,
        )
        db.execute(statement.on_conflict_do_update(
            index_elements=[ProviderCredential.provider_id], set_={"ciphertext": ciphertext},
        ))


def remove(provider_id: str) -> None:
    with _writer_session() as db, db.begin():
        record = db.get(ProviderCredential, provider_id)
        if record is not None:
            db.delete(record)


def load(provider_id: str) -> str | None:
    with SessionLocal() as db:
        record = db.get(ProviderCredential, provider_id)
        ciphertext = record.ciphertext if record else None
    if ciphertext is None:
        return None
    try:
        return _cipher().decrypt(ciphertext.encode("ascii")).decode("ascii")
    except (InvalidToken, UnicodeError):
        raise ProviderCredentialError("provider credential decryption unavailable") from None


def present(provider_id: str) -> bool:
    # Decryption also checks that the live encryption root can actually use it.
    return bool(load(provider_id))
