"""Auth config — thin facade over the centralised settings module.

The actual values are owned by ``app.core.settings``; this file exists so
that every module that historically imported from ``app.auth.config``
keeps working through the deprecation window.
"""
from __future__ import annotations

from app.core.settings import get_settings

_settings = get_settings()

SECRET_KEY: str = _settings.jwt_secret
ALGORITHM: str = _settings.jwt_algorithm
ACCESS_TOKEN_EXPIRE_MINUTES: int = _settings.jwt_access_token_expires_minutes
