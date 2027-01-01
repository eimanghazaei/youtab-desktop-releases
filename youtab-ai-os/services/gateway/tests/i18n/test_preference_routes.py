"""Contracts for the HTTP surfaces that read and set a language preference.

Rules 1 and 2 of the resolver rank a stored preference above anything inferred
from the message. Both were unreachable before this wiring: the columns existed
but no endpoint wrote them, so a user could not state a choice at all and every
turn fell through to detection.

Persistence itself needs a database and is exercised by the DB-backed suites.
What is pinned here is everything decided *before* the write — validation,
precedence and the shape a client is handed back — because those are what the
picker and the phone paths depend on, and they are decidable without one.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from app.auth.dependencies import get_current_user, get_current_user_row
from app.i18n.languages import DEFAULT_LANGUAGE
from app.i18n.routes import router as i18n_router
from app.voice.routes import router as voice_router
from fastapi import FastAPI
from fastapi.testclient import TestClient

FA = "fa-IR"
NL = "nl-NL"


def _client(router, *, language: str | None = None) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "u1",
        "username": "u1",
        "role": "operator",
        "tenant_id": "t1",
        "language": language,
    }
    # The call endpoint now enforces a fresh DB-backed billable-call permission.
    # These tests exercise language resolution, so use the documented
    # super-admin bypass rather than weakening or bypassing the production gate.
    app.dependency_overrides[get_current_user_row] = lambda: SimpleNamespace(
        role="super_admin", permissions=[]
    )
    return TestClient(app)


# ------------------------------------------------------- profile preference


def test_unset_preference_reports_the_effective_default_and_says_it_is_not_explicit():
    """A picker has to distinguish "Automatic (English)" from a chosen English."""
    body = _client(i18n_router).get("/v1/languages/preference").json()
    assert body["language"] is None
    assert body["preference"] is None
    assert body["effective"] == DEFAULT_LANGUAGE.code
    assert body["is_explicit"] is False


def test_a_stated_preference_is_reported_with_what_a_picker_needs():
    body = _client(i18n_router, language=FA).get("/v1/languages/preference").json()
    assert body["language"] == FA
    assert body["is_explicit"] is True
    assert body["preference"]["native_name"] == "فارسی"
    assert body["preference"]["rtl"] is True


def test_an_unsupported_code_is_refused_and_points_at_the_catalog():
    """Rounding to English here would then be enforced as though chosen."""
    response = _client(i18n_router).put("/v1/languages/preference", json={"language": "en-GG"})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["type_slug"] == "language-not-supported"
    assert "/v1/languages" in detail["detail"]


# ------------------------------------------------------------- voice calls


@pytest.fixture
def placed(monkeypatch):
    """Capture what the route decided, without dialling anything."""
    captured: dict = {}

    def _fake_place_call(**kwargs):
        captured.update(kwargs)
        return {"call_id": "c1", "status": "completed"}

    monkeypatch.setattr("app.voice.routes.place_call", _fake_place_call)
    return captured


def _call(client, **overrides):
    payload = {"to_number": "+31612345678", "message": "Hello there", **overrides}
    return client.post("/v1/voice/calls", json=payload)


def test_a_call_follows_the_callers_stored_preference(placed):
    """The gap this closes: a Persian user's call used to dial out in English."""
    assert _call(_client(voice_router, language=FA)).status_code == 200
    assert placed["language"] == FA
    assert placed["voice_id"] == "youtab_warm_female_fa"


def test_a_stated_request_language_outranks_the_stored_preference(placed):
    """ "This particular call is in Dutch" must beat the general setting."""
    _call(_client(voice_router, language=FA), language=NL)
    assert placed["language"] == NL
    assert placed["voice_id"] == "youtab_warm_female_nl"


def test_the_message_decides_when_nobody_has_stated_anything(placed):
    """A Persian script is spoken in Persian even with no preference set."""
    _call(_client(voice_router), message="سلام، حال شما چطور است؟")
    assert placed["language"] == FA


def test_a_call_with_no_signal_at_all_falls_back_to_the_platform_default(placed):
    _call(_client(voice_router), message="12345")
    assert placed["language"] == DEFAULT_LANGUAGE.code
    assert placed["voice_id"] == DEFAULT_LANGUAGE.tts_voice_default


def test_an_explicitly_chosen_voice_is_never_overridden(placed):
    """Voice follows language only when the caller did not pick one."""
    _call(_client(voice_router, language=FA), voice_id="youtab_male_en")
    assert placed["voice_id"] == "youtab_male_en"
    assert placed["language"] == FA


def test_an_unsupported_request_language_is_refused_before_dialling(placed):
    response = _call(_client(voice_router), language="en-GG")
    assert response.status_code == 422
    assert not placed, "a rejected request must not reach the provider"
