from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from app.learning_authority import routes
from fastapi import HTTPException


def test_mutation_dependency_refuses_missing_dedicated_identity(monkeypatch) -> None:
    monkeypatch.setattr(routes, "LearningAdoptionSessionLocal", None)
    dependency = routes.adoption_db()
    with pytest.raises(HTTPException) as exc:
        next(dependency)
    assert exc.value.status_code == 503
    assert exc.value.detail == "learning_adoption_authority_unavailable"


def test_mutation_dependency_closes_dedicated_session(monkeypatch) -> None:
    session = Mock()
    monkeypatch.setattr(routes, "LearningAdoptionSessionLocal", lambda: session)
    dependency = routes.adoption_db()
    assert next(dependency) is session
    with pytest.raises(StopIteration):
        next(dependency)
    session.close.assert_called_once_with()


def test_verifier_dependency_refuses_missing_dedicated_identity(monkeypatch) -> None:
    monkeypatch.setattr(routes, "LearningVerifierSessionLocal", None)
    dependency = routes.verifier_db()
    with pytest.raises(HTTPException) as exc:
        next(dependency)
    assert exc.value.status_code == 503
    assert exc.value.detail == "learning_verifier_authority_unavailable"


def test_verifier_dependency_closes_dedicated_session(monkeypatch) -> None:
    session = Mock()
    monkeypatch.setattr(routes, "LearningVerifierSessionLocal", lambda: session)
    dependency = routes.verifier_db()
    assert next(dependency) is session
    with pytest.raises(StopIteration):
        next(dependency)
    session.close.assert_called_once_with()


def test_producer_dependency_refuses_missing_dedicated_identity(monkeypatch) -> None:
    monkeypatch.setattr(routes, "LearningProducerSessionLocal", None)
    dependency = routes.producer_db()
    with pytest.raises(HTTPException) as exc:
        next(dependency)
    assert exc.value.status_code == 503
    assert exc.value.detail == "learning_producer_authority_unavailable"


def test_producer_dependency_closes_dedicated_session(monkeypatch) -> None:
    session = Mock()
    monkeypatch.setattr(routes, "LearningProducerSessionLocal", lambda: session)
    dependency = routes.producer_db()
    assert next(dependency) is session
    with pytest.raises(StopIteration):
        next(dependency)
    session.close.assert_called_once_with()


def test_gateway_and_verifier_processes_cannot_construct_both_privileged_sessions() -> None:
    database_source = (Path(__file__).resolve().parents[2] / "app/db/database.py").read_text(
        encoding="utf-8"
    )
    assert '_settings.process_role == "gateway"' in database_source
    assert '"learning-verifier-api"' in database_source
    assert '"learning-producer-api"' in database_source

    compose = yaml.safe_load(
        (Path(__file__).resolve().parents[4] / "docker-compose.production.yml").read_text(
            encoding="utf-8"
        )
    )
    gateway = compose["services"]["gateway-api"]["environment"]
    producer = compose["services"]["learning-producer-authority"]["environment"]
    verifier = compose["services"]["learning-verifier-authority"]["environment"]
    assert "LEARNING_ADOPTION_DATABASE_URL" in gateway
    assert "LEARNING_VERIFIER_DATABASE_URL" not in gateway
    assert "LEARNING_EVIDENCE_SIGNING_KEYS" not in gateway
    assert "LEARNING_VERIFIER_DATABASE_URL" in verifier
    assert "LEARNING_ADOPTION_DATABASE_URL" not in verifier
    assert "LEARNING_EVIDENCE_SIGNING_KEYS" not in verifier
    assert "LEARNING_PRODUCER_DATABASE_URL" not in gateway
    assert "LEARNING_PRODUCER_DATABASE_URL" not in verifier
    assert "LEARNING_PRODUCER_DATABASE_URL" in producer
    assert "LEARNING_VERIFIER_DATABASE_URL" not in producer
    assert "LEARNING_ADOPTION_DATABASE_URL" not in producer
    assert "LEARNING_EVIDENCE_SIGNING_KEYS" not in producer
