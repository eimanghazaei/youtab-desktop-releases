"""Real-process and real-PostgreSQL proof for separated Learning authority.

The unit transport tests, PostgreSQL ACL tests, and Compose topology tests prove
different pieces.  This module composes them: actual Uvicorn authority
processes authenticate requests from a separate Gateway process, connect with
the production dedicated login roles, commit durable rows, and rotate their
process-bound replay generation after SIGKILL.
"""

from __future__ import annotations

import base64
import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.db.learning_adoption_models import LearningCandidate
from app.db.principal_context import DatabasePrincipalContext, apply_database_principal
from app.learning_authority.internal_transport import (
    AUTHORITY_PATH_PREFIX,
    canonical_body,
    request_signature,
)
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import Session

from .conftest import (
    DIGEST_A,
    DIGEST_B,
    DIGEST_C,
    DIGEST_D,
    MIGRATION,
    SEQUENCE_MIGRATION,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
GATEWAY_ROOT = REPO_ROOT / "services" / "gateway"
GATEWAY_PROCESS = Path(__file__).with_name("_learning_authority_gateway_process.py")
PRODUCER_KEY = "process-proof-producer-key-00000000000000000001"
VERIFIER_KEY = "process-proof-verifier-key-00000000000000000001"
ROLE_PASSWORDS = {
    "youtab_learning_adoption": "ci-learning-adoption-password-42",
    "youtab_learning_producer": "ci-learning-producer-password-42",
    "youtab_learning_verifier": "ci-learning-verifier-password-42",
}
PUBLIC_KEYRING = json.dumps(
    {"process-proof-v1": base64.b64encode(bytes(range(32))).decode("ascii")},
    separators=(",", ":"),
)


@dataclass(frozen=True)
class ProcessDatabase:
    admin_url: str
    database: str
    runtime_url: str
    adoption_url: str
    producer_url: str
    verifier_url: str


@dataclass
class AuthorityProcess:
    role: str
    port: int
    process: subprocess.Popen[str]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self, *, sigkill: bool = False) -> None:
        if self.process.poll() is not None:
            return
        if sigkill:
            self.process.kill()
        else:
            self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)

    def diagnostics(self) -> str:
        if self.process.poll() is None:
            return "process is still running"
        stdout, stderr = self.process.communicate(timeout=2)
        return (
            f"returncode={self.process.returncode} stdout={stdout[-2000:]} stderr={stderr[-4000:]}"
        )


def _role_url(admin_url: str, *, role: str, password: str) -> str:
    parsed = make_url(admin_url)
    return parsed.set(username=role, password=password).render_as_string(hide_password=False)


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _minimal_environment() -> dict[str, str]:
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(GATEWAY_ROOT),
        "PYTHONUNBUFFERED": "1",
    }
    for name in ("LANG", "LC_ALL", "SYSTEMROOT"):
        if os.environ.get(name):
            environment[name] = os.environ[name]
    return environment


def _provision_role(
    *, admin_url: str, database: str, role: str, role_url: str, password: str
) -> None:
    helper = {
        "youtab_learning_adoption": "provision_learning_adoption_role.py",
        "youtab_learning_producer": "provision_learning_producer_role.py",
        "youtab_learning_verifier": "provision_learning_verifier_role.py",
    }[role]
    prefix = role.removeprefix("youtab_learning_").upper()
    environment = _minimal_environment() | {
        "DATABASE_URL": admin_url,
        f"LEARNING_{prefix}_DATABASE_URL": role_url,
        f"LEARNING_{prefix}_PASSWORD": password,
    }
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "ops" / helper),
            "--apply",
            "--expected-database",
            database,
        ],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(scope="module")
def authority_process_database(postgres_url: str) -> ProcessDatabase:
    """Build the authority schema and production login roles in disposable PG."""

    control_url = make_url(postgres_url)
    assert control_url.database
    database_name = f"learning_process_{uuid.uuid4().hex[:12]}"
    control = sa.create_engine(postgres_url, isolation_level="AUTOCOMMIT")
    with control.connect() as connection:
        quoted_database = connection.dialect.identifier_preparer.quote_identifier(database_name)
        connection.exec_driver_sql(f"CREATE DATABASE {quoted_database}")
    process_admin_url = control_url.set(database=database_name).render_as_string(
        hide_password=False
    )
    engine = sa.create_engine(process_admin_url, pool_pre_ping=True)
    with engine.begin() as connection:
        connection.execute(sa.text("CREATE EXTENSION IF NOT EXISTS vector"))
        context = MigrationContext.configure(connection)
        previous = MIGRATION.op
        previous_sequence = SEQUENCE_MIGRATION.op
        MIGRATION.op = Operations(context)
        SEQUENCE_MIGRATION.op = Operations(context)
        try:
            MIGRATION.upgrade()
            SEQUENCE_MIGRATION.upgrade()
        finally:
            MIGRATION.op = previous
            SEQUENCE_MIGRATION.op = previous_sequence

    role_urls = {
        role: _role_url(process_admin_url, role=role, password=password)
        for role, password in ROLE_PASSWORDS.items()
    }
    for role in (
        "youtab_learning_adoption",
        "youtab_learning_producer",
        "youtab_learning_verifier",
    ):
        _provision_role(
            admin_url=process_admin_url,
            database=database_name,
            role=role,
            role_url=role_urls[role],
            password=ROLE_PASSWORDS[role],
        )

    runtime_role = f"learning_process_runtime_{uuid.uuid4().hex[:10]}"
    runtime_password = "process-proof-runtime-password-0000000001"
    with engine.begin() as connection:
        quoted_role = connection.dialect.identifier_preparer.quote_identifier(runtime_role)
        quoted_database = connection.dialect.identifier_preparer.quote_identifier(database_name)
        connection.exec_driver_sql(
            f"CREATE ROLE {quoted_role} LOGIN NOINHERIT NOSUPERUSER NOCREATEDB "
            "NOCREATEROLE NOREPLICATION NOBYPASSRLS"
        )
        connection.execute(
            sa.text(f"ALTER ROLE {quoted_role} PASSWORD :password"),
            {"password": runtime_password},
        )
        connection.exec_driver_sql(f"GRANT CONNECT ON DATABASE {quoted_database} TO {quoted_role}")
        connection.exec_driver_sql(f"GRANT USAGE ON SCHEMA public TO {quoted_role}")
    runtime_url = _role_url(process_admin_url, role=runtime_role, password=runtime_password)
    database = ProcessDatabase(
        admin_url=process_admin_url,
        database=database_name,
        runtime_url=runtime_url,
        adoption_url=role_urls["youtab_learning_adoption"],
        producer_url=role_urls["youtab_learning_producer"],
        verifier_url=role_urls["youtab_learning_verifier"],
    )
    try:
        yield database
    finally:
        engine.dispose()
        with control.connect() as connection:
            connection.execute(
                sa.text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname=:database AND pid <> pg_backend_pid()"
                ),
                {"database": database_name},
            )
            quoted_database = connection.dialect.identifier_preparer.quote_identifier(database_name)
            connection.exec_driver_sql(f"DROP DATABASE {quoted_database}")
            quoted_role = connection.dialect.identifier_preparer.quote_identifier(runtime_role)
            connection.execute(
                sa.text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE usename=:role AND pid <> pg_backend_pid()"
                ),
                {"role": runtime_role},
            )
            connection.exec_driver_sql(f"DROP ROLE {quoted_role}")
        control.dispose()


def _authority_environment(*, role: str, database_url: str) -> dict[str, str]:
    environment = _minimal_environment() | {
        "APP_ENV": "production",
        "YOUTAB_PROCESS_ROLE": role,
        "DATABASE_URL": database_url,
        "LEARNING_EVIDENCE_VERIFY_KEYS": PUBLIC_KEYRING,
    }
    if role == "learning-producer-api":
        environment |= {
            "LEARNING_PRODUCER_DATABASE_URL": database_url,
            "LEARNING_PRODUCER_SERVICE_KEY": PRODUCER_KEY,
        }
    elif role == "learning-verifier-api":
        environment |= {
            "LEARNING_VERIFIER_DATABASE_URL": database_url,
            "LEARNING_VERIFIER_SERVICE_KEY": VERIFIER_KEY,
        }
    else:  # pragma: no cover - closed test harness input
        raise ValueError(role)
    return environment


def _start_authority(*, role: str, database_url: str, port: int | None = None) -> AuthorityProcess:
    selected_port = _free_port() if port is None else port
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.learning_authority.internal_service:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(selected_port),
        ],
        cwd=GATEWAY_ROOT,
        env=_authority_environment(role=role, database_url=database_url),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return AuthorityProcess(role=role, port=selected_port, process=process)


def _wait_for_health(authority: AuthorityProcess, *, expected_status: int) -> dict[str, Any]:
    deadline = time.monotonic() + 15
    last = "no response"
    while time.monotonic() < deadline:
        if authority.process.poll() is not None:
            pytest.fail(f"{authority.role} exited before readiness: {authority.diagnostics()}")
        try:
            response = httpx.get(authority.url + "/health", timeout=2)
            last = f"HTTP {response.status_code}: {response.text}"
            if response.status_code == expected_status:
                decoded = response.json()
                assert isinstance(decoded, dict)
                return decoded
        except httpx.HTTPError as error:
            last = type(error).__name__
        time.sleep(0.05)
    pytest.fail(f"{authority.role} readiness never returned {expected_status}: {last}")


@pytest.fixture()
def authority_cluster(authority_process_database: ProcessDatabase):
    producer = _start_authority(
        role="learning-producer-api", database_url=authority_process_database.producer_url
    )
    verifier = _start_authority(
        role="learning-verifier-api", database_url=authority_process_database.verifier_url
    )
    cluster = {"producer": producer, "verifier": verifier}
    try:
        producer_health = _wait_for_health(producer, expected_status=200)
        verifier_health = _wait_for_health(verifier, expected_status=200)
        assert producer_health["authority"] == "learning-producer-api"
        assert verifier_health["authority"] == "learning-verifier-api"
        yield cluster
    finally:
        for authority in cluster.values():
            authority.stop()


def _gateway_environment(database: ProcessDatabase, cluster: dict[str, AuthorityProcess]) -> dict:
    return _minimal_environment() | {
        "APP_ENV": "local",
        "YOUTAB_PROCESS_ROLE": "gateway",
        "DATABASE_URL": database.runtime_url,
        "LEARNING_ADOPTION_DATABASE_URL": database.adoption_url,
        "LEARNING_PRODUCER_SERVICE_URL": cluster["producer"].url,
        "LEARNING_VERIFIER_SERVICE_URL": cluster["verifier"].url,
        "LEARNING_PRODUCER_SERVICE_KEY": PRODUCER_KEY,
        "LEARNING_VERIFIER_SERVICE_KEY": VERIFIER_KEY,
        "LEARNING_EVIDENCE_VERIFY_KEYS": PUBLIC_KEYRING,
    }


def _gateway_call(
    tmp_path: Path,
    *,
    database: ProcessDatabase,
    cluster: dict[str, AuthorityProcess],
    payload: dict[str, Any],
) -> dict[str, Any]:
    payload_path = tmp_path / f"gateway-{uuid.uuid4().hex}.json"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(GATEWAY_PROCESS), str(payload_path)],
        cwd=GATEWAY_ROOT,
        env=_gateway_environment(database, cluster),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.strip())


def _candidate_payload(suffix: str) -> dict[str, Any]:
    user_id = f"producer-{suffix}"
    candidate_id = f"process-candidate-{suffix}"
    return {
        "operation": "candidates",
        "actor": {
            "user_id": user_id,
            "tenant_id": "process-tenant",
            "role": "super_admin",
            "principal_type": "user",
        },
        "body": {
            "candidate": {
                "candidate_id": candidate_id,
                "tenant_id": "process-tenant",
                "product_id": "simorgh",
                "owner_type": "user",
                "owner_user_id": user_id,
                "owner_project_id": None,
                "owner_agent_id": None,
                "learning_plane": "adapter",
                "candidate_kind": "adapter",
                "artifact_ref": f"artifact://process-proof/{candidate_id}",
                "artifact_digest": DIGEST_A,
                "provenance_digest": DIGEST_B,
                "producer_principal_id": f"user:{user_id}",
                "metadata": {"proof": "real-process-postgresql"},
            },
            "contributions": [
                {
                    "contribution_id": f"process-contribution-{suffix}",
                    "source_kind": "process_test",
                    "source_ref": f"source://process-proof/{suffix}",
                    "source_digest": DIGEST_C,
                    "epistemic_class": "observation",
                    "rights_basis": "test_authority",
                    "consent_ref": None,
                    "authority_ref": f"authority://process-proof/{suffix}",
                    "effective_at": datetime.now(UTC).isoformat(),
                }
            ],
        },
    }


def _evidence_payload(suffix: str, candidate_id: str) -> dict[str, Any]:
    user_id = f"verifier-{suffix}"
    now = datetime.now(UTC)
    return {
        "operation": "evidence",
        "actor": {
            "user_id": user_id,
            "tenant_id": "process-tenant",
            "role": "super_admin",
            "principal_type": "user",
        },
        "body": {
            "evidence": {
                "evidence_id": f"process-evidence-{suffix}",
                "tenant_id": "process-tenant",
                "candidate_id": candidate_id,
                "evidence_type": "process_receipt",
                "epistemic_class": "tool_result",
                "source_ref": f"receipt://process-proof/{suffix}",
                "source_digest": DIGEST_C,
                "issuer_type": "deterministic",
                "issuer_id": f"user:{user_id}",
                "rights_basis": "test_authority",
                "consent_ref": None,
                "evidence_digest": DIGEST_D,
                "observed_at": now.isoformat(),
                "valid_until": (now + timedelta(minutes=5)).isoformat(),
                "detail": {"passed": True, "obligations": ["process-proof"]},
            }
        },
    }


def test_real_process_pg_gateway_uses_dedicated_authorities_and_durable_postconditions(
    authority_process_database: ProcessDatabase,
    authority_cluster: dict[str, AuthorityProcess],
    tmp_path: Path,
) -> None:
    suffix = uuid.uuid4().hex[:12]
    candidate_payload = _candidate_payload(suffix)
    candidate_id = candidate_payload["body"]["candidate"]["candidate_id"]
    candidate = _gateway_call(
        tmp_path,
        database=authority_process_database,
        cluster=authority_cluster,
        payload=candidate_payload,
    )
    evidence_payload = _evidence_payload(suffix, candidate_id)
    evidence = _gateway_call(
        tmp_path,
        database=authority_process_database,
        cluster=authority_cluster,
        payload=evidence_payload,
    )
    assert candidate == {
        "authority_state": "quarantined",
        "object_id": candidate_id,
        "training_started": False,
    }
    assert evidence["object_id"] == evidence_payload["body"]["evidence"]["evidence_id"]

    engine = sa.create_engine(authority_process_database.admin_url)
    with engine.connect() as connection:
        stored = connection.execute(
            sa.text(
                "SELECT artifact_digest, provenance_digest, metadata_json "
                "FROM learning_candidates WHERE candidate_id=:candidate_id"
            ),
            {"candidate_id": candidate_id},
        ).one()
        assert tuple(stored[:2]) == (DIGEST_A, DIGEST_B)
        assert stored.metadata_json == {"proof": "real-process-postgresql"}
        assert (
            connection.scalar(
                sa.text(
                    "SELECT count(*) FROM learning_evidence "
                    "WHERE evidence_id=:evidence_id AND candidate_id=:candidate_id"
                ),
                {
                    "evidence_id": evidence_payload["body"]["evidence"]["evidence_id"],
                    "candidate_id": candidate_id,
                },
            )
            == 1
        )
    engine.dispose()

    for url, expected in (
        (authority_process_database.adoption_url, "youtab_learning_adoption"),
        (authority_process_database.producer_url, "youtab_learning_producer"),
        (authority_process_database.verifier_url, "youtab_learning_verifier"),
    ):
        identity_engine = sa.create_engine(url)
        with identity_engine.connect() as connection:
            assert connection.scalar(sa.text("SELECT current_user")) == expected
        identity_engine.dispose()


def test_verifier_role_requires_and_accepts_transaction_tenant_binding(
    authority_process_database: ProcessDatabase,
    authority_cluster: dict[str, AuthorityProcess],
    tmp_path: Path,
) -> None:
    """Prove the exact RLS precondition used by the production verifier helper."""

    suffix = uuid.uuid4().hex[:12]
    payload = _candidate_payload(suffix)
    candidate_id = payload["body"]["candidate"]["candidate_id"]
    _gateway_call(
        tmp_path,
        database=authority_process_database,
        cluster=authority_cluster,
        payload=payload,
    )

    engine = sa.create_engine(authority_process_database.verifier_url)
    with Session(engine) as session:
        # FORCE RLS must fail closed without an authenticated tenant context.
        assert session.get(LearningCandidate, candidate_id) is None
        session.rollback()

        # A verifier role is not a cross-tenant reader: the wrong authenticated
        # tenant remains unable to observe the producer candidate.
        apply_database_principal(
            session,
            DatabasePrincipalContext(
                tenant_id="other-process-tenant",
                owner_type="user",
                user_id="independent-verifier",
            ),
        )
        assert session.get(LearningCandidate, candidate_id) is None
        session.rollback()

        apply_database_principal(
            session,
            DatabasePrincipalContext(
                tenant_id="process-tenant",
                owner_type="user",
                user_id="independent-verifier",
            ),
        )
        observed = session.get(LearningCandidate, candidate_id)
        assert observed is not None
        assert observed.candidate_id == candidate_id
        assert observed.tenant_id == "process-tenant"
    engine.dispose()


def test_real_process_pg_old_envelope_is_rejected_after_sigkill_and_fresh_request_survives(
    authority_process_database: ProcessDatabase,
    authority_cluster: dict[str, AuthorityProcess],
    tmp_path: Path,
) -> None:
    before_suffix = uuid.uuid4().hex[:12]
    before_payload = _candidate_payload(before_suffix)
    before_id = before_payload["body"]["candidate"]["candidate_id"]
    _gateway_call(
        tmp_path,
        database=authority_process_database,
        cluster=authority_cluster,
        payload=before_payload,
    )

    producer = authority_cluster["producer"]
    producer_health = _wait_for_health(producer, expected_status=200)
    verifier_instance = _wait_for_health(authority_cluster["verifier"], expected_status=200)[
        "authority_instance_id"
    ]
    stale_suffix = uuid.uuid4().hex[:12]
    stale_candidate = _candidate_payload(stale_suffix)
    path = f"{AUTHORITY_PATH_PREFIX}/candidates"
    timestamp = str(int(time.time()))
    stale_body = canonical_body(
        {
            "authority_instance_id": producer_health["authority_instance_id"],
            "request_id": str(uuid.uuid4()),
            "actor": stale_candidate["actor"],
            "body": stale_candidate["body"],
        }
    )
    stale_headers = {
        "content-type": "application/json",
        "x-youtab-authority-audience": "producer",
        "x-youtab-authority-timestamp": timestamp,
        "x-youtab-authority-signature": request_signature(
            key=PRODUCER_KEY,
            audience="producer",
            path=path,
            timestamp=timestamp,
            body=stale_body,
        ),
    }

    old_pid = producer.process.pid
    producer_port = producer.port
    producer.stop(sigkill=True)
    assert producer.process.returncode == -signal.SIGKILL
    replacement = _start_authority(
        role="learning-producer-api",
        database_url=authority_process_database.producer_url,
        port=producer_port,
    )
    authority_cluster["producer"] = replacement
    replacement_health = _wait_for_health(replacement, expected_status=200)
    assert replacement.process.pid != old_pid
    assert replacement_health["authority_instance_id"] != producer_health["authority_instance_id"]

    stale_response = httpx.post(
        replacement.url + path,
        content=stale_body,
        headers=stale_headers,
        timeout=5,
    )
    assert stale_response.status_code == 409
    assert stale_response.json()["detail"] == "learning_authority_instance_changed"

    after_suffix = uuid.uuid4().hex[:12]
    after_payload = _candidate_payload(after_suffix)
    after_id = after_payload["body"]["candidate"]["candidate_id"]
    fresh = _gateway_call(
        tmp_path,
        database=authority_process_database,
        cluster=authority_cluster,
        payload=after_payload,
    )
    assert fresh["object_id"] == after_id
    assert (
        _wait_for_health(authority_cluster["verifier"], expected_status=200)[
            "authority_instance_id"
        ]
        == verifier_instance
    )

    engine = sa.create_engine(authority_process_database.admin_url)
    with engine.connect() as connection:
        durable_ids = set(
            connection.scalars(
                sa.text(
                    "SELECT candidate_id FROM learning_candidates "
                    "WHERE candidate_id = ANY(:candidate_ids)"
                ),
                {
                    "candidate_ids": [
                        before_id,
                        stale_candidate["body"]["candidate"]["candidate_id"],
                        after_id,
                    ]
                },
            )
        )
    engine.dispose()
    assert durable_ids == {before_id, after_id}


def test_real_process_pg_readiness_rejects_unreachable_and_crossed_database_identity(
    authority_process_database: ProcessDatabase,
) -> None:
    parsed = make_url(authority_process_database.producer_url)
    unreachable: URL = parsed.set(host="127.0.0.1", port=1).update_query_dict(
        {"connect_timeout": "1"}
    )
    unavailable = _start_authority(
        role="learning-producer-api",
        database_url=unreachable.render_as_string(hide_password=False),
    )
    try:
        body = _wait_for_health(unavailable, expected_status=503)
        assert body["detail"] == "learning_authority_database_unavailable"
    finally:
        unavailable.stop()

    crossed = _start_authority(
        role="learning-producer-api",
        database_url=authority_process_database.verifier_url,
    )
    try:
        body = _wait_for_health(crossed, expected_status=503)
        assert body["detail"] == "learning_authority_database_identity_invalid"
    finally:
        crossed.stop()

    correct = _start_authority(
        role="learning-producer-api",
        database_url=authority_process_database.producer_url,
    )
    try:
        body = _wait_for_health(correct, expected_status=200)
        assert body["status"] == "ok"
        assert body["authority"] == "learning-producer-api"
    finally:
        correct.stop()
