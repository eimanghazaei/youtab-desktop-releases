"""Full-dependency execution proof for the production Learning canary helpers."""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives import serialization

ROOT = Path(__file__).resolve().parents[4]
BOOTSTRAP = ROOT / "scripts" / "ops" / "run_python_deploy_helper.py"
PRODUCER = ROOT / "scripts" / "ops" / "production_learning_candidate_producer.py"
VERIFIER = ROOT / "scripts" / "ops" / "production_learning_evidence_verifier.py"
ADOPTION_PROBE = ROOT / "scripts" / "ops" / "production_learning_adoption_probe.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _NoDatabaseUseSession:
    """A sentinel: cross-tenant rejection must precede all DB interaction."""

    def __getattr__(self, name: str):
        raise AssertionError(f"database access before tenant denial: {name}")


def _cross_tenant_revoke_body() -> dict[str, object]:
    return {
        "event_id": "wp13-probe-cross-tenant-" + "a" * 32,
        "binding": {
            "tenant_id": "platform",
            "product_id": "simorgh",
            "learning_plane": "adapter",
            "binding_key": "wp13-production-deployment-canary",
        },
        "expected_generation": 1,
        "idempotency_key": "wp13-probe-cross-tenant-" + "b" * 32,
        "reason": "prove cross-tenant super-admin denial",
    }


def test_adoption_probe_denies_cross_tenant_super_admin_at_http_boundary() -> None:
    module = _load("production_learning_adoption_probe_http_denial", ADOPTION_PROBE)

    module._prove_cross_tenant_super_admin_denial_via_asgi(
        actor={
            "user_id": "deployment-probe-outsider",
            "tenant_id": "outside-tenant",
            "role": "super_admin",
            "principal_type": "agent",
        },
        body=_cross_tenant_revoke_body(),
        session=_NoDatabaseUseSession(),
    )

    assert module._success_report("a" * 32, cross_tenant_http_denial=True) == {
        "ok": True,
        "attestation_nonce": "a" * 32,
        "cross_tenant_http_denial": True,
    }


def test_adoption_probe_success_contract_requires_cross_tenant_http_proof() -> None:
    module = _load("production_learning_adoption_probe_success_contract", ADOPTION_PROBE)

    with pytest.raises(module.ProbeFailure, match="^cross_tenant_http_denial_not_proved$"):
        module._success_report("a" * 32, cross_tenant_http_denial=False)


@pytest.mark.parametrize(
    ("actor_override", "expected_reason"),
    [
        ({"tenant_id": "platform"}, "cross_tenant_http_denial_wrong_status"),
        ({"role": "viewer"}, "cross_tenant_http_denial_wrong_reason"),
    ],
)
def test_adoption_probe_cross_tenant_http_proof_fails_closed(
    actor_override: dict[str, str], expected_reason: str
) -> None:
    module = _load(
        "production_learning_adoption_probe_http_fail_closed_" + next(iter(actor_override)),
        ADOPTION_PROBE,
    )
    actor = {
        "user_id": "deployment-probe-outsider",
        "tenant_id": "outside-tenant",
        "role": "super_admin",
        "principal_type": "agent",
    }
    actor.update(actor_override)

    with pytest.raises(module.ProbeFailure, match=f"^{expected_reason}$"):
        module._prove_cross_tenant_super_admin_denial_via_asgi(
            actor=actor,
            body=_cross_tenant_revoke_body(),
            session=_NoDatabaseUseSession(),
        )


def test_producer_executes_through_the_running_http_authority(monkeypatch):
    module = _load("production_learning_producer_full_execution", PRODUCER)
    from app.learning_authority import internal_transport

    observed = {}
    monkeypatch.setenv("LEARNING_PRODUCER_SERVICE_URL", "http://candidate-producer-sidecar:8000")
    monkeypatch.setenv("LEARNING_PRODUCER_SERVICE_KEY", "p" * 48)

    def fake_call(**kwargs):
        observed.update(kwargs)
        return {
            "object_id": f"wp13-probe-candidate-{'a' * 32}",
            "authority_state": "quarantined",
        }

    monkeypatch.setattr(internal_transport, "call_internal_authority", fake_call)
    report = module.execute_producer("a" * 32)

    assert report["ok"] is True
    assert observed["service_url"] == "http://candidate-producer-sidecar:8000"
    assert observed["audience"] == "producer"
    assert observed["operation"] == "candidates"
    assert observed["body"]["candidate"]["candidate_id"] == report["candidate_id"]


def test_producer_bootstrap_cli_runs_without_database_authority(tmp_path: Path) -> None:
    """Prove the production bootstrap, CLI, signed HTTP call, and evidence write.

    The production container mounts the candidate at ``/candidate``.  This test
    substitutes only that mount root; it executes the canonical bootstrap's
    exact environment allow-list and runpy hand-off in a clean interpreter.
    A real local HTTP server proves that the helper reaches the signed producer
    transport rather than succeeding through a monkeypatched helper function.
    """

    nonce = "c" * 32
    evidence = tmp_path / "deployment-evidence.txt"
    evidence.touch(mode=0o600)
    observed: dict[str, object] = {}

    class ProducerAuthorityHandler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: object) -> None:
            return

        def _json_response(self, payload: object) -> None:
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            assert self.path == "/health"
            self._json_response(
                {
                    "status": "ok",
                    "authority": "learning-producer-api",
                    "authority_instance_id": "0f43aa42-f192-49ef-b142-a9d23d01d393",
                }
            )

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["content-length"]))
            payload = json.loads(body)
            observed.update(
                {
                    "path": self.path,
                    "body": body,
                    "payload": payload,
                    "audience": self.headers["x-youtab-authority-audience"],
                    "timestamp": self.headers["x-youtab-authority-timestamp"],
                    "signature": self.headers["x-youtab-authority-signature"],
                }
            )
            self._json_response(
                {
                    "object_id": payload["body"]["candidate"]["candidate_id"],
                    "authority_state": "quarantined",
                }
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), ProducerAuthorityHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    # `/candidate` exists only inside the production helper container.  Keep
    # the production bootstrap unchanged and substitute its mount root inside
    # this isolated test process before invoking the real CLI parser.
    program = textwrap.dedent(
        f"""
        import importlib.util
        import sys
        from pathlib import Path

        path = Path({str(BOOTSTRAP)!r})
        spec = importlib.util.spec_from_file_location("clean_deploy_bootstrap", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.CANDIDATE_OPS_DIR = Path({str(PRODUCER.parent)!r})
        raise SystemExit(module.main([
            "--env-stdin",
            "--helper", {str(PRODUCER)!r},
            "--",
            "--nonce", {nonce!r},
            "--evidence", {str(evidence)!r},
        ]))
        """
    )
    service_key = "p" * 48
    helper_environment = {
        "APP_ENV": "production",
        "YOUTAB_PROCESS_ROLE": "learning-producer",
        "LEARNING_PRODUCER_SERVICE_URL": f"http://127.0.0.1:{server.server_port}",
        "LEARNING_PRODUCER_SERVICE_KEY": service_key,
        # Public verification authority is allowed; no private signing root or
        # producer database credential may cross this helper boundary.
        "LEARNING_EVIDENCE_VERIFY_KEYS": json.dumps(
            {"test-v1": base64.b64encode(bytes(range(32))).decode("ascii")}
        ),
    }
    environment = {
        "PATH": os.environ.get("PATH", ""),
    }
    try:
        completed = subprocess.run(
            [sys.executable, "-c", program],
            cwd=ROOT,
            env=environment,
            input="".join(f"{key}={value}\n" for key, value in helper_environment.items()),
            text=True,
            capture_output=True,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)

    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert json.loads(completed.stdout)["candidate_id"] == f"wp13-probe-candidate-{nonce}"
    assert evidence.read_text(encoding="utf-8") == f"learning_canary_producer_nonce={nonce}\n"
    assert observed["path"] == "/internal/learning-authority/candidates"
    assert observed["audience"] == "producer"
    payload = observed["payload"]
    assert isinstance(payload, dict)
    assert payload["actor"]["principal_type"] == "agent"

    from app.learning_authority.internal_transport import verify_request_signature

    signed_body = observed["body"]
    assert isinstance(signed_body, bytes)
    assert verify_request_signature(
        key=service_key,
        audience="producer",
        path=str(observed["path"]),
        timestamp=str(observed["timestamp"]),
        body=signed_body,
        signature=str(observed["signature"]),
    )


def test_verifier_configuration_starts_in_clean_process() -> None:
    """Prove private/public signing authority and the verifier-only role fence."""

    from app.learning_authority.verifier import derive_learning_evidence_signing_key

    root = "verifier-root-purpose-distinct-" + "r" * 40
    public = (
        derive_learning_evidence_signing_key(root)
        .public_key()
        .public_bytes(
            serialization.Encoding.Raw,
            serialization.PublicFormat.Raw,
        )
    )
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(ROOT / "services" / "gateway"),
        "APP_ENV": "production",
        "YOUTAB_PROCESS_ROLE": "learning-verifier",
        "LEARNING_VERIFIER_DATABASE_URL": (
            "postgresql://verifier:verifier-password-purpose-distinct-123456"
            "@postgres:5432/youtab_ai"
        ),
        "LEARNING_VERIFIER_SERVICE_URL": "http://candidate-verifier-sidecar:8000",
        "LEARNING_VERIFIER_SERVICE_KEY": "v" * 48,
        "LEARNING_EVIDENCE_SIGNING_KEYS": json.dumps({"test-v1": root}),
        "LEARNING_EVIDENCE_VERIFY_KEYS": json.dumps(
            {"test-v1": base64.b64encode(public).decode("ascii")}
        ),
    }
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from app.core.settings import get_settings; "
                "from app.learning_authority.verifier import active_verifier_signing_key; "
                "assert active_verifier_signing_key(get_settings())[0] == 'test-v1'"
            ),
        ],
        cwd=ROOT,
        env=environment,
        check=True,
    )


def test_verifier_helper_bootstraps_application_before_database_connect() -> None:
    """Prove image-app discovery without inherited PYTHONPATH or DB success."""

    from app.learning_authority.verifier import derive_learning_evidence_signing_key

    root = "verifier-root-purpose-distinct-" + "s" * 40
    public = (
        derive_learning_evidence_signing_key(root)
        .public_key()
        .public_bytes(
            serialization.Encoding.Raw,
            serialization.PublicFormat.Raw,
        )
    )
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "APP_ENV": "production",
        "YOUTAB_PROCESS_ROLE": "learning-verifier",
        "LEARNING_VERIFIER_DATABASE_URL": (
            "postgresql://verifier:verifier-password-purpose-distinct-123456"
            "@127.0.0.1:9/youtab_ai"
        ),
        "LEARNING_VERIFIER_SERVICE_URL": "http://127.0.0.1:9",
        "LEARNING_VERIFIER_SERVICE_KEY": "v" * 48,
        "LEARNING_EVIDENCE_SIGNING_KEYS": json.dumps({"test-v1": root}),
        "LEARNING_EVIDENCE_VERIFY_KEYS": json.dumps(
            {"test-v1": base64.b64encode(public).decode("ascii")}
        ),
    }
    completed = subprocess.run(
        [
            sys.executable,
            str(VERIFIER),
            "--nonce",
            "d" * 32,
            "--evidence",
            os.devnull,
        ],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 1
    report = json.loads(completed.stdout)
    assert report["reason"] == "internal_verifier_failure:verifier_identity"


def test_verifier_executes_every_mutation_through_running_http_authority(monkeypatch):
    module = _load("production_learning_verifier_full_execution", VERIFIER)
    from app.core import settings as settings_module
    from app.db import database
    from app.learning_authority import internal_transport
    from app.learning_authority import routes as routes_module
    from app.learning_authority import verifier as verifier_module
    from app.learning_authority.contracts import semantic_digest

    nonce = "b" * 32
    candidate_id = f"wp13-probe-candidate-{nonce}"
    artifact_digest = semantic_digest({"canary": nonce, "kind": "non-executable"})
    artifact_ref = f"artifact://wp13-production-canary/{candidate_id}"
    provenance_digest = semantic_digest({"probe": candidate_id, "source": "deployment"})

    class Session:
        def __init__(self):
            self.principal_settings = {}

        def get_bind(self):
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        def execute(self, _statement, parameters=None):
            if parameters is not None:
                self.principal_settings[parameters["name"]] = parameters["value"]
                return SimpleNamespace()
            return SimpleNamespace(scalar_one=lambda: "youtab_learning_verifier")

        def get(self, model, _object_id):
            assert self.principal_settings["youtab.tenant_id"] == "platform"
            assert self.principal_settings["youtab.owner_type"] == "agent"
            assert self.principal_settings["youtab.agent_id"] == "deployment-probe-verifier"
            if model.__name__ == "LearningCandidate":
                return SimpleNamespace(
                    artifact_ref=artifact_ref,
                    artifact_digest=artifact_digest,
                    provenance_digest=provenance_digest,
                    owner_type="agent",
                    owner_agent_id="deployment-probe-producer",
                    producer_principal_id="agent:deployment-probe-producer",
                    candidate_kind="production_probe",
                    metadata_json={
                        "executable": False,
                        "reserved_binding": "wp13-production-deployment-canary",
                    },
                )
            return SimpleNamespace(
                source_digest=artifact_digest,
                rights_basis="deployment_canary_authority",
            )

        def scalar(self, _statement):
            return "grant"

        def close(self):
            return None

    monkeypatch.setenv("LEARNING_VERIFIER_SERVICE_URL", "http://candidate-verifier-sidecar:8000")
    monkeypatch.setenv("LEARNING_VERIFIER_SERVICE_KEY", "v" * 48)
    assert routes_module.LEARNING_VERIFIER_DB_ROLE == "youtab_learning_verifier"
    monkeypatch.setattr(database, "LearningVerifierSessionLocal", Session)
    monkeypatch.setattr(settings_module, "get_settings", lambda: SimpleNamespace())
    monkeypatch.setattr(
        verifier_module,
        "active_verifier_signing_key",
        lambda _settings: ("test-v1", object()),
    )
    monkeypatch.setattr(
        verifier_module,
        "sign_obligation_evidence",
        lambda evidence, *_args, **_kwargs: evidence,
    )
    observed = []

    def fake_call(**kwargs):
        observed.append(kwargs)
        operation = kwargs["operation"]
        object_key, state = {
            "evidence": ("evidence_id", "recorded"),
            "evaluations": ("evaluation_id", "pass"),
            "eligibility": ("eligibility_id", "eligible"),
        }[operation]
        body_key = {
            "evidence": "evidence",
            "evaluations": "evaluation",
            "eligibility": "eligibility",
        }[operation]
        return {
            "object_id": kwargs["body"][body_key][object_key],
            "authority_state": state,
        }

    monkeypatch.setattr(internal_transport, "call_internal_authority", fake_call)
    report = module.execute_verifier(nonce)

    assert report["ok"] is True
    assert [item["operation"] for item in observed] == [
        "evidence",
        "evidence",
        "evidence",
        "evidence",
        "evaluations",
        "eligibility",
    ]
    assert all(
        item["service_url"] == "http://candidate-verifier-sidecar:8000"
        and item["audience"] == "verifier"
        for item in observed
    )
