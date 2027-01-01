"""A command documented for the container must name a file the image has.

The retention sweep shipped as ``scripts/ops/voice_retention_sweep.py`` with
this cron line in its own docstring and in migration 0064's::

    docker compose ... exec -T gateway-api python scripts/ops/voice_retention_sweep.py

It could never have worked. ``docker-compose.production.yml`` builds the gateway
with ``context: ./services/gateway``, and the Dockerfile copies ``alembic.ini``,
``alembic/`` and ``app/``. Nothing at the repository root is in the image.

Nobody noticed because the failure is silent in the worst way: the policy looks
scheduled, the cron line looks right, and third parties' recordings are kept
forever. It surfaced only when the Owner ran the command by hand and Docker
answered `service "gateway-api" is not running`.

So the entry point now lives under ``app/`` and this pins the property that made
it wrong: anything a documented container command invokes has to be inside the
build context.
"""

from __future__ import annotations

import re
from pathlib import Path

GATEWAY = Path(__file__).resolve().parents[2]
REPO = Path(__file__).resolve().parents[4]
DOCKERFILE = GATEWAY / "Dockerfile"
COMPOSE = REPO / "docker-compose.production.yml"


def copied_into_the_image() -> set[str]:
    """The top-level paths the Dockerfile copies, relative to its context."""
    copied: set[str] = set()
    for line in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^COPY\s+(\S+)\s+", line.strip())
        if match:
            copied.add(match.group(1).lstrip("./").split("/")[0])
    return copied


def test_the_image_is_built_from_the_gateway_directory():
    """The premise everything below rests on, asserted rather than assumed."""
    compose = COMPOSE.read_text(encoding="utf-8")

    assert "context: ./services/gateway" in compose, (
        "the gateway build context moved; the reasoning in this file is about "
        "which paths can reach the image and needs rechecking"
    )


def test_the_sweep_entry_point_is_inside_the_build_context():
    entry = GATEWAY / "app/voice/retention_cli.py"

    assert entry.exists(), (
        "the retention CLI must live under services/gateway/app so it is copied "
        "into the image; a sweep that cannot be invoked in production is a "
        "retention policy that never runs"
    )
    assert "app" in copied_into_the_image(), "the Dockerfile no longer copies app/"


def test_no_documented_container_command_reaches_outside_the_image():
    """The exact mistake: `exec ... python scripts/...`.

    Checked as text across the files that carry the instruction, because the
    instruction is what was wrong — the code worked fine, it just was not there.
    """
    sources = [
        GATEWAY / "app/voice/retention_cli.py",
        GATEWAY / "app/voice/retention.py",
        REPO / "scripts/ops/voice_retention_sweep.py",
    ]
    migrations = sorted((GATEWAY / "alembic/versions").glob("006*.py"))

    offenders = []
    for path in sources + migrations:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"exec[^\n]*python\s+(\S+)", text):
            target = match.group(1)
            if target.startswith("-m"):
                continue
            top = target.lstrip("./").split("/")[0]
            if top not in copied_into_the_image():
                offenders.append(f"{path.name}: python {target}")

    assert not offenders, (
        "these documented container commands invoke a path the image does not "
        "contain:\n  "
        + "\n  ".join(offenders)
        + "\n\nThe gateway image is built from services/gateway and copies "
        f"{sorted(copied_into_the_image())}. Use `python -m app....` instead."
    )


def test_the_delegating_script_still_works_from_a_checkout():
    """The ops-script convention is kept, so running it locally still works."""
    text = (REPO / "scripts/ops/voice_retention_sweep.py").read_text(encoding="utf-8")

    assert "from app.voice.retention_cli import main" in text
    assert "services" in text and "gateway" in text, "it must put the gateway on sys.path"


def test_the_cli_parses_its_arguments():
    from app.voice.retention_cli import build_parser

    args = build_parser().parse_args(["--dry-run", "--limit", "5"])

    assert args.dry_run is True
    assert args.limit == 5
    assert build_parser().parse_args([]).dry_run is False
