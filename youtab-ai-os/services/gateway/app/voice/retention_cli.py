"""The retention sweep, runnable where it actually has to run.

This lived at ``scripts/ops/voice_retention_sweep.py``, at the repository root,
and the cron line documented for it invoked that path inside the container —
which could never work. The gateway image is built with
``context: ./services/gateway`` and copies ``alembic.ini``, ``alembic/`` and
``app/`` — nothing from the repository root reaches the container. So the
command was for a file that is not there, and the retention policy would have
sat un-run while looking scheduled.

Everything under ``app/`` is in the image, so the entry point belongs here::

    python -m app.voice.retention_cli --dry-run

``scripts/ops/voice_retention_sweep.py`` still exists and now delegates to this,
so there is one implementation and the repository's ops-script convention still
holds for running it from a checkout.

Exit codes: 0 swept, 2 at least one recording could not be removed from object
storage (its row keeps the URL and the next run tries again), 1 the sweep itself
failed.
"""

from __future__ import annotations

import argparse
import json
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.voice.retention_cli",
        description="Erase call audio at 30 days and transcripts at 90.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report what is past its policy and erase nothing",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="process at most this many calls (a first run on a large table)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from app.db.database import SessionLocal
    from app.voice import retention

    db = SessionLocal()
    try:
        counts = retention.sweep(db, limit=args.limit, dry_run=args.dry_run)
    except Exception as exc:  # noqa: BLE001 — the CLI boundary
        print(f"retention sweep failed: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close()

    print(
        json.dumps(
            {
                "dry_run": args.dry_run,
                "audio_retention_days": retention.AUDIO_RETENTION_DAYS,
                "transcript_retention_days": retention.TRANSCRIPT_RETENTION_DAYS,
                **counts,
            },
            indent=2,
        )
    )
    # A recording still in the bucket is not a success, and a cron line that
    # cannot tell the difference will never report one.
    return 2 if counts.get("audio_failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
